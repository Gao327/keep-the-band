"""Controlled readout-delay ablation on a frozen vocal model, using paired stems.

The fitted head corrects the complex vocal estimate via real gains shared by both
channels. Each latency setting fits the same six coefficients per frequency.
Only the readout position of a fixed 64-hop window changes. This is a research
measurement, separate from the low-latency app. Input and split schema are the
ones emitted by prepare_musdb7.py. Example (working directory accompaniment-lab):

    .venv/bin/python latency_study.py --data /path/to/prepared-musdb7 \
        --model models/vocals.onnx --cache /tmp/lookahead-cache \
        --out results/latency_study.json --jobs 3

With no external estimate caches, all frozen estimates are generated locally.
Each call resets the model at a track boundary, never within a track.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.fft import rfft, irfft

from audiofile import read_stereo
from evaluate import track_scores, energy, sdr_db, sha256_file
from pipeline import HOP, RATE, Separator, render_array
from stem import MODEL_SHA256

FFT = 512
FREQ = FFT // 2 + 1
WINDOW = np.sin(np.pi * (np.arange(FFT) + 0.5) / FFT).astype(np.float32)
CONTEXT = 64
HORIZONS = (0, 8, 32, 64)
RIDGE = 0.01
FRAMING = FFT - HOP


def spectrum(x):
    # Frame 0 ends with the first input hop. Three zero hops drain the OLA tail.
    pad_right = (-len(x)) % HOP + FRAMING
    padded = np.pad(x, ((FRAMING, pad_right), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT, axis=0)[::HOP]
    return rfft(frames * WINDOW, axis=-1).transpose(0, 2, 1)


def waveform(z, n):
    frames = irfft(z.transpose(0, 2, 1), n=FFT, axis=-1) * (0.5 * WINDOW)
    out = np.zeros((len(frames) * HOP + FRAMING, 2), dtype=np.float32)
    # Buffer layout matches the synthesis of the one-frame-at-a-time renderer.
    for j in range(FFT // HOP):
        out[j * HOP:(j + len(frames)) * HOP] += frames[:, :, j*HOP:(j+1)*HOP].transpose(0,2,1).reshape(-1,2)
    return out[FRAMING:FRAMING + n]


def real_dot(x, y):
    return (x.real * y.real + x.imag * y.imag).sum(axis=2)


def future_context(vv, aa, h):
    # Shared history width and zero-padding at stream boundaries for every h.
    t = np.arange(len(vv)) + 1 + h
    lo, hi = np.clip(t - CONTEXT, 0, len(vv)), np.clip(t, 0, len(vv))
    def sum_window(x):
        cumulative = np.vstack((np.zeros((1, x.shape[1])), np.cumsum(x, axis=0, dtype=np.float64)))
        return np.maximum(cumulative[hi] - cumulative[lo], 0)
    v, a = sum_window(vv), sum_window(aa)
    return (v / (v+a+1e-10)).astype(np.float32)


def features(vv, aa, h):
    # Center the signal-dependent features. The other regressor is a constant.
    now = vv / (vv+aa+1e-10) - 0.5
    ctx = future_context(vv, aa, h) - 0.5
    return [np.ones_like(now), now, ctx]


def train_stats(x, v, target):
    V = spectrum(v)
    A = spectrum(x - v)
    Y = spectrum(target - v)
    vv, aa, va = real_dot(V,V), real_dot(A,A), real_dot(V,A)
    vy, ay = real_dot(V,Y), real_dot(A,Y)
    scale = 1 / (len(vv) * max(float(np.mean(np.square(x), dtype=np.float64)), 1e-8))
    grams = np.zeros((len(HORIZONS), FREQ, 6, 6))
    rhs = np.zeros((len(HORIZONS), FREQ, 6))
    for k,h in enumerate(HORIZONS):
        g = features(vv,aa,h)
        for i in range(3):
            rhs[k,:,i] = (vy*g[i]).sum(axis=0, dtype=np.float64)*scale
            rhs[k,:,i+3] = (ay*g[i]).sum(axis=0, dtype=np.float64)*scale
            for j in range(i+1):
                q=g[i]*g[j]
                sv, sa, cross = ((z*q).sum(axis=0,dtype=np.float64)*scale for z in (vv,aa,va))
                grams[k,:,i,j] = grams[k,:,j,i] = sv
                grams[k,:,i+3,j+3] = grams[k,:,j+3,i+3] = sa
                grams[k,:,i,j+3] = grams[k,:,j+3,i] = cross
                grams[k,:,j,i+3] = grams[k,:,i+3,j] = cross
    return grams,rhs


def fit(grams, rhs):
    p = np.trace(grams, axis1=-2, axis2=-1) / 6
    grams = grams + np.eye(6)*((RIDGE*np.maximum(p,1e-8))[...,None,None])
    return np.linalg.solve(grams,rhs[..., None])[...,0].astype(np.float32)


def corrected(x, v, weights, h):
    V,A = spectrum(v), spectrum(x-v)
    g = features(real_dot(V,V), real_dot(A,A), h)
    gain_v = sum(w*weights[:,i] for i,w in enumerate(g))
    gain_a = sum(w*weights[:,i+3] for i,w in enumerate(g))
    return waveform(V + V*gain_v[:,:,None] + A*gain_a[:,:,None],len(x))



class StreamingCorrection:
    """One-hop implementation of the fitted head for chronological verification."""

    def __init__(self, weights, horizon):
        self.weights = weights.T
        self.horizon = horizon
        self.index = 0
        self.input_window = np.zeros((4, FFT), dtype=np.float32)
        self.audio_tail = np.zeros((2, FFT), dtype=np.float32)
        self.spectra = np.zeros((horizon + 1, 4, FREQ), dtype=np.complex64)
        self.current_fraction = np.zeros((horizon + 1, FREQ), dtype=np.float32)
        self.energy_history = np.zeros((CONTEXT, 2, FREQ), dtype=np.float64)
        self.energy_sum = np.zeros((2, FREQ), dtype=np.float64)

    def step(self, mix, voice):
        self.input_window[:, :-HOP] = self.input_window[:, HOP:]
        self.input_window[:2, -HOP:] = voice.T
        self.input_window[2:, -HOP:] = (mix - voice).T
        frequency = rfft(self.input_window * WINDOW, axis=-1)
        power = frequency.real**2 + frequency.imag**2
        energy = power.reshape(2, 2, FREQ).sum(axis=1)

        energy_slot = self.index % CONTEXT
        self.energy_sum -= self.energy_history[energy_slot]
        self.energy_sum += energy
        self.energy_history[energy_slot] = energy
        slot = self.index % len(self.spectra)
        self.spectra[slot] = frequency
        self.current_fraction[slot] = energy[0] / (energy.sum(axis=0) + 1e-10) - 0.5

        if self.index >= self.horizon:
            slot = (self.index - self.horizon) % len(self.spectra)
            V, A = self.spectra[slot].reshape(2, 2, FREQ)
            now = self.current_fraction[slot]
            vv, aa = np.maximum(self.energy_sum, 0)
            ctx = (vv / (vv + aa + 1e-10)).astype(np.float32) - 0.5
            cv, nv, fv, ca, na, fa = self.weights
            estimate = V + V * (cv + nv * now + fv * ctx) + A * (ca + na * now + fa * ctx)
            frame = irfft(estimate, n=FFT, axis=-1)
            self.audio_tail += frame * (0.5 * WINDOW)

        self.index += 1
        result = self.audio_tail[:, :HOP].T.copy()
        self.audio_tail[:, :-HOP] = self.audio_tail[:, HOP:]
        self.audio_tail[:, -HOP:] = 0
        return result


def verify_streaming(weights, x, voice):
    # Non-hop-aligned excerpt exercises startup and drain with silent end padding.
    x, voice = x[:25763], voice[:25763]
    zero = np.zeros((HOP, 2), dtype=np.float32)
    errors = {}
    for h, w in zip(HORIZONS, weights):
        reference = corrected(x, voice, w, h)
        delay = FRAMING + h * HOP
        hops = (len(x) + HOP - 1) // HOP
        pad = ((0, hops * HOP - len(x)), (0, 0))
        inputs = zip(np.pad(x, pad).reshape(-1, HOP, 2), np.pad(voice, pad).reshape(-1, HOP, 2))
        head = StreamingCorrection(w, h)
        render = [head.step(mix, vocal) for mix, vocal in inputs]
        render.extend(head.step(zero, zero) for _ in range(delay // HOP))
        actual = np.concatenate(render, axis=0)[delay:delay + len(x)]
        np.testing.assert_allclose(actual, reference, atol=3e-6, rtol=2e-6)
        errors[f'h{h}'] = float(np.abs(actual - reference).max())
    return errors


def benchmark(model, weights, x):
    """Warm per-hop compute on real stereo audio, excluding device I/O."""
    import platform
    import subprocess

    processor = platform.processor()
    if platform.system() == 'Darwin':
        profile = subprocess.run(['system_profiler', 'SPHardwareDataType', '-json'],
                                 capture_output=True, text=True)
        if profile.returncode == 0:
            entries = json.loads(profile.stdout).get('SPHardwareDataType', [])
            if entries:
                processor = entries[0].get('chip_type', processor)
    result = {'hardware': processor, 'platform': platform.platform(), 'warmup_hops': 256,
              'budget_ms_per_hop': HOP * 1000 / RATE, 'modes': {}}
    blocks = x[:len(x) // HOP * HOP].reshape(-1, HOP, 2)
    for label, head in [('frozen', None), ('h64', StreamingCorrection(weights[-1], HORIZONS[-1]))]:
        sep = Separator(model)
        durations = []
        for i, block in enumerate(blocks):
            start = perf_counter()
            aligned, voice = sep.step(block)
            if head is not None:
                head.step(aligned, voice)
            elapsed = perf_counter() - start
            if i >= result['warmup_hops']:
                durations.append(elapsed * 1000)
        times = np.array(durations)
        result['modes'][label] = {'hops': len(times), 'p50_ms': float(np.median(times)),
                                  'p99_ms': float(np.percentile(times, 99)),
                                  'exceeded_budget': int(np.count_nonzero(times > HOP * 1000 / RATE))}
    return result


def checked_estimate(x, filename, model, provided=None):
    if provided is not None:
        voice = np.load(provided) if provided.suffix == '.npy' else read_stereo(provided)
    elif filename.is_file():
        voice = np.load(filename)
    else:
        filename.parent.mkdir(parents=True, exist_ok=True)
        voice, _ = render_array(Separator(model), x)
        np.save(filename,voice)
    if voice.dtype != np.float32 or voice.shape != x.shape or not np.isfinite(voice).all():
        raise ValueError(f"Invalid cached estimate {provided or filename}")
    return voice


def train_track(job):
    data, row, i, model, cache, frozen_train = job
    x, target = (read_stereo(data/row[key]) for key in ('mix','vocals'))
    provided = frozen_train/f'train-{i:03d}.wav' if frozen_train else None
    v = checked_estimate(x,cache/'train'/f'{i:03d}.npy',model,provided)
    return train_stats(x,v,target)


def test_track(job):
    data, row, i, weights, model, cache, shared = job
    x, target = (read_stereo(data/row[key]) for key in ('mix','vocals'))
    a = x-target
    result = {'id':row.get('id',row['mix']),'modes':{}}
    for probe,inp in [('mix',x),('backing',a)]:
        provided = shared/f'{i:03d}'/f'{probe}.npy' if shared else None
        v = checked_estimate(inp,cache/'test'/f'{i:03d}'/f'{probe}.npy',model,provided)
        for k,h in enumerate((None,*HORIZONS)):
            y = v if h is None else corrected(inp,v,weights[k-1],h)
            label = 'frozen' if h is None else f'h{h}'
            metrics = result['modes'].setdefault(label,{})
            if probe=='mix':
                metrics['accompaniment_sdr_db'] = track_scores(x,target,y)['accompaniment_sdr_db']
            else:
                # On an isolated true backing, all estimated vocal energy is instrument loss.
                metrics['isolated_backing_fidelity_db'] = sdr_db(energy(a),energy(y))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True,help='fresh/study-specific frozen estimate cache')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--frozen-train',type=Path,help='optional existing study.py output for exactly this prepared split/checkpoint')
    p.add_argument('--frozen-test',type=Path,help='optional shared aligned estimates indexed by test order: NNN/mix.npy, NNN/backing.npy')
    args=p.parse_args()
    if sha256_file(args.model)!=MODEL_SHA256:
        raise ValueError('Unexpected upstream vocal partition')
    if args.jobs<1:
        p.error('--jobs must be positive')
    read=lambda split:json.loads((args.data/f'{split}.json').read_text())[split]
    train,test=read('train'),read('test')
    args.cache.mkdir(parents=True,exist_ok=True)
    signature={'model':MODEL_SHA256,'train':[(sha256_file(args.data/x['mix']),sha256_file(args.data/x['vocals'])) for x in train],
               'test':[(sha256_file(args.data/x['mix']),sha256_file(args.data/x['vocals'])) for x in test]}
    if set(s[0] for s in signature['train']) & set(s[0] for s in signature['test']):
        raise ValueError('Train/test overlap')
    identity=args.cache/'inputs.json'
    meta=json.dumps(signature,sort_keys=True,indent=2)
    if identity.exists() and identity.read_text()!=meta:
        raise ValueError('Use a separate cache directory for a different split')
    identity.write_text(meta)
    t0=perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        train_jobs=[(args.data,r,i,args.model,args.cache,args.frozen_train) for i,r in enumerate(train)]
        grams=np.zeros((len(HORIZONS),FREQ,6,6)); rhs=np.zeros((len(HORIZONS),FREQ,6))
        for g,y in pool.map(train_track,train_jobs):
            grams+=g; rhs+=y
        w=fit(grams,rhs)
        print(f'Fit complete on {len(train)} excerpts in {perf_counter()-t0:.2f}s',flush=True)
        test_jobs=[(args.data,r,i,w,args.model,args.cache,args.frozen_test) for i,r in enumerate(test)]
        scores=list(pool.map(test_track,test_jobs))
    summary={}
    for name in scores[0]['modes']:
        summary[name]={}
        for metric in ('accompaniment_sdr_db','isolated_backing_fidelity_db'):
            raw=np.array([r['modes'][name][metric] for r in scores],dtype=float)
            summary[name][metric]={'median_db':float(np.nanmedian(raw))}
            for base in ('frozen','h0'):
                diff=raw-np.array([r['modes'][base][metric] for r in scores],dtype=float)
                valid=diff[np.isfinite(diff)]
                summary[name][metric][f'vs_{base}']={'median_paired_delta_db':float(np.median(valid)),
                    'wins':int(sum(valid>0)), 'scored':int(len(valid))}
    report={'method':'Frozen single vocal separator plus fitted per-bin stereo-linked correction. Six real weights per bin applied to V and X−V times [1, current centered vocal fraction, shifted 64-frame centered energy fraction]. Same fit design and ridge=0.01 for each horizon. Independent estimated vocals on true instrument-only input for the fidelity probe; that counterfactual is distinct from instrument retention within a mixed song.',
            'data':'MUSDB18-7-STEMS, mixture reconstructed from aligned AAC sources, reset independently per ~6.8s excerpt. Test set not used for fitting; historically inspected for the earlier prototype.',
            'train_songs':len(train),'test_songs':len(test),'sample_rate':RATE,'hop':HOP,'fft':FFT,
            'frozen_alignment_samples':128,'head_framing_extra_samples':FRAMING,'future_hops':HORIZONS,
            'model_sha256':MODEL_SHA256,'ridge':RIDGE,'n_parameters_per_head':FREQ*6,
            'timing_note':'Additional aligned-sample delay vs frozen = FFT-hop + future_hops*hop, excluding inference, capture and playback. The chronological head is verified against the vectorized evaluation. Per-hop CPU compute timing excludes capture, device buffers and playback.',
            'summary':summary,'tracks':scores}
    x = read_stereo(args.data / test[0]['mix'])
    shared = args.frozen_test / '000' / 'mix.npy' if args.frozen_test else None
    voice = checked_estimate(x, args.cache / 'test' / '000' / 'mix.npy', args.model, shared)
    report['streaming_max_abs_error_vs_batch'] = verify_streaming(w, x, voice)
    report['compute_benchmark'] = benchmark(args.model, w, x)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
