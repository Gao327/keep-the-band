"""Learn when to pass the original stereo audio through the restoration stage."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

import flow_postfilter as flow
from audiofile import read_stereo
from pipeline import RATE, Separator, render_array
from stem import MODEL_SHA256

DEFAULT_WEIGHTS = Path(__file__).parent / 'models' / 'identity-guard.npz'
N_FEATURES = flow.BANDS * 5
DEFAULT_REPORT = Path(__file__).parent / 'results' / 'identity_training.json'
DEFAULT_SEPARATOR = Path(__file__).parent / 'models' / 'vocals.onnx'


def _features(condition):
    # Fold current, preceding and following context into a 60-element vector.
    # The frozen flow and this classifier use the same 24-frame lookahead.
    x = (2 * condition[:, :, :5] + condition[:, :, 6:11] + condition[:, :, 12:17]) * .25
    return np.ascontiguousarray(x.reshape(len(x), N_FEATURES), dtype=np.float32)


def load_model(path=DEFAULT_WEIGHTS):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in ('linear', 'bias', 'cuts')}


def _sample_gate(p, cuts, length):
    x = np.clip((p - cuts[0]) / (cuts[1] - cuts[0]), 0, 1)
    target = x * x * (3 - 2 * x)
    ramp = np.arange(1, flow.HOP + 1, dtype=np.float32) / flow.HOP
    blocks = target[:-1, None] + (target[1:] - target[:-1])[:, None] * ramp
    return blocks.reshape(-1)[:length].astype(np.float32)


def render(mix, frozen_vocal, flow_model, guard_model, return_gate=False):
    """Return the full-removal backing; optionally return its sample-wise wet gain."""
    mix = np.asarray(mix, dtype=np.float32)
    frozen_vocal = np.asarray(frozen_vocal, dtype=np.float32)
    features, backing, b, v, _ = flow._frontend(mix, frozen_vocal)
    y = flow._decode(backing, b, v, flow._predict(features, flow_model, 'flow-zero', None))
    probability = expit(_features(features) @ guard_model['linear'] + guard_model['bias'])
    probability[~np.any(v, axis=(1, 2))] = 0
    gate = _sample_gate(probability, guard_model['cuts'], len(mix))
    guarded = mix - gate[:, None] * (mix - y)
    return (guarded, gate) if return_gate else guarded


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _estimate(audio, separator, cache):
    digest = _sha(audio.tobytes())
    path = cache / (digest + '-' + MODEL_SHA256[:12] + '.npy')
    if path.is_file():
        pred = np.load(path, allow_pickle=False)
    else:
        pred = render_array(separator, audio)[0]
        cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache, suffix='.npy', delete=False) as temporary:
            staging = Path(temporary.name)
        try:
            np.save(staging, pred)
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)
    if pred.shape != audio.shape or pred.dtype != np.float32 or not np.isfinite(pred).all():
        raise ValueError('Invalid cached vocal estimate')
    return pred


def _membership(items):
    # Fixed, title-independent split. Multiple songs by one artist stay together.
    artists = [r['id'].split(' - ', 1)[0] for r in items]
    target = max(1, round(.2 * len(items)))
    ordered = sorted(set(artists), key=lambda artist: _sha(('identity-guard-v1|' + artist).encode()))
    if len(ordered) < 2:
        raise ValueError('Train on recordings by at least two distinct artists')
    held = set()
    for artist in ordered[:-1]:
        if len(held) and sum(a in held for a in artists) >= target:
            break
        held.add(artist)
    return [artist in held for artist in artists]


def _window_energy(spec):
    return np.mean(np.abs(spec)**2, axis=(1, 2), dtype=np.float64)


def _make_example(audio, estimated, vocal, frozen):
    condition, backing, b, v, _ = flow._frontend(audio, estimated)
    restored = flow._decode(backing, b, v, flow._predict(condition, frozen, 'flow-zero', None))
    corrected = audio - restored
    # Supervised soft presence targets in the same windows used at inference.
    # An oracle projection keeps the gate open when subtracting the estimate
    # demonstrably improves the backing, even for a quiet voice.
    ve = flow._stft(corrected)
    true = flow._stft(vocal)
    vpower = _window_energy(true)
    mixpower = _window_energy(flow._stft(audio))
    dot = np.mean((true.real * ve.real + true.imag * ve.imag), axis=(1, 2), dtype=np.float64)
    epred = _window_energy(ve)
    oracle = np.clip(dot / (epred + 1e-8), 0, 1)
    ratio_db = 10*np.log10((vpower + 1e-12) / (mixpower + 1e-8))
    presence = np.clip((ratio_db + 48) / 18, 0, 1) * (vpower > 1e-8)
    label = np.maximum(oracle, presence)
    return {'x': _features(condition), 'label': label,
            'has_voice_estimate': np.any(v, axis=(1, 2)), 'corrected': corrected, 'vocal': vocal}


def _fit(x, y):
    # Equal track lengths / examples per condition in this corpus. The positive
    # class is protected further by selecting the deployment gate on development.
    x = x.astype(np.float64)
    mu = x.mean(0)
    sd = np.maximum(x.std(0), .05)
    xs = (x - mu) / sd
    def objective(theta):
        logit = xs @ theta[:-1] + theta[-1]
        delta = (expit(logit) - y) / len(y)
        decay = .015
        loss = np.mean(np.logaddexp(0., logit) - y * logit) + .5*decay*(theta[:-1]@theta[:-1])
        grad = np.r_[xs.T @ delta + decay*theta[:-1], delta.sum()]
        return loss, grad
    result = minimize(objective, np.zeros(N_FEATURES + 1), jac=True, method='L-BFGS-B',
                      options={'maxiter': 350, 'ftol': 1e-12, 'gtol': 1e-7})
    if not result.success:
        raise RuntimeError(result.message)
    w = result.x[:-1] / sd
    return {'linear': w.astype(np.float32), 'bias': np.array([result.x[-1] - mu @ w], np.float32)}


def _energy(x):
    return np.sum(x*x, dtype=np.float64)


def _dev_score(cuts, held):
    clean_sdr_gain, mixed_sdr_gain, retention, closed = [], [], [], []
    for clean, x, score in held:
        gate = _sample_gate(score, cuts, len(x['vocal']))
        w = x['corrected']
        v = x['vocal']
        guarded = w * gate[:, None]
        improvement = 10*np.log10((_energy(v-w) + 1e-12) / (_energy(v-guarded) + 1e-12))
        if clean:
            clean_sdr_gain.append(improvement)
            closed.append(float(np.mean(gate == 0)))
        else:
            mixed_sdr_gain.append(improvement)
            # Fraction of previously subtracted coherent vocal kept, measuring
            # only tracks containing measurable singing/previous suppression.
            norm = _energy(v)
            old = float(np.sum(w*v,dtype=np.float64))
            if old > 1e-4 * norm and norm > 1e-5:
                retention.append(float(np.sum(guarded*v,dtype=np.float64)) / old)
    return {'cuts': [float(i) for i in cuts], 'clean_sdr_delta_median':float(np.median(clean_sdr_gain)),
            'clean_fully_closed_samples_median':float(np.median(closed)),
            'mixed_sdr_delta_median':float(np.median(mixed_sdr_gain)),
            'mixed_sdr_delta_worst':float(min(mixed_sdr_gain)),
            'retained_coherent_subtraction_min':float(min(retention)) if retention else 0}


def train(manifest, weights, report, separator_path, flow_path, cache):
    start = perf_counter()
    if _sha(separator_path.read_bytes()) != MODEL_SHA256:
        raise ValueError('Training requires the frozen vocal separator')
    items = json.loads(manifest.read_text())['train']
    if len({row['id'] for row in items}) != len(items):
        raise ValueError('Duplicate recording IDs')
    is_dev = _membership(items)
    frozen = flow.load_model(flow_path)
    separator = Separator(separator_path)
    train_x, train_y, development, records = [], [], [], []
    for row, held in zip(items,is_dev):
        audio = read_stereo(manifest.parent / row['mix'])
        vocal = read_stereo(manifest.parent / row['vocals'])
        if audio.shape != vocal.shape:
            raise ValueError('Unaligned training stems')
        records.append({'id':row['id'],'split':'calibration' if held else 'fit',
                        'samples':len(audio),'mix_sha256_float32':_sha(audio.tobytes())})
        for clean in (False, True):
            signal = audio-vocal if clean else audio
            truth = np.zeros_like(vocal) if clean else vocal
            # Re-infer the frozen separator on BOTH types; a reference vocal
            # or a real-mixture estimate is not a valid estimate for clean audio.
            estimated = _estimate(signal, separator, cache)
            x = _make_example(signal, estimated, truth, frozen)
            if held:
                development.append((clean,x))
            else:
                train_x.append(x['x'])
                train_y.append(x['label'])
    model = _fit(np.concatenate(train_x), np.concatenate(train_y))
    held = [(clean, x, np.where(x['has_voice_estimate'], expit(x['x'] @ model['linear'] + model['bias']), 0))
            for clean, x in development]
    # Pick the strongest protection obeying development vocal-retention and
    # mixed-fidelity limits. Always include a continuous near-bypass fallback.
    candidates = ((.001,.01),(.01,.05),(.03,.12),(.06,.20),(.1,.30),
                  (.15,.40),(.20,.50),(.25,.6),(.3,.70))
    scores = [_dev_score(np.asarray(c,np.float32),held) for c in candidates]
    feasible = [s for s in scores if s['retained_coherent_subtraction_min'] >= .99 and
                s['mixed_sdr_delta_worst'] >= -.25 and s['mixed_sdr_delta_median'] >= -.02]
    if not feasible:
        raise RuntimeError('No gate met calibration retention and distortion requirements')
    selected = max(feasible, key=lambda s:s['clean_sdr_delta_median'])
    model['cuts'] = np.asarray(selected['cuts'], np.float32)
    weights.parent.mkdir(parents=True,exist_ok=True)
    np.savez(weights, **model)
    out = {'trained_and_calibrated_on':'only the training manifest. Never read test items.',
           'model':'binary logistic identity gate, 60 coefficients and 1 intercept',
           'feature_layout':'band-major, raw features 0..4 of frozen flow; (2*current+past24+future24)/4',
           'score':'sigmoid(x @ linear + bias); affine folded from fit-only standardization',
           'deployment':'clip and cubic smoothstep between fitted cuts; sample-linear interpolation over hop. Gates full corrected vocal; silence in the estimate produces unchanged aligned dry stereo.',
           'labels':'max(soft true vocal activity at -48..-30 dB relative to mix, clipped least-squares projection of true vocal onto frozen flow-corrected estimate); exactly zero for pure backing.',
           'objective':'cross entropy to soft labels, L2=.015 on standardized linear coefficients',
           'calibration':'greatest median pure-backing SDR gain over frozen flow satisfying >=99% of prior coherent subtraction on every measured sung development track, worst mixed SDR >= -0.25 dB and median >= -0.02 dB vs flow.',
           'ancestor_exposure':'The frozen previous-version flow was trained on all 40 original training recordings; this artist-disjoint development split is only held out from fitting the new gate.',
           'records': records, 'fit_tracks':is_dev.count(False),'development_tracks':is_dev.count(True),
           'fitting_frames':sum(map(len,train_y)),'dev_scores':scores,'selected':selected,
           'separator_sha256':MODEL_SHA256,'flow_sha256':_sha(flow_path.read_bytes()),
           'weights_sha256':_sha(weights.read_bytes()),'weight_license':'CC BY-NC-SA 4.0, see native/licenses/Adaptive-training-tracks.txt',
           'machine':platform.machine(),'numpy':np.__version__,'elapsed_seconds':perf_counter()-start}
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'fit':out['fit_tracks'],'calibration':out['development_tracks'],
                      'elapsed':out['elapsed_seconds'],'selected':selected,'sha':out['weights_sha256']}),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',type=Path,required=True)
    parser.add_argument('--weights',type=Path,default=DEFAULT_WEIGHTS)
    parser.add_argument('--report',type=Path,default=DEFAULT_REPORT)
    parser.add_argument('--separator',type=Path,default=DEFAULT_SEPARATOR)
    parser.add_argument('--flow',type=Path,default=flow.DEFAULT_WEIGHTS)
    parser.add_argument('--cache',type=Path,required=True)
    args = parser.parse_args()
    train(args.train,args.weights,args.report,args.separator,args.flow,args.cache)
