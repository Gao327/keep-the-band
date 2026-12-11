"""Evaluate instrument identity protection with frozen music-separation estimates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from audiofile import read_stereo
from evaluate import sha256_file
from evaluate_restoration import aggregate, envelope_metrics, LIVE_PRIMING
from flow_postfilter import load_model as load_flow, render as render_flow
from pipeline import RATE, Separator, render_array
from stem import MODEL_SHA256
from strength_study import dot, fit_reference_stems

MODES = ('fixed', 'flow_zero', 'identity')
FRAMES = RATE // 10
PAIRS = (('flow_zero', 'identity'), ('fixed', 'identity'), ('fixed', 'flow_zero'))
STRENGTHS = (1., .75)


def snr(reference, error):
    """Finite 120 dB upper cap, including exact identity."""
    return float(-10*np.log10(max(dot(error, error)/max(dot(reference, reference), 1e-20), 1e-12)))


def vocal_gain_db(backing, vocals, output):
    result = fit_reference_stems(backing, vocals, output, dot(backing, backing), dot(vocals, vocals))
    if result is None:
        return None
    return float(20*np.log10(max(abs(result[1]), 1e-8)))


def frames(audio):
    return audio[:(len(audio)//FRAMES)*FRAMES].reshape(-1, FRAMES, 2)


def fractions(output, reference):
    difference = np.max(np.abs(frames(output-reference)), axis=(1, 2))
    return {'exact_window_fraction': float(np.mean(difference == 0)),
            'within_1e-6_window_fraction': float(np.mean(difference <= 1e-6)),
            'exact_clip': int(np.array_equal(output, reference))}


def masks(backing, vocals):
    bp, vp = (np.mean(frames(a).astype(np.float64)**2, axis=(1,2)) for a in (backing, vocals))
    return {'singing': (vp >= np.maximum(10**(-55/10), bp*.01)),
            'quiet': (bp >= 1e-7) & (vp <= bp*10**(-35/10))}


def seconds_with_voice(voice):
    """Place the most energetic two seconds (100 ms grid) at 2–4s, gently faded."""
    length = 2*RATE
    energy = np.einsum('ij,ij->i', voice, voice, dtype=np.float64)
    cumulative = np.r_[0., np.cumsum(energy)]
    starts = np.arange(0, len(voice)-length+1, FRAMES)
    best = starts[int(np.argmax(cumulative[starts+length] - cumulative[starts]))]
    selected = voice[best:best+length].copy()
    width = int(RATE*.05)
    fade = (.5-.5*np.cos(np.linspace(0,np.pi,width))).astype(np.float32)
    selected[:width] *= fade[:,None]
    selected[-width:] *= fade[::-1,None]
    overlay = np.zeros_like(voice)
    overlay[2*RATE:4*RATE] = selected
    return overlay


@lru_cache(maxsize=1)
def separator(path):
    return Separator(path)


@lru_cache(maxsize=1)
def models(flow_path, identity_path):
    import identity_guard
    return load_flow(flow_path), identity_guard.load_model(identity_path)


def prediction(audio, sep_path, cache):
    if cache is None:
        return render_array(separator(sep_path), audio)[0]
    key = hashlib.sha256(np.ascontiguousarray(audio).view(np.uint8)).hexdigest()
    path = cache / f'{MODEL_SHA256}.{key}.npy'
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(dir=cache, delete=False) as tmp:
            np.save(tmp, render_array(separator(sep_path), audio)[0])
        Path(tmp.name).replace(path)
    estimate = np.load(path, allow_pickle=False)
    if estimate.shape != audio.shape or estimate.dtype != np.float32 or not np.isfinite(estimate).all():
        raise ValueError(f'Unexpected cached waveform for {key}')
    return estimate


def restore(audio, voice, flow_path, identity_path):
    import identity_guard
    f, g = models(flow_path, identity_path)
    x, v = (np.pad(a, ((LIVE_PRIMING,0), (0,0))) for a in (audio, voice))
    old = render_flow(x, v, f, mode='flow-zero')[LIVE_PRIMING:]
    new, gate = identity_guard.render(x, v, f, g, return_gate=True)
    new, gate = new[LIVE_PRIMING:], gate[LIVE_PRIMING:].reshape(-1)
    if not (new.shape == audio.shape and len(gate) == len(audio) and np.isfinite(new).all()
            and np.isfinite(gate).all() and np.all((gate >= -1e-6) & (gate <= 1+1e-6))):
        raise ValueError('Guard produced invalid audio or gate')
    return {'fixed': voice, 'flow_zero': audio-old, 'identity': audio-new}, gate


def score(backing, voice, mixed, pure, pure_fixed, strength, mode_masks):
    target = backing + (1-strength)*voice
    dx = pure-backing
    m = {
        'mixed_sdr_db': snr(target, mixed-target),
        'residual_vocal_db': vocal_gain_db(backing, voice, mixed),
        'window_gain_iqr_db': envelope_metrics(mixed,target).get('window_gain_iqr_db'),
        'pure_sdr_db_capped120': snr(backing, dx),
        'pure_incremental_change_vs_fixed_db': -snr(backing, pure-pure_fixed),
        **{'pure_'+k:v for k,v in fractions(pure, backing).items()},
        **{'pure_vs_fixed_'+k:v for k,v in fractions(pure, pure_fixed).items()},
    }
    for name, mask in mode_masks.items():
        if not np.any(mask):
            continue
        y, b, v, t = (frames(a)[mask].reshape(-1,2) for a in (mixed, backing, voice, target))
        m[name+'_sdr_db'] = snr(t, y-t)
        if name=='singing':
            m[name+'_residual_vocal_db'] = vocal_gain_db(b,v,y)
    return {k:float(v) for k,v in m.items() if v is not None}


def gate_metrics(gate, selections):
    out = {}
    for name, mask in selections.items():
        values = gate if mask is None else gate[:len(mask)*FRAMES].reshape(-1,FRAMES)[mask].reshape(-1)
        if not len(values):
            continue
        out[name+'_mean_gate'] = float(values.mean(dtype=np.float64))
        out[name+'_exact_bypass_fraction'] = float(np.mean(values==0))
        out[name+'_mostly_open_fraction'] = float(np.mean(values>=.9))
    return out


def first_consecutive(gate, threshold, above, start, stop):
    """First two consecutive 10-ms bins meeting the gate criterion."""
    width = RATE//100
    n = (stop-start)//width
    values = gate[start:start+n*width].reshape(n,width).mean(axis=1)
    eligible = values >= threshold if above else values <= threshold
    hit = np.flatnonzero(eligible[:-1] & eligible[1:])
    return float(hit[0]*10) if len(hit) else None


def transition_metrics(gate, overlay, backing, corrections):
    a, z = 2*RATE, 4*RATE
    attack = first_consecutive(gate, .5, True, a, z)
    release = first_consecutive(gate, .1, False, z, z+2*RATE)
    m = {'attack_detected':int(attack is not None),'release_detected':int(release is not None),
         'attack_ms_when_detected':attack,'release_ms_when_detected':release,
         'detected_and_then_released':int(attack is not None and release is not None),
         'release_ms_after_detected_attack':release if attack is not None else None,
         'clean_lead_0_1p5_mean_gate':float(gate[:int(1.5*RATE)].mean(dtype=np.float64)),
         'singer_2p3_3p7_mean_gate':float(gate[int(2.3*RATE):int(3.7*RATE)].mean(dtype=np.float64)),
         'clean_tail_4p5_6_mean_gate':float(gate[int(4.5*RATE):6*RATE].mean(dtype=np.float64)),
         'clean_tail_4p5_6_exact_bypass_fraction':float(np.mean(gate[int(4.5*RATE):6*RATE]==0)),
         'singer_reference_db_rel_backing':-snr(backing[a:z], overlay[a:z])}
    for key,corr in corrections.items():
        section = slice(int(2.3*RATE), int(3.7*RATE))
        output = backing[section]+overlay[section]-corr[section]
        m[key+'_singer_residual_db'] = vocal_gain_db(backing[section],overlay[section],output)
    return {k:v for k,v in m.items() if v is not None}


def run(job):
    base, record, sep_path, flow_path, id_path, cache, prepare = job
    mix, voice = (read_stereo(base/record[key]) for key in ('mix','vocals'))
    backing = mix-voice
    overlay = seconds_with_voice(voice)
    hx = backing+overlay
    inputs = (mix, backing, hx)
    estimates = [prediction(audio, sep_path, cache) for audio in inputs]
    if prepare:
        return record['id']
    (corr,gate), (isolated,pgate), (tcorr,tgate) = [
        restore(x,v,flow_path,id_path) for x,v in zip(inputs,estimates)]
    selections = masks(backing, voice)
    stats = {'mixed_'+k:v for k,v in gate_metrics(gate, selections).items()}
    stats.update(gate_metrics(pgate,{'pure':None}))
    for name,select in selections.items():
        stats['windows_'+name] = int(select.sum())
        if select.any():
            old, new = (frames(corr[k])[select].reshape(-1,2) for k in ('flow_zero','identity'))
            stats[name+'_vocal_removal_energy_retained_ratio'] = dot(new,new)/max(dot(old,old),1e-20)
            if name == 'singing':
                b,v = (frames(a)[select].reshape(-1,2) for a in (backing,voice))
                fits = [fit_reference_stems(b,v,r,dot(b,b),dot(v,v)) for r in (old,new)]
                if all(fit is not None for fit in fits) and fits[0][1] > 1e-5:
                    stats['singing_coherent_subtraction_retained_ratio'] = fits[1][1]/fits[0][1]
            old_repair = frames(corr['flow_zero']-corr['fixed'])[select].reshape(-1,2)
            new_repair = frames(corr['identity']-corr['fixed'])[select].reshape(-1,2)
            stats[name+'_repair_vs_fixed_energy_ratio_to_old'] = dot(new_repair,new_repair)/max(dot(old_repair,old_repair),1e-20)
    row = {'id':record['id'],'frames':len(mix), 'gate':stats,
           'transition':transition_metrics(tgate,overlay,backing,tcorr), 'by_strength':{}}
    for s in STRENGTHS:
        per = {}
        for k in MODES:
            output, pureout = mix - s*corr[k], backing - s*isolated[k]
            per[k] = score(backing, voice, output, pureout, backing-s*isolated['fixed'], s, selections)
        row['by_strength'][str(round(100*s))] = per
    row['pure_gate_zero_samples'] = int(np.count_nonzero(pgate == 0))
    return row


def summary(records, ci=False):
    keys = sorted(set().union(*(r.keys() for r in records)))
    return {k:aggregate([r[k] for r in records if k in r],ci) for k in keys}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--separator',type=Path,default=Path('models/vocals.onnx'))
    p.add_argument('--flow',type=Path,default=Path('models/flow-postfilter-pilot.npz'))
    p.add_argument('--guard',type=Path,default=Path('models/identity-guard.npz'))
    p.add_argument('--training-report',type=Path,default=Path('results/identity_training.json'))
    p.add_argument('--cache',type=Path, help='Content-addressed separator estimate cache')
    p.add_argument('--prepare-cache',action='store_true',help='Only cache frozen estimates, without reading guard weights')
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--out',type=Path,default=Path('results/identity_paired.json'))
    args=p.parse_args()
    if args.jobs < 1 or (args.prepare_cache and args.cache is None):
        p.error('Positive --jobs required; --prepare-cache requires --cache')
    if sha256_file(args.separator)!=MODEL_SHA256:
        raise ValueError('Unexpected separation checkpoint')
    cases=json.loads(args.manifest.read_text())['test']
    ids={r['id'] for r in cases}
    if len(cases)!=50 or len(ids)!=50:
        raise ValueError('This evaluation uses all 50 distinct MUSDB7 test tracks')
    fit_ids=set((Path('native/licenses/Adaptive-training-tracks.txt')).read_text().splitlines())
    if ids & fit_ids or len(fit_ids)!=40:
        raise ValueError('Train/test overlap or unexpected training whitelist')
    if not args.prepare_cache:
        provenance = json.loads(args.training_report.read_text())
        if (provenance['separator_sha256'] != MODEL_SHA256
                or provenance['weights_sha256'] != sha256_file(args.guard)
                or provenance['flow_sha256'] != sha256_file(args.flow)
                or {r['id'] for r in provenance['records']} != fit_ids):
            raise ValueError('Checkpoint or training split does not match report')
    jobs=[(args.manifest.parent,r,args.separator,args.flow,args.guard,args.cache,args.prepare_cache) for r in cases]
    if args.jobs == 1:
        rows=list(map(run,jobs))
    else:
        with ProcessPoolExecutor(args.jobs) as pool:
            rows=list(pool.map(run,jobs))
    if args.prepare_cache:
        return
    pure_windows = sum(r['frames']//FRAMES for r in rows)
    exact_windows = sum(round(r['by_strength']['100']['identity']['pure_exact_window_fraction']
                              * (r['frames']//FRAMES)) for r in rows)
    report={
        'sample_rate_hz':RATE, 'tracks':len(rows), 'seconds':sum(r['frames'] for r in rows)/RATE,
        'separator_sha256':MODEL_SHA256,'flow_sha256':sha256_file(args.flow),'guard_sha256':sha256_file(args.guard),
        'manifest_sha256':sha256_file(args.manifest),
        'method':[
            '50 entire evaluation excerpts, disjoint from 40 development titles. Earlier versions used these test recordings for reporting. 128-sample priming zeros before postprocessing, then strip. At the excerpt boundary the offline renderer pads and extends edge features.',
            'Every version receives the same frozen estimate. Fixed is original separator, flow_zero is 1.4 deterministic generative repair, identity is the new guarded model. Metrics scored against dry backing plus the intended fraction of voice. Residual voice is joint least squares against backing and vocals, expressed as 20log10 of absolute coefficient.',
            'Pure-only pass re-runs the separator on true instrumental backing. Exact window means both channels equal dry sample-for-sample in a whole nonoverlapping 100ms window; within 1e-6 requires every absolute sample error <=1e-6. Exact clip includes its last partial window. Pure SDR is capped at 120dB, including exact bypass. Incremental dB measures difference to fixed, relative to the original pure signal, with floor -120 dB.',
            'When the reference equals the input, reducing the strength of the old vocal subtraction toward zero necessarily reduces squared error (up to rounding). Assess selectivity using true mixtures, singing-window removal and onset/offset behavior alongside pure-instrumental scores.',
            'Natural non-overlapping 100ms frames: singing reference vocal mean-square >= -55 dBFS and at least -20 dB relative to backing; quiet vocal <= -35 dB relative to backing, backing >= -70 dBFS. Partial final frame omitted. Means and percentages are per-recording then summarized with medians. Empty subsets excluded and denominators shown.',
            'Input transition replay: real continuous instrumental track plus its highest-energy 2s of isolated vocal (100ms selection grid) placed at 2–4s with 50ms raised-cosine fades; separator is run again. 0–1.5s and 4.5–6s are isolated backing. Attack first two consecutive 10ms bins with mean gate >=0.5 starting at 2s. Release first two with mean gate <=0.1 starting at 4s. Delays relative to inserted vocal edges after output alignment. Report absent events and releases conditional on a detected attack. Musical phrase itself can contain silent intervals.',
            'Paired differences candidate minus preceding mode, per track. 95% descriptive bootstrap interval for median using 2,000 resamples by song. Numerical scores and these six-second transitions do not establish subjective listening quality.'
        ],
        'gate':summary([r['gate'] for r in rows]),'transitions':summary([r['transition'] for r in rows]),
        'transition_counts':{k:sum(r['transition'][k] for r in rows) for k in ('attack_detected','release_detected','detected_and_then_released')},
        'pure_exact_bypass_sample_fraction_pooled':sum(r['pure_gate_zero_samples'] for r in rows)/sum(r['frames'] for r in rows),
        'pure_identity_windows_100pct':{'exact':exact_windows,'total':pure_windows},
        'pure_entire_waveform_exact_counts_100':{mode:sum(int(r['by_strength']['100'][mode]['pure_exact_clip']) for r in rows) for mode in MODES},
        'nominal':{},'paired':{},'rows':rows}
    for strength in ('75','100'):
        sections=[r['by_strength'][strength] for r in rows]
        report['nominal'][strength]={k:summary([r[k] for r in sections]) for k in MODES}
        report['paired'][strength]={}
        for old,new in PAIRS:
            deltas=[{k:r[new][k]-r[old][k] for k in r[new].keys()&r[old].keys()} for r in sections]
            report['paired'][strength][new+'_vs_'+old]=summary(deltas,True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
