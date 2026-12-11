"""Evaluate stereo accompaniment restoration on the untouched 50-clip MUSDB7 test split.

Each processing mode sees only the mix and frozen vocal estimate. Reference audio
enters the diagnostic functions after rendering; it never sets application gains.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.fft import rfft

from audiofile import read_stereo
from evaluate import sha256_file
from pipeline import RATE, Separator, render_array
from stem import MODEL_SHA256
from strength_study import dot, fit_reference_stems

WINDOW = 4410   # 100 ms, 50% overlap
STEP = 2205
SEED = 20261211
STRENGTHS = (1.0, 0.75)
LEARNED_MODES = ('regression', 'flow', 'flow-zero')
SPEC_WINDOW = np.hanning(1024).astype(np.float32)
LIVE_PRIMING = 128


def level_db(num, den):
    return float(10 * np.log10(max(num, 1e-20) / max(den, 1e-20)))


def block_power(audio):
    power = np.einsum('ij,ij->i', audio, audio, dtype=np.float64) * 0.5
    total = np.empty(len(power) + 1, dtype=np.float64)
    total[0] = 0
    np.cumsum(power, out=total[1:])
    starts = np.arange(0, len(audio) - WINDOW + 1, STEP)
    return (total[starts + WINDOW] - total[starts]) / WINDOW


def envelope_metrics(output, target):
    reference = block_power(target)
    observed = block_power(output)
    if not len(reference):
        raise ValueError("Clip too short for 100 ms windows")
    # -70 dBFS or 35 dB below this clip's most active truth window. Only the
    # reference defines active frames. Gating the output would hide dropouts.
    active = reference >= max(1e-7, reference.max() * 10**(-35/10))
    if np.count_nonzero(active) < 3 or not np.any(active[1:] & active[:-1]):
        return {}
    ratios = 10 * np.log10(np.maximum(observed, 1e-12) / np.maximum(reference, 1e-12))
    diff = np.diff(ratios)[active[1:] & active[:-1]]
    q25, median, q75 = np.percentile(ratios[active], [25, 50, 75])
    return {
        'window_gain_bias_db': float(median),
        'window_gain_iqr_db': float(q75 - q25),
        'adjacent_gain_error_mad_db': float(np.median(np.abs(diff))),
        'window_abs_gain_error_db': float(np.median(np.abs(ratios[active]))),
    }


def spectrum(audio):
    frames = np.lib.stride_tricks.sliding_window_view(audio, len(SPEC_WINDOW), axis=0)[::256]
    bins = rfft(frames * SPEC_WINDOW, axis=-1)
    return np.sum(bins.real**2 + bins.imag**2, axis=1)


def spectral_reference(audio):
    power = spectrum(audio)
    peak = np.max(power, axis=1, keepdims=True)
    active_frames = peak >= max(peak.max() * 1e-5, 1e-12)
    active_bins = active_frames & (power >= np.maximum(peak * 1e-4, 1e-12))
    quiet_bins = active_frames & (power < peak * 1e-5)
    return power, active_bins, quiet_bins, np.sum(power * active_frames, dtype=np.float64)


def spectral_metrics(audio, reference):
    truth, active, quiet, energy = reference
    if not np.any(active) or energy <= 0:
        return {}
    observed = spectrum(audio)
    ratios = np.log10(np.maximum(observed[active], 1e-16) / truth[active])
    excess = np.maximum(observed[quiet] - truth[quiet], 0).sum(dtype=np.float64)
    return {
        'active_spectral_abs_error_db': float(10 * np.mean(np.abs(ratios), dtype=np.float64)),
        'excess_quiet_bin_energy_db': level_db(excess, energy),
    }


class References:
    def __init__(self, mix, vocals):
        self.mix = mix
        self.vocals = vocals
        self.backing = mix - vocals
        self.vocal_power = dot(vocals, vocals)
        self.backing_power = dot(self.backing, self.backing)
        self.spectra = {}

    def projection(self, audio):
        result = fit_reference_stems(self.backing, self.vocals, audio,
                                     self.backing_power, self.vocal_power)
        if result is None:
            raise ValueError("Degenerate vocal/backing reference projection")
        return result[:2]

    def measure(self, out, pure, strength):
        if out.shape != self.mix.shape or pure.shape != out.shape:
            raise ValueError("Renderer must return aligned stereo waveform with original duration")
        if not np.isfinite(out).all() or not np.isfinite(pure).all():
            raise ValueError("Non-finite renderer output")
        target = self.backing + (1 - strength) * self.vocals
        error = out - target
        pure_error = pure - self.backing
        bgain, vgain = self.projection(out)
        if strength not in self.spectra:
            self.spectra[strength] = spectral_reference(target)
        return {
            'sdr_db': level_db(dot(target, target), dot(error, error)),
            'signed_vocal_gain': vgain,
            'residual_vocal_db': level_db(vgain**2, 1),
            'backing_gain_db': level_db(bgain**2, 1),
            'isolated_backing_sdr_db': level_db(self.backing_power, dot(pure_error, pure_error)),
            **envelope_metrics(out, target),
            **spectral_metrics(out, self.spectra[strength]),
        }

    def matched(self, control, candidate, control_pure, candidate_pure, control_voice, candidate_voice):
        # Equal signed coherent vocal remaining, not just equal total loudness.
        # This oracle scales the already-produced control subtraction; it has no
        # effect on application outputs, training or the nominal comparison.
        if abs(1 - control_voice) < 1e-7:
            raise ValueError("Control removes no measurable vocal component")
        scale = (1 - candidate_voice) / (1 - control_voice)
        matched = self.mix - scale * (self.mix - control)
        matched_pure = self.backing - scale * (self.backing - control_pure)
        target = self.backing + candidate_voice * self.vocals
        c_error, n_error = matched - target, candidate - target
        old = envelope_metrics(matched, target)
        new = envelope_metrics(candidate, target)
        return {
            'control_removal_scale': scale,
            'sdr_gain_db': level_db(dot(c_error, c_error), dot(n_error, n_error)),
            'isolated_backing_sdr_gain_db': level_db(dot(matched_pure-self.backing, matched_pure-self.backing),
                                                     dot(candidate_pure-self.backing, candidate_pure-self.backing)),
            **{k + '_reduction': old[k] - new[k] for k in ('window_gain_iqr_db', 'adjacent_gain_error_mad_db',
                                                          'window_abs_gain_error_db') if k in old and k in new},
        }


@lru_cache(maxsize=1)
def learned(path):
    import flow_postfilter
    return flow_postfilter.load_model(path)


def render_all(mix, vocal, modes, model, seed, priming):
    full = {}
    if any(k in modes for k in LEARNED_MODES):
        import flow_postfilter
        x, v = mix, vocal
        if priming:
            x, v = (np.pad(a, ((priming, 0), (0, 0))) for a in (mix, vocal))
        full = flow_postfilter.render_modes(x, v, learned(model), seed=seed,
                                           modes=[k for k in modes if k in LEARNED_MODES])
        if priming:
            full = {k: audio[priming:] for k, audio in full.items()}
    outputs = {}
    for strength in STRENGTHS:
        level = str(round(strength * 100))
        runs = {'fixed': mix - strength * vocal}
        if 'level' in modes:
            from level_study import process
            runs['level'] = process(mix, vocal, strength=strength)
        for mode in LEARNED_MODES:
            if mode in modes:
                runs[mode] = full[mode] if strength == 1.0 else (1-strength) * mix + strength * full[mode]
        outputs[level] = runs
    return outputs


def run_track(args):
    i, base, row, modes, post_model, separator_model, cache, prior, seed, priming = args
    mix = read_stereo(base / row['mix'])
    vocal = read_stereo(base / row['vocals'])
    ref = References(mix, vocal)
    if cache is None:
        separator = Separator(separator_model)
        frozen = render_array(separator, mix)[0]
        pure_frozen = render_array(separator, ref.backing)[0]
    else:
        p = cache / f'{i:03d}'
        frozen, pure_frozen = (np.load(p/(name+'.npy')) for name in ('mix', 'backing'))
        for audio in (frozen, pure_frozen):
            if audio.shape != mix.shape or audio.dtype != np.float32 or not np.isfinite(audio).all():
                raise ValueError(f'Invalid cached input at {i}')
        b, v = ref.projection(frozen)
        expected = prior['estimated_vocal_projection_coefficients_backing_voice']
        pure_db = level_db(dot(pure_frozen, pure_frozen), ref.backing_power)
        if (prior['track'] != row['id'] or not np.allclose([b,v], expected, atol=1e-7, rtol=1e-6)
                or abs(pure_db-prior['by_strength']['100']['backing_only_waveform_change_db']) > 1e-4):
            raise ValueError(f'Frozen cache does not match reference index {i}')
    rendered = render_all(mix, frozen, modes, post_model, seed, priming)
    isolated = render_all(ref.backing, pure_frozen, modes, post_model, seed, priming)
    scores, pairs = {}, {}
    for level, out in rendered.items():
        strength = int(level)/100
        scores[level] = {k: ref.measure(y, isolated[level][k], strength) for k,y in out.items()}
        pairs[level] = {}
        comparisons = [('fixed',k) for k in modes if k != 'fixed']
        for control, candidate in (('regression','flow'), ('regression','flow-zero'), ('flow-zero','flow')):
            if control in modes and candidate in modes:
                comparisons.append((control, candidate))
        for old, new in comparisons:
            s, t = scores[level][old], scores[level][new]
            metrics = {
                'sdr_gain_db': t['sdr_db']-s['sdr_db'],
                'residual_vocal_change_db': t['residual_vocal_db']-s['residual_vocal_db'],
                'isolated_backing_sdr_gain_db': t['isolated_backing_sdr_db']-s['isolated_backing_sdr_db'],
                **{k+'_reduction':s[k]-t[k] for k in ('window_gain_iqr_db','adjacent_gain_error_mad_db',
                                                      'window_abs_gain_error_db','active_spectral_abs_error_db',
                                                      'excess_quiet_bin_energy_db') if k in s and k in t},
            }
            matched = ref.matched(out[old], out[new], isolated[level][old], isolated[level][new],
                                  s['signed_vocal_gain'], t['signed_vocal_gain'])
            metrics.update({'voice_matched_'+k:v for k,v in matched.items()})
            pairs[level][new+'_vs_'+old] = metrics
    return {'track':row['id'],'samples':len(mix),'nominal':scores,'paired':pairs}


def aggregate(values, ci):
    x = np.array(values, dtype=np.float64)
    p25, median, p75 = np.percentile(x,[25,50,75])
    stats = {'n':len(x), 'median':float(median),'p25':float(p25),'p75':float(p75)}
    if ci:
        rng = np.random.default_rng(SEED)
        bootstrap = x[rng.integers(len(x), size=(2000,len(x)))]
        lo, hi = np.percentile(np.median(bootstrap,axis=1),[2.5,97.5])
        stats.update(positive=int(sum(x > 1e-8)), negative=int(sum(x < -1e-8)),
                     median_bootstrap_95pct=[float(lo),float(hi)])
    return stats


def summarize(rows, field):
    data = {}
    for row in rows:
        for strength, modes in row[field].items():
            for mode, metrics in modes.items():
                target = data.setdefault(strength, {}).setdefault(mode, {})
                for key, value in metrics.items():
                    target.setdefault(key, []).append(value)
    for modes in data.values():
        for metrics in modes.values():
            for k, values in metrics.items():
                metrics[k] = aggregate(values, field == 'paired' and 'control_removal_scale' not in k)
    return data


def compact_tracks(rows):
    # Columns apply to all songs. Preserve individual metrics without repeating
    # the four-part dictionary key hundreds of times for every excerpt.
    columns = [(field, strength, mode, metric)
               for field in ('nominal','paired') for strength, modes in rows[0][field].items()
               for mode, metrics in modes.items() for metric in metrics]
    observations = []
    for row in rows:
        values = [row[field][strength][mode].get(metric) for field, strength, mode, metric in columns]
        observations.append([row['track'], row['samples'],
                             *[round(v, 7) if v is not None else None for v in values]])
    return {'columns':['track','samples', *['.'.join(c) for c in columns]], 'rows':observations}


def run_split(jobs, workers):
    if workers == 1:
        return [run_track(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_track, jobs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--cache',type=Path)
    p.add_argument('--cache-report',type=Path)
    p.add_argument('--separator',type=Path,default=Path('models/vocals.onnx'))
    p.add_argument('--post-model',type=Path,default=Path('models/flow-postfilter-pilot.npz'))
    p.add_argument('--training-report',type=Path,default=Path('results/flow_training_pilot.json'))
    p.add_argument('--modes',nargs='+',choices=('fixed','level',*LEARNED_MODES),
                   default=['fixed','level',*LEARNED_MODES])
    p.add_argument('--flow-seed', type=int, default=SEED)
    p.add_argument('--second-seed', type=int,
                   help='Repeat fixed vs sampled flow with a different latent seed')
    p.add_argument('--live-worker-alignment', action='store_true',
                   help='Also test the live worker 128-sample leading priming phase using fixed and zero-latent flow')
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if not args.modes or 'fixed' not in args.modes or len(set(args.modes)) != len(args.modes):
        p.error('Use distinct modes including fixed')
    if bool(args.cache) != bool(args.cache_report) or args.jobs < 1:
        p.error('Supply both --cache and --cache-report (or neither); jobs must be positive')
    if args.second_seed is not None and ('flow' not in args.modes or args.second_seed == args.flow_seed):
        p.error('Second-seed sensitivity requires sampled flow and a different seed')
    if args.live_worker_alignment and 'flow-zero' not in args.modes:
        p.error('Live alignment check requires flow-zero')
    if sha256_file(args.separator) != MODEL_SHA256:
        raise ValueError('Unexpected separator checkpoint')
    manifest_sha = sha256_file(args.manifest)
    cases = json.loads(args.manifest.read_text())['test']
    if not cases or len({r['id'] for r in cases}) != len(cases):
        raise ValueError('Need nonempty distinct evaluation track IDs')
    cached = [None]*len(cases)
    if args.cache_report:
        previous=json.loads(args.cache_report.read_text())
        if (previous['manifest_sha256']!=manifest_sha or previous['model_sha256']!=MODEL_SHA256
                or len(previous['tracks'])!=len(cases)):
            raise ValueError('Frozen cache is for another model or test split')
        cached=previous['tracks']
    post_sha=sha256_file(args.post_model) if set(LEARNED_MODES).intersection(args.modes) else None
    test_ids = {r['id'] for r in cases}
    if post_sha:
        training = json.loads(args.training_report.read_text())
        if (training['weights_sha256'] != post_sha or training['model_sha256'] != MODEL_SHA256
                or test_ids.intersection(training['tracks'])):
            raise ValueError('Invalid checkpoint provenance or test/train overlap')
    level_sha = None
    if 'level' in args.modes:
        from level_study import WEIGHT_FILE
        level_weights = json.loads(WEIGHT_FILE.read_text())
        if test_ids.intersection(level_weights['training_titles']):
            raise ValueError('Level-control training and test tracks overlap')
        level_sha = sha256_file(WEIGHT_FILE)
    def evaluate(modes, seed, priming=0):
        jobs = [(i,args.manifest.parent,r,modes,args.post_model,args.separator,args.cache,cached[i],seed,priming)
                for i,r in enumerate(cases)]
        return run_split(jobs, args.jobs)
    rows=evaluate(args.modes, args.flow_seed)
    result = {
        'sample_rate': RATE, 'tracks_scored':len(rows),'seconds':sum(r['samples'] for r in rows)/RATE,
        'model_sha256':MODEL_SHA256,'post_model_sha256':post_sha,'level_weights_sha256':level_sha,
        'manifest_sha256':manifest_sha,
        'modes':args.modes, 'flow_seed':args.flow_seed, 'method':[
            'Each ~6.8 s excerpt begins with fresh state. Input is reconstructed from additive decoded stems. All supplied references are scoring-only.',
            'Absolute waveform SDR compares against true backing + (1-strength)*true vocals. The 75% flow/regression result blends full restored backing with 25% original mix.',
            'Reference-relative level error is log RMS(output/reference) in 100 ms windows every 50 ms. Gate by reference only, at -70 dBFS or 35 dB below its loudest window, whichever is higher. Window-gain IQR measures slow extra gain variation. Median absolute adjacent gain-error changes over adjacent active frames measures faster pumping. Both are invariant to a uniform output gain apart from the near-silence floor. These are proxies, not listening-test scores or LUFS.',
            'Coherent vocal level is from a joint whole-excerpt least-squares fit to vocal + backing references; residual vocal dB is 20 log10(abs(signed fitted coefficient)).',
            'Spectral measures use a 1024-sample Hann transform with a 256-sample hop. Sum stereo power per bin. Keep frames whose reference spectral peak is within 50 dB of the clip maximum. Report mean absolute bin-level error for reference bins within 40 dB of their frame peak, and positive excess output energy in bins more than 50 dB below this peak, divided by total reference spectral energy in retained frames. Lower is better. These do not model audibility.',
            'Voice-matched results rescale the comparator subtraction from the mix to match the signed remaining vocal coefficient of the candidate per song. Score both outputs versus true backing plus that residual times true voice. This oracle uses reference stems offline only. Error on pure backing is measured by separately feeding the separator and each postprocessor true backing with no singer. Matched pure-backing uses the same mixture-derived scalar.',
            'Paired deltas are per song before taking medians, positive SDR gain / envelope-error reduction favors the candidate. Negative residual vocal change means less coherent singer. Intervals are 2,000 fixed-seed paired song bootstrap medians, descriptive only; development re-used the broad benchmark in earlier work.',
        ],
        'nominal':summarize(rows,'nominal'), 'paired':summarize(rows,'paired'), 'tracks':compact_tracks(rows)}
    if args.second_seed is not None:
        extra = evaluate(['fixed','flow'], args.second_seed)
        result['seed_sensitivity'] = {'flow_seed':args.second_seed, 'paired':summarize(extra,'paired')}
    if args.live_worker_alignment:
        modes = [m for m in ('fixed','regression','flow-zero') if m in args.modes]
        live = evaluate(modes, args.flow_seed, LIVE_PRIMING)
        result['live_worker_alignment'] = {
            'leading_zero_samples_at_44100_hz': LIVE_PRIMING, 'tracks_scored':len(live),
            'method':('Prefix 128 zero samples to aligned mix and frozen vocal before the postfilter, trim the '
                      'same 128 samples from its result. Do the same for the separately replayed pure backing. '
                      'This matches the native worker postfilter frame origin. File-end analysis still pads the '
                      'waveform with zeros and extends endpoint features for missing context. A continuous stream '
                      'may have subsequent music, and native stop/drain behavior is outside this test.'),
            'nominal':summarize(live,'nominal'), 'paired':summarize(live,'paired')}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
