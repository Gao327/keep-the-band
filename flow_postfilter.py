"""Small CPU conditional-flow pilot for stereo music stem restoration.

Predict a bounded gain correction to existing source spectra. The direct
regressor uses the same features, targets and network dimensions. No model here
generates missing waveform content from scratch. Arrays are stereo time-major.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.fft import irfft, rfft
from scipy.signal import lfilter

from audiofile import read_stereo
from pipeline import Separator, render_array
from stem import MODEL_SHA256

RATE = 44100
HOP = 512
FFT = 2 * HOP
EDGES = np.array([0, 3, 6, 10, 16, 25, 40, 64, 100, 157, 245, 360, 513])
BANDS = len(EDGES) - 1
CONTEXT = 24
EPS = 1e-8
LIMIT = 0.25
SEED = 20261211
STEPS = 4
RHO = 0.85
NOISE_SCALE = 0.25
UNITS = 48
GAIN_ALPHA = 0.3
FEATURES = 19
WINDOW = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FFT) / FFT)).astype(np.float32)
BIN_BAND = np.repeat(np.arange(BANDS), np.diff(EDGES))
DEFAULT_WEIGHTS = Path(__file__).parent / 'models' / 'flow-postfilter-pilot.npz'


def _stft(audio):
    if audio.ndim != 2 or audio.shape[1] != 2 or len(audio) == 0:
        raise ValueError('Expected a non-empty stereo waveform')
    signal = np.asarray(audio, dtype=np.float32)
    pad_right = HOP + (-len(signal)) % HOP
    padded = np.pad(signal, ((HOP, pad_right), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT, axis=0)[::HOP]
    return rfft(frames * WINDOW, axis=-1)


def _band_mean(spectrum):
    # Inputs contain one real statistic per time, channel, bin.
    per_bin = spectrum.mean(axis=1, dtype=np.float64)
    return np.add.reduceat(per_bin, EDGES[:-1], axis=1) / np.diff(EDGES)


def _energy(spectrum):
    return _band_mean(spectrum.real**2 + spectrum.imag**2)


def _cross(left, right):
    return _band_mean(left.real * right.real + left.imag * right.imag)


def _means(values, before, after):
    padded = np.pad(values, [(before, after)] + [(0, 0)] * (values.ndim - 1), mode='edge')
    total = np.concatenate((np.zeros_like(padded[:1]), padded.cumsum(axis=0)), axis=0)
    width = before + after + 1
    return (total[width:] - total[:-width]) / width


def _frontend(mix, vocal):
    if mix.shape != vocal.shape:
        raise ValueError('Inputs must be aligned stereo arrays of equal length')
    backing = np.asarray(mix - vocal, dtype=np.float32)
    b, v = _stft(backing), _stft(vocal)
    eb, ev, cross = _energy(b), _energy(v), _cross(b, v)
    side_b = _energy((b[:, :1] - b[:, 1:]) * 0.5)
    side_v = _energy((v[:, :1] - v[:, 1:]) * 0.5)
    energy = eb + ev
    local = np.stack((
        np.clip(np.log((eb + EPS) / (ev + EPS)), -8, 8),
        cross / np.sqrt((eb + EPS) * (ev + EPS)),
        side_b / (eb + EPS), side_v / (ev + EPS),
        np.clip(np.log((energy + EPS) / (energy.mean(axis=1, keepdims=True) + EPS)), -8, 8),
        np.clip(np.log10(energy + EPS), -7, 4),
    ), axis=-1)
    # Edge replication explicitly defines startup and EOF in the reference.
    past = _means(np.concatenate((local[:1], local[:-1])), CONTEXT - 1, 0)
    future = _means(np.concatenate((local[1:], local[-1:])), 0, CONTEXT - 1)
    position = np.broadcast_to(np.linspace(-1, 1, BANDS)[None, :, None], local.shape[:2] + (1,))
    features = np.concatenate((local, past, future, position), axis=2)
    return features.astype(np.float32), backing, b, v, (eb, ev, cross)


def _target(backing, truth, b, v, gram):
    # A bounded, ridge-regularized local least-squares oracle. Targets and labels
    # can access isolated clean stems during training; inference never does.
    delta = _stft(truth - backing)
    eb, ev, cross, db, dv = (_means(x, 4, 4) for x in (*gram, _cross(b, delta), _cross(v, delta)))
    ridge = 0.03 * (eb + ev) + 1e-6
    eb, ev = eb + ridge, ev + ridge
    det = eb * ev - cross**2
    a = (db * ev - dv * cross) / det
    d = (dv * eb - db * cross) / det
    return np.clip(np.stack((a, d), axis=-1) / LIMIT, -1, 1).astype(np.float32)


def _hash32(x):
    x = np.asarray(x, dtype=np.uint32)
    x = (x ^ (x >> 16)) * np.uint32(0x7feb352d)
    x = (x ^ (x >> 15)) * np.uint32(0x846ca68b)
    return x ^ (x >> 16)


def _noise(frames, seed):
    if seed is None:
        return np.zeros((frames, BANDS, 2), dtype=np.float32)
    # Hash one counter per frame/band, followed by Box-Muller. Only the AR state
    # and frame counter need to survive between live callback packets.
    key = np.arange(frames * BANDS, dtype=np.uint32) + np.uint32(seed & 0xffffffff)
    u1 = (_hash32(key * np.uint32(2)).astype(float) + .5) / 4294967296.
    u2 = (_hash32(key * np.uint32(2) + np.uint32(1)).astype(float) + .5) / 4294967296.
    radius = np.sqrt(-2 * np.log(u1))
    eps = np.stack((radius*np.cos(2*np.pi*u2), radius*np.sin(2*np.pi*u2)), axis=-1)
    eps = eps.reshape(frames, BANDS, 2) * NOISE_SCALE
    scale = np.sqrt(1 - RHO**2)
    eps[0] /= scale  # stationary variance also at startup
    return lfilter([scale], [1, -RHO], eps, axis=0).astype(np.float32)


def _network(x, p, hidden=False):
    h1 = np.tanh(x @ p[0] + p[1])
    h2 = np.tanh(h1 @ p[2] + p[3])
    out = h2 @ p[4] + p[5]
    return (out, h1, h2) if hidden else out


def load_model(path=DEFAULT_WEIGHTS):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}


def _predict(features, model, mode, seed):
    cond = ((features - model['mean']) / model['std']).reshape(-1, FEATURES)
    t, bands = features.shape[:2]
    x = np.zeros((len(cond), FEATURES + 3), np.float32)
    x[:, :FEATURES] = cond
    if mode == 'regression':
        pred = _network(x, [model[f'direct_{i}'] for i in range(6)])
    elif mode in ('flow', 'flow-zero'):
        params = [model[f'flow_{i}'] for i in range(6)]
        pred = _noise(t, None if mode == 'flow-zero' else seed).reshape(-1, 2)
        for k in range(STEPS):
            x[:, FEATURES:FEATURES+2] = pred
            x[:, -1] = k / STEPS
            pred = pred + _network(x, params) / STEPS
    else:
        raise ValueError(f'Unknown mode: {mode}')
    coeffs = LIMIT * np.clip(pred.reshape(t, bands, 2), -1, 1)
    return lfilter([GAIN_ALPHA], [1, GAIN_ALPHA-1], coeffs, axis=0).astype(np.float32)


def _decode(backing, b, v, coeffs):
    m = coeffs[:, BIN_BAND]
    correction = irfft(m[:, None, :, 0] * b + m[:, None, :, 1] * v, n=FFT, axis=-1)
    correction *= WINDOW
    pairs = correction[:-1, :, HOP:] + correction[1:, :, :HOP]
    audio = pairs.transpose(0, 2, 1).reshape(-1, 2)[:len(backing)]
    return (backing + audio).astype(np.float32)


def render_modes(mix, frozen_vocal, model, seed=SEED, modes=('regression', 'flow', 'flow-zero')):
    features, backing, b, v, _ = _frontend(mix, frozen_vocal)
    return {mode: _decode(backing, b, v, _predict(features, model, mode, seed)) for mode in modes}


def render(mix, frozen_vocal, model, mode='flow', seed=SEED):
    return render_modes(mix, frozen_vocal, model, seed, (mode,))[mode]


def _train_model(x, y, flow):
    # Same batch sequence, starting network, optimizer and nominal parameter count.
    data_rng, noise_rng, init_rng = [np.random.default_rng(s) for s in (39, 141, 92)]
    dims = (FEATURES + 3, UNITS, UNITS, 2)
    params = []
    for left, right in zip(dims[:-1], dims[1:]):
        w = init_rng.normal(0., np.sqrt(2 / (left + right)), (left, right))
        params.extend((w.astype(np.float32), np.zeros(right, np.float32)))
    m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    updates, batch = 2400, 512
    history = []
    for step in range(1, updates + 1):
        indices = data_rng.integers(len(x), size=batch)
        inputs = np.zeros((batch, FEATURES + 3), dtype=np.float32)
        inputs[:, :FEATURES] = x[indices]
        targets = y[indices]
        if flow:
            noise = (noise_rng.standard_normal((batch, 2)) * NOISE_SCALE).astype(np.float32)
            time = noise_rng.uniform(size=(batch, 1)).astype(np.float32)
            inputs[:, FEATURES:FEATURES+2] = (1 - time) * noise + time * targets
            inputs[:, -1:] = time
            targets = targets - noise
        pred, h1, h2 = _network(inputs, params, hidden=True)
        error = pred - targets
        grad = error * (2 / (batch * 2))
        g2 = (grad @ params[4].T) * (1 - h2**2)
        g1 = (g2 @ params[2].T) * (1 - h1**2)
        grads = [inputs.T @ g1, g1.sum(0), h1.T @ g2, g2.sum(0), h2.T @ grad, grad.sum(0)]
        lr = .001 * (.15 + .85 * (1 + np.cos(np.pi * step / updates)) / 2)
        for i, p in enumerate(params):
            m[i] = 0.9 * m[i] + 0.1 * grads[i]
            v[i] = 0.999 * v[i] + 0.001 * grads[i]**2
            p -= lr * (m[i] / (1 - .9**step)) / (np.sqrt(v[i] / (1 - .999**step)) + 1e-8)
        if step in (1, 600, 1200, 1800, 2400):
            history.append(float(np.mean(error**2)))
    return params, history


def fit(manifest, weights_path, report_path, model_path, cache):
    start = perf_counter()
    items = json.loads(manifest.read_text())['train']
    if not items or hashlib.sha256(model_path.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError('Expected the project frozen model and a nonempty train split')
    rows_x, rows_y, hashes, titles = [], [], [], []
    separator = None
    for row in items:
        mix_path = manifest.parent / row['mix']
        mix = read_stereo(mix_path)
        vocal = read_stereo(manifest.parent / row['vocals'])
        digest = hashlib.sha256(mix_path.read_bytes()).hexdigest()
        aligned = manifest.parent / row['estimate'] if 'estimate' in row else None
        if aligned is not None and aligned.exists():
            frozen = read_stereo(aligned)
        elif (cache / (digest+'.npy')).is_file():
            frozen = np.load(cache / (digest+'.npy'))
        else:
            if separator is None:
                separator = Separator(model_path)
            frozen, _ = render_array(separator, mix)
            cache.mkdir(parents=True, exist_ok=True)
            np.save(cache / (digest+'.npy'), frozen)
        if frozen.shape != mix.shape or not np.isfinite(frozen).all():
            raise ValueError('Invalid aligned training estimate')
        features, backing, b, v, gram = _frontend(mix, frozen)
        rows_x.append(features.reshape(-1, FEATURES))
        rows_y.append(_target(backing, mix-vocal, b, v, gram).reshape(-1, 2))
        hashes.append(digest)
        titles.append(row.get('id', row['mix']))
    x, y = np.concatenate(rows_x), np.concatenate(rows_y)
    mean, std = x.mean(0, dtype=np.float64).astype(np.float32), x.std(0, dtype=np.float64).astype(np.float32)
    std = np.maximum(std, .05)
    x = (x - mean) / std
    training_features_sec = perf_counter() - start
    params = {'mean': mean, 'std': std}
    training = {}
    for label in ('direct','flow'):
        tick = perf_counter()
        p, losses = _train_model(x, y, label == 'flow')
        params.update({f'{label}_{i}': array for i, array in enumerate(p)})
        training[label] = {'seconds': perf_counter()-tick, 'periodic_batch_loss': losses}
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(weights_path, **params)
    report = {'model_sha256':MODEL_SHA256,'weights_sha256':hashlib.sha256(weights_path.read_bytes()).hexdigest(),
              'tracks':titles,'train_mix_sha256':hashes,'n_examples':len(x),'train_audio_seconds':(sum(len(read_stereo(manifest.parent/r['mix'])) for r in items)/RATE),
              'parameters_per_mode':sum(p.size for p in params.values())//2 - FEATURES,
              'feature_extraction_seconds':training_features_sec,'training':training,'hardware':platform.machine(),
              'numpy':np.__version__,'hop':HOP,'fft':FFT,'feature_context_hops_each_direction':CONTEXT,
              'max_input_required_from_hop_start_samples':FFT + CONTEXT*HOP,
              'flow_solver':'4 Euler steps of straight-line conditional flow matching',
              'latent':'stationary Gaussian AR(1) per band/dimension, rho=0.85, std=0.25; same normal marginal in training',
              'objective':'uniform per band-frame MSE to signed ridge oracle masks, normalized to ±1. No test data or evaluation-driven tuning.',
              'normalization':'fixed training-only feature standardization',
              'backing_correction':'0.25-clipped gains on B and V, smoothed (alpha=.3); overlap-add into original backing',
              'weight_license':'CC BY-NC-SA 4.0; see native/licenses/Adaptive-training-tracks.txt for source credits'}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report,indent=2)+'\n')
    print(f'Fit {len(items)} excerpts, {len(x)} band-frames in {perf_counter()-start:.1f}s; {weights_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--separator', type=Path, default=Path(__file__).parent/'models/vocals.onnx')
    parser.add_argument('--cache', type=Path, required=True)
    args = parser.parse_args()
    fit(args.train, args.weights, args.report, args.separator, args.cache)
