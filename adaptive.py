"""Causal acoustic-profile correction to the frozen vocal estimate at 44.1 kHz.

Use process() on an aligned mix and estimate. Every call begins a fresh song.
The corresponding native engine keeps its filter and envelope states across
128-frame callbacks. The calibration command reads only the supplied training manifest.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re

import numpy as np
from scipy.signal import lfilter

from audiofile import read_stereo

RATE, HOP = 44100, 128
CUTOFFS = (350, 1600, 5500)
HEADER = Path(__file__).parent / "native/embedded/AdaptiveWeights.h"
FRACTION_FLOOR = 1e-12
LIMITS = (0.25, 1.35)
RAMP = np.arange(1, HOP + 1, dtype=float) / HOP


def _mid_side(audio):
    left, right = np.asarray(audio, dtype=float).T
    return np.column_stack(((left + right) * .5, (left - right) * .5))


def _bands(ms):
    lows = []
    for cutoff in CUTOFFS:
        a = -np.expm1(-2 * np.pi * cutoff / RATE)
        lows.append(lfilter([a], [1, a - 1], ms, axis=0))
    return np.stack((lows[0], lows[1] - lows[0], lows[2] - lows[1], ms - lows[2]), axis=-1)


def _ema(frames, tau):
    a = -np.expm1(-HOP / (RATE * tau))
    return lfilter([a], [1, a - 1], frames, axis=0)


def _analyse(mix, estimate):
    if mix.shape != estimate.shape or mix.ndim != 2 or mix.shape[1] != 2 or not len(mix):
        raise ValueError("Expected a nonempty, aligned stereo mix and estimate")
    pad = (-len(mix)) % HOP
    dry = _bands(np.pad(_mid_side(mix), ((0, pad), (0, 0))))
    voice = _bands(np.pad(_mid_side(estimate), ((0, pad), (0, 0))))
    band_frames = voice.reshape(-1, HOP, 2, 4)
    residual = (dry - voice).reshape(-1, HOP, 2, 4)
    v2 = np.mean(band_frames * band_frames, axis=1)
    r2 = np.mean(residual * residual, axis=1)
    fast_v, fast_r = _ema(v2, .045), _ema(r2, .045)
    slow_v, slow_r = _ema(v2, .8), _ema(r2, .8)
    total_v = fast_v.sum(axis=(1, 2))
    total_r = fast_r.sum(axis=(1, 2))
    vocal_fraction = total_v / (total_v + total_r + FRACTION_FLOOR)
    trusted = (vocal_fraction >= .55) & (total_v > 1e-6)
    shape = np.sqrt(fast_v.sum(axis=1))
    shape /= shape.sum(axis=1, keepdims=True) + FRACTION_FLOOR
    # Only earlier trusted frames form the reference for the current window.
    support = np.r_[0., _ema(trusted.astype(float), 2.)[:-1]]
    shape_sum = np.vstack((np.zeros(4), _ema(shape * trusted[:, None], 2.)[:-1]))
    profile = shape_sum / (support[:, None] + FRACTION_FLOOR)
    confidence = np.minimum(1., support / .12)
    f = np.empty((len(v2), 2, 4, 6))
    f[..., 0] = 1
    f[..., 1] = fast_v / (fast_v + fast_r + FRACTION_FLOOR)
    f[..., 2] = slow_v / (slow_v + slow_r + FRACTION_FLOOR)
    f[..., 3] = (fast_v[:, :1] / (fast_v.sum(axis=1, keepdims=True) + FRACTION_FLOOR))
    f[..., 4] = (confidence[:, None] * (profile - .25))[:, None, :]
    f[..., 5] = (confidence[:, None] * (shape - profile))[:, None, :]
    return band_frames, f


def load_weights(profile=True, path=HEADER):
    key = "ADAPTIVE_WEIGHTS" if profile else "ADAPTIVE_LOCAL_WEIGHTS"
    pattern = rf"{key}\[2\]\[4\]\[6\]\s*=\s*([^;]+);"
    text = re.search(pattern, path.read_text()).group(1)
    return np.asarray(json.loads(text.replace("{", "[").replace("}", "]")), dtype=float)


def _render(bands, features, weights):
    gains = np.clip(np.einsum("hcbf,cbf->hcb", features, weights), *LIMITS)
    prev = np.concatenate((np.ones_like(gains[:1]), gains[:-1]), axis=0)
    interpolated = prev[:, None] + (gains - prev)[:, None] * RAMP[None, :, None, None]
    ms = (bands * interpolated).sum(axis=-1).reshape(-1, 2)
    return np.column_stack((ms[:, 0] + ms[:, 1], ms[:, 0] - ms[:, 1]))


def process(mix, estimate, weights=None, *, profile=True):
    """Return the corrected vocal estimate (before applying the user strength)."""
    if weights is None:
        weights = load_weights(profile)
    return _render(*_analyse(mix, estimate), weights)[:len(mix)].astype(np.float32)


def _training_stats(mix, estimate, target):
    # Linearize the actual gain interpolation around unit gains. With δ=0 the
    # reconstruction exactly equals the existing model, including the first hop.
    bands, f = _analyse(mix, estimate)
    prev = np.concatenate((np.zeros_like(f[:1]), f[:-1]), axis=0)
    error = _mid_side(target - estimate)
    grams, rhs = [], []
    for channel in range(2):
        gram, y = np.zeros((24, 24)), np.zeros(24)
        for start in range(0, len(f), 128):
            stop = min(start + 128, len(f))
            old = prev[start:stop, channel]
            new = f[start:stop, channel]
            values = old[:, None] + (new - old)[:, None] * RAMP[None, :, None, None]
            design = (bands[start:stop, :, channel, :, None] * values).reshape(-1, 24)
            truth = error[start*HOP:stop*HOP, channel]
            design = design[:len(truth)]
            gram += design.T @ design
            y += design.T @ truth
        # Normalize each song once to avoid prioritizing loud masters. Both
        # M and S use the same song normalization, retaining stereo balance.
        power = max(float(np.sum(np.asarray(mix, dtype=float)**2)), 1e-6)
        grams.append(gram / power)
        rhs.append(y / power)
    return np.stack(grams), np.stack(rhs)


def _fit(gram, y):
    local_idx = [band * 6 + feat for band in range(4) for feat in range(4)]
    profile_idx = [band * 6 + feat for band in range(4) for feat in (4, 5)]
    delta = np.zeros((2, 24))
    full_delta = np.zeros_like(delta)
    for ch in range(2):
        g = gram[ch]
        # Ridge shrinks rare features towards unchanged baseline. Constant
        # features in the four bands define the reference energy unit.
        ridge = .0125 * np.mean(np.diag(g)[::6])
        def solve(indices, target):
            block = g[np.ix_(indices, indices)]
            return np.linalg.solve(block + (ridge + 1e-12) * np.eye(len(indices)), target[indices])
        delta[ch, local_idx] = solve(local_idx, y[ch])
        full_delta[ch] = delta[ch]
        # Nested fit: without trusted evidence full mode reduces exactly to
        # the local-only model. The two profile features fit its residual.
        full_delta[ch, profile_idx] = solve(profile_idx, y[ch] - g @ delta[ch])
    local, full = delta.reshape(2, 4, 6), full_delta.reshape(2, 4, 6)
    local[..., 0] += 1
    full[..., 0] += 1
    return local, full


def _coherent_voice(vocal, backing, estimate):
    # Partial regression removes correlation of the two aligned references.
    vv, bb, bv = (np.vdot(a, b) for a,b in ((vocal, vocal), (backing, backing), (backing, vocal)))
    if min(vv, bb) < 1e-6:
        return np.nan
    residual = vocal - backing * (bv / bb)
    return np.vdot(residual, estimate) / max(1e-12, np.vdot(residual, vocal))


def fit(manifest, model, cache, header, metadata):
    from pipeline import Separator, render_array
    from stem import MODEL_SHA256
    rows = json.loads(manifest.read_text())["train"]
    if hashlib.sha256(model.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError("Unexpected model SHA-256")
    if not rows:
        raise ValueError("No training stems")
    splitter = Separator(model)
    cache.mkdir(parents=True, exist_ok=True)
    def inputs(i, row):
        x = read_stereo(manifest.parent / row["mix"])
        y = read_stereo(manifest.parent / row["vocals"])
        key = hashlib.sha256(x.tobytes() + bytes.fromhex(MODEL_SHA256)).hexdigest()
        path = cache / (key + ".npy")
        if path.exists():
            v = np.load(path)
        else:
            v, _ = render_array(splitter, x)
            np.save(path, v)
        if v.shape != x.shape:
            raise ValueError(f"Invalid cached estimate for song {i}")
        return x, v, y
    g, rhs = np.zeros((2, 24, 24)), np.zeros((2, 24))
    for i, row in enumerate(rows):
        dg, dy = _training_stats(*inputs(i, row))
        g += dg
        rhs += dy
    local, full = _fit(g, rhs)
    # Match the training songs' typical coherent vocal removal. Reuse the
    # local calibration for both modes to preserve the evidence-free fallback.
    scales = []
    for i, row in enumerate(rows):
        x, v, y = inputs(i, row)
        y, b = y.astype(float), (x - y).astype(float)
        adapted = process(x, v, weights=local)
        fixed = _coherent_voice(y, b, v)
        learned = _coherent_voice(y, b, adapted)
        if fixed > .05 and learned > .05:
            scales.append(fixed / learned)
    scale = float(np.clip(np.median(scales), .85, 1.15))
    local *= scale
    full *= scale
    header.parent.mkdir(parents=True, exist_ok=True)
    output = ["// Generated by adaptive.py using released training excerpts only.", "#pragma once"]
    for name, weights in (("ADAPTIVE_LOCAL_WEIGHTS", local), ("ADAPTIVE_WEIGHTS", full)):
        output.append(f"static const double {name}[2][4][6] = {{")
        for i, channel in enumerate(weights):
            output.append("    {")
            for j, band in enumerate(channel):
                comma = "," if j < len(channel) - 1 else ""
                output.append("        {" + ", ".join(format(v, ".16g") for v in band) + "}" + comma)
            output.append("    }" + ("," if i < len(weights) - 1 else ""))
        output += ["};", ""]
    header.write_text("\n".join(output))
    info = dict(training_tracks=len(rows), model_sha256=MODEL_SHA256,
                train_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                train_mixes=[hashlib.sha256((manifest.parent / r['mix']).read_bytes()).hexdigest() for r in rows],
                alignment="Existing aligned estimate, half-open 128-frame packets; no extra output delay",
                ridge_reference_fraction=.0125, weight_limits=LIMITS, train_only_gain_scale=scale,
                weights_sha256=hashlib.sha256(header.read_bytes()).hexdigest())
    metadata.write_text(json.dumps(info, indent=2) + "\n")
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True, help="Prepared training manifest (train.json)")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True, help="Directory for aligned, content-addressed frozen predictions")
    p.add_argument("--header", type=Path, default=HEADER)
    p.add_argument("--metadata", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(fit(args.train, args.model, args.cache, args.header, args.metadata), indent=2))
