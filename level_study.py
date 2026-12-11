"""Train/evaluate a bounded stereo gain correction for frozen 44.1-kHz stems.

This predicts the error in the separated backing's envelope, not a program
loudness. The physical recording, a clean reference, artist ID and its gain
history are never required at playback. License for distributed fitted values:
CC BY-NC-SA 4.0; originating artists are listed in native/licenses/Adaptive-training-tracks.txt.
"""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from audiofile import read_stereo

RATE, HOP = 44100, 882
SHORT_RADIUS, LONG_RADIUS, GAIN_RADIUS = 2, 10, 3
GAIN_LIMIT_DB = 2.0
RIDGE = .15
WEIGHT_FILE = Path(__file__).parent / 'results' / 'level_weights.json'


def box(frames, radius):
    """Centered average; clamp the sequence endpoints to available data."""
    extended = np.pad(frames, ((radius, radius),) + ((0, 0),)*(frames.ndim-1), mode='edge')
    sums = np.cumsum(extended, axis=0, dtype=np.float64)
    sums = np.concatenate((np.zeros_like(sums[:1]), sums))
    width = 2 * radius + 1
    return (sums[width:] - sums[:-width]) / width


def powers(audio):
    return np.einsum('nsc,nsc->n', audio, audio, dtype=np.float64) / (audio.shape[1]*audio.shape[2])


def moments(backing, voice):
    e_b, e_v = powers(backing), powers(voice)
    cross = np.einsum('nsc,nsc->n', backing, voice, dtype=np.float64) / (HOP*2)
    mid_b = np.mean(np.square(.5*(backing[..., 0] + backing[..., 1])), axis=1)
    mid_v = np.mean(np.square(.5*(voice[..., 0] + voice[..., 1])), axis=1)
    return np.stack((e_b, e_v, cross, mid_b, mid_v), axis=-1)


def subbands(audio):
    lowpasses = []
    for cutoff in (250, 2200):
        a = -np.expm1(-2*np.pi*cutoff/RATE)
        lowpasses.append(lfilter([a], [1, a-1], audio, axis=0))
    return lowpasses[0], lowpasses[1]-lowpasses[0], audio-lowpasses[1]


def normalized(m):
    b, v = np.maximum(m[..., 0], 0), np.maximum(m[..., 1], 0)
    return np.stack((v/(b+v+1e-12), m[..., 2]/np.sqrt((b+1e-12)*(v+1e-12)),
                     m[..., 3]/(b+1e-12), m[..., 4]/(v+1e-12)), axis=-1)


def inputs(mix, estimate):
    if mix.shape != estimate.shape or mix.ndim != 2 or mix.shape[1] != 2 or len(mix) == 0:
        raise ValueError('Expected nonempty aligned stereo inputs')
    pad = (-len(mix)) % HOP
    b = np.pad(np.asarray(mix-estimate, dtype=np.float64), ((0, pad), (0, 0)))
    v = np.pad(np.asarray(estimate, dtype=np.float64), ((0, pad), (0, 0)))
    # The last short hop is zero-extended in both signals.
    shape = (-1, HOP, 2)
    mb = [moments(b.reshape(shape), v.reshape(shape))]
    for band_b, band_v in zip(subbands(b), subbands(v)):
        mb.append(moments(band_b.reshape(shape), band_v.reshape(shape)))
    aggregate = np.stack(mb, axis=1)
    short = normalized(box(aggregate, SHORT_RADIUS))
    long = normalized(box(aggregate, LONG_RADIUS))
    observations = np.column_stack((short.reshape(len(short), -1), (short-long).reshape(len(short), -1)))
    # Back off when the separator estimated very little vocal energy. The gate is
    # continuous between a 0.5% and 8% broadband vocal energy fraction.
    gate = np.clip((short[:, 0, 0]-.005)/.075, 0, 1)
    return observations, gate, box(aggregate[:, 0, 0], SHORT_RADIUS)


def training_row(mix, frozen, vocals):
    x, gate, before = inputs(mix, frozen)
    b = mix-vocals
    b = np.pad(b, ((0, (-len(b)) % HOP), (0, 0))).reshape(-1, HOP, 2)
    target = box(powers(b), SHORT_RADIUS)
    usable = (target > max(float(target.max())*1e-4, 1e-9)) & (before > 1e-9)
    if not usable.any():
        raise ValueError('No energetic reference backing frames')
    # Clamp the learning target; a single correction cannot reconstruct missing
    # notes or transform an isolated vocal leak into the absent instrument.
    correction = np.clip(10*np.log10((target+1e-12)/(before+1e-12)), -3, 3)
    return x[usable], gate[usable], correction[usable]


def fit(rows):
    # Every excerpt contributes equal mass; correlated adjacent hops are not IID.
    x = np.concatenate([r[0] for r in rows])
    gate = np.concatenate([r[1] for r in rows])
    y = np.concatenate([r[2] for r in rows])
    mass = np.concatenate([np.full(len(r[0]), 1/(len(rows)*len(r[0]))) for r in rows])
    center = mass @ x
    scale = np.maximum(np.sqrt(mass @ (x-center)**2), .05)
    z = gate[:, None] * np.column_stack((np.ones(len(x)), (x-center)/scale))
    ridge = np.full(z.shape[1], RIDGE)
    ridge[0] = .01
    coef = np.linalg.solve(z.T @ (mass[:, None]*z) + np.diag(ridge), z.T @ (mass*y))
    return {'center': center.tolist(), 'scale': scale.tolist(), 'coef': coef.tolist()}


@lru_cache(maxsize=1)
def coefficients():
    parameters = json.loads(WEIGHT_FILE.read_text())
    return {k: np.asarray(parameters[k]) for k in ('center', 'scale', 'coef')}


def process(mix, vocal_estimate, strength=1.0):
    return render(mix, vocal_estimate, strength, coefficients())


def render(mix, estimate, strength, weights):
    if not 0 <= strength <= 1:
        raise ValueError('Strength must be between zero and one')
    if strength == 0:
        return np.array(mix, copy=True, dtype=np.float32)
    x, gate, _ = inputs(mix, estimate)
    coef = np.asarray(weights['coef'])
    predicted = (coef[0] + ((x - weights['center']) / weights['scale']) @ coef[1:]) * gate
    gain_db = box(np.clip(predicted, -GAIN_LIMIT_DB, GAIN_LIMIT_DB), GAIN_RADIUS)
    # Centers of fixed hops, including the partial last hop. One-hop
    # interpolation, 10 centered feature hops and three gain hops plus block
    # completion bound total input wait to 15*20 ms = 300 ms, excluding I/O.
    centers = (np.arange(len(x))+.5)*HOP - .5
    curve = np.interp(np.arange(len(mix)), centers, gain_db)
    gain = 10**(curve/20)
    backing = np.asarray(mix-estimate, dtype=np.float64)
    return ((1-strength)*mix + strength*gain[:, None]*backing).astype(np.float32)


def train(manifest, save):
    data = json.loads(manifest.read_text())['train']
    allowed_file = Path(__file__).parent / 'native/licenses/Adaptive-training-tracks.txt'
    if [r['id'] for r in data] != allowed_file.read_text().splitlines():
        raise ValueError('The published pilot fits exactly the 40 permitted training excerpts in manifest order')
    rows = []
    for track in data:
        mix, frozen, vocals = (read_stereo(manifest.parent/track[k]) for k in ('mix','estimate','vocals'))
        rows.append(training_row(mix, frozen, vocals))
    weights = fit(rows)
    weights.update(license='CC BY-NC-SA 4.0', training_titles=[r['id'] for r in data],
                   frozen_vocal_model='StemgenRT', train_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                   sample_rate=RATE, hop=HOP, max_gain_db=GAIN_LIMIT_DB, ridge=RIDGE,
                   feature_radii_hops=[SHORT_RADIUS,LONG_RADIUS],gain_smoothing_radius_hops=GAIN_RADIUS)
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(weights, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', required=True, type=Path)
    parser.add_argument('--weights', default=WEIGHT_FILE, type=Path)
    args = parser.parse_args()
    train(args.train, args.weights)
