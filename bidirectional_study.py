"""Bounded-lookahead forward/reverse StemgenRT experiment on aligned stereo files.

From accompaniment-lab, score the full panel and then benchmark one excerpt::

    python bidirectional_study.py /path/to/test.json --step 1 --jobs 4 --output full.json
    python bidirectional_study.py /path/to/test.json --timing-only --output timing.json

The pilot selected manifest entries 0, 5, ... with --step 5. The completed panel
combines those entries with the complementary test songs. No fitting is involved.
"""
from __future__ import annotations

import argparse
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort

from audiofile import read_stereo
from evaluate import track_scores
from pipeline import HOP, RATE, render_array
from stem import MODEL_SHA256, StemVocal

STRIDE = 1024
OVERLAP = HOP
TILE = STRIDE + OVERLAP
HORIZONS = (0, 1024, 4096, 8192)
SILENCE = np.zeros((HOP, 2), dtype=np.float32)
FADE = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, OVERLAP))).astype(np.float32)[:, None]


@lru_cache(maxsize=1)
def load_model(model_path):
    return StemVocal(model_path)


def silence_prefixes(stream, *, horizons=HORIZONS):
    # A fixed-length reversed input for every horizon. Unknown future
    # samples at the far end are zero. Each such prefix has identical state
    # across tiles; reuse exactly that state to avoid redundant zero inference.
    stream.reset()
    prefixes = {}
    for length in range(0, max(horizons) + HOP, HOP):
        horizon = max(horizons) - length
        if horizon in horizons:
            prefixes[horizon] = (stream.states, stream.previous, stream.ready)
        if length < max(horizons):
            stream.step(SILENCE)
    return prefixes


def reverse_replay(stream, padded_mix, length, horizon, prefix, *, stride=STRIDE):
    tile_size = stride + OVERLAP
    reverse_output = np.empty((length, 2), dtype=np.float32)
    tail = None
    block_times = []
    for start in range(0, length, stride):
        tick = perf_counter()
        # Step assigns fresh states and previous input, so the snapshot stays immutable.
        stream.states, stream.previous, stream.ready = prefix
        reversed_input = np.ascontiguousarray(padded_mix[start:start + tile_size + horizon][::-1])
        for pos in range(0, horizon, HOP):
            stream.step(reversed_input[pos:pos + HOP])
        tile = np.empty((tile_size, 2), dtype=np.float32)
        # Discard the first output, which corresponds to the preceding input hop.
        stream.step(reversed_input[horizon:horizon + HOP])
        for end in range(HOP, tile_size + HOP, HOP):
            pos = horizon + end
            following = SILENCE if end == tile_size else reversed_input[pos:pos + HOP]
            _, estimate = stream.step(following)
            tile[tile_size - end:tile_size - end + HOP] = estimate[::-1]
        if tail is not None:
            tile[:OVERLAP] = (1 - FADE) * tail + FADE * tile[:OVERLAP]
        count = min(stride, length - start)
        reverse_output[start:start + count] = tile[:count]
        tail = tile[stride:]
        block_times.append(perf_counter() - tick)
    return reverse_output, np.asarray(block_times)


def measure(args, *, timing=False, stride=STRIDE, horizons=HORIZONS):
    model, base, entry = args
    mix = read_stereo(base / entry['mix'])
    vocals = read_stereo(base / entry['vocals'])
    duration = len(mix) / RATE
    stream = load_model(model)
    prefixes = silence_prefixes(stream, horizons=horizons)
    padded = np.pad(mix, ((0, stride + OVERLAP + max(horizons)), (0, 0)))
    tick = perf_counter()
    forward, hop_ms = render_array(stream, mix)
    forward_sec = perf_counter() - tick
    results = {'forward': dict(track_scores(mix, vocals, forward), compute_seconds=forward_sec,
                               rtf=forward_sec / duration)}
    if timing:
        # Model emits its first song sample on call two. Charge the initial
        # priming call to block one, and the final flush to its own last block.
        hops_per_block = stride // HOP
        forward_blocks_ms = np.add.reduceat(hop_ms[1:], np.arange(0, len(hop_ms) - 1, hops_per_block))
        forward_blocks_ms[0] += hop_ms[0]
        results['forward'].update(block_stats(forward_blocks_ms, stride=stride))
    for horizon in horizons:
        tick = perf_counter()
        reverse, block_times = reverse_replay(stream, padded, len(mix), horizon, prefixes[horizon], stride=stride)
        estimate = (forward + reverse) * np.float32(0.5)
        elapsed = forward_sec + perf_counter() - tick
        results[str(horizon)] = dict(track_scores(mix, vocals, estimate), compute_seconds=elapsed,
                                     rtf=elapsed / duration,
                                     reverse_only_block_p95_ms=float(np.percentile(block_times, 95) * 1000))
        if timing:
            # Sum each aligned forward block and reverse tile's timed work.
            # This is a serial compute budget proxy, not an audio-device timing.
            results[str(horizon)].update(block_stats(forward_blocks_ms + block_times * 1000, stride=stride))
    return {'id': entry['id'], 'seconds': duration, 'results': results}


def block_stats(ms, *, stride=STRIDE):
    return {'timed_strides': len(ms), 'stride_budget_ms': stride / RATE * 1000,
            'p50_compute_ms_per_stride': float(np.percentile(ms, 50)),
            'p95_compute_ms_per_stride': float(np.percentile(ms, 95)),
            'p99_compute_ms_per_stride': float(np.percentile(ms, 99)),
            'strides_exceeding_budget': int(np.count_nonzero(ms > stride / RATE * 1000))}



def summarize(tracks, *, horizons=HORIZONS):
    summary = {}
    for mode in ('forward', *map(str, horizons)):
        rows = [t['results'][mode] for t in tracks]
        result = {'median_sdr_db': float(np.median([r['accompaniment_sdr_db'] for r in rows])),
                  'median_rtf': float(np.median([r['rtf'] for r in rows]))}
        for control in ('forward', '0'):
            for metric in ('accompaniment_sdr_db', 'instrument_only_sdr_db'):
                values = [r[metric] - t['results'][control][metric] for r, t in zip(rows, tracks)
                          if r[metric] is not None and t['results'][control][metric] is not None]
                result[f'{metric}_vs_{control}'] = {'scored': len(values), 'wins': sum(v > 0 for v in values),
                                                     'median_db': float(np.median(values)) if values else None}
        summary[mode] = result
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--model', type=Path, default=Path(__file__).parent / 'models/vocals.onnx')
    parser.add_argument('--step', type=int, default=1, help='Score entries 0, step, 2*step, ...')
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--timing-only', action='store_true',
                        help='Benchmark the first excerpt on one thread in the current process')
    args = parser.parse_args()
    if args.step < 1 or args.jobs < 1:
        parser.error('step and jobs must be positive')
    entries = json.loads(args.manifest.read_text())['test'][::args.step]
    work = [(args.model.resolve(), args.manifest.resolve().parent, entry) for entry in entries]
    if args.timing_only:
        if args.jobs != 1:
            parser.error('timing-only uses one worker')
        result = measure(work[0], timing=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
        return
    tick = perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        tracks = []
        for track in pool.map(measure, work):
            tracks.append(track)
            print(f'{len(tracks)}/{len(work)} {track["id"]}', flush=True)
    result = {'model_sha256': MODEL_SHA256, 'hardware_arch': platform.machine(),
              'macos': platform.mac_ver()[0], 'onnxruntime': ort.__version__, 'provider': 'CPUExecutionProvider',
              'workers': args.jobs, 'intra_threads_per_worker': 1, 'selection_step': args.step,
              'sample_rate': RATE, 'model_hop_samples': HOP, 'output_stride_samples': STRIDE,
              'raised_cosine_overlap_samples': OVERLAP, 'fixed_reverse_window_samples': TILE + max(HORIZONS),
              'extra_future_samples_after_tile_end': HORIZONS, 'reverse_weight': 0.5,
              'removal_strength': 1.0, 'wall_seconds': perf_counter() - tick,
              'methods': 'Continuously rendered causal forward pass plus a tile-local reversed pass. '
                         'The fixed reverse window substitutes zeros for unavailable future, and the end of '
                         'each clip is zero-padded. Tile outputs have 128-sample cosine crossfades. Waiting '
                         'from tile start to final required input is 1152 samples + horizon. Compute RTF '
                         'is measured forward plus reverse wall time per clip duration (no scoring, setup, '
                         'audio I/O or real-time pacing); parallel jobs contend for CPU.',
              'summary': summarize(tracks), 'tracks': tracks}
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
