"""Measure a frozen forward/reverse vocal ensemble with wider buffered playback tiles.

Run from accompaniment-lab:
    .venv/bin/python bidirectional_music.py /path/to/prepared-musdb7/test.json \
        --output results/bidirectional_music.json --jobs 3
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import onnxruntime as ort

from bidirectional_study import measure, summarize, OVERLAP
from pipeline import HOP, RATE
from stem import MODEL_SHA256

STRIDE = 4096
HORIZONS = (0, 8192, 16384)
TILE = STRIDE + OVERLAP


def score_entry(work):
    return measure(work, stride=STRIDE, horizons=HORIZONS)


def add_timing(result, work, destination):
    result['single_process_compute'] = measure(work, timing=True, stride=STRIDE, horizons=HORIZONS)
    result['single_process_note'] = (
        'One contiguous ~6.8s excerpt, one process, one ORT intra-op thread per pass. '
        'Forward and reverse times summed by stride, no audio device. Other workstation load can vary.'
    )
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--model', type=Path,
                        default=Path(__file__).parent / 'models/vocals.onnx')
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--retime', action='store_true',
                        help='Rerun only the single-process benchmark of an existing matching report')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')

    entries = json.loads(args.manifest.read_text())['test']
    indices = list(range(2, len(entries), 5))
    if len(entries) != 50 or len(indices) != 10:
        parser.error('This study uses the original 50-excerpt panel')
    jobs = [(args.model.resolve(), args.manifest.resolve().parent, entries[i]) for i in indices]
    if args.retime:
        result = json.loads(args.output.read_text())
        if (result['model_sha256'] != MODEL_SHA256 or result['output_stride_samples'] != STRIDE
                or result['extra_future_samples_after_tile_end'] != list(HORIZONS)
                or [r['id'] for r in result['tracks']] != [entry['id'] for _, _, entry in jobs]):
            parser.error('--retime requires an existing matching music-panel report')
        if 'single_process_compute' in result:
            result.setdefault('initial_single_process_compute', result['single_process_compute'])
        result['retimed_after_panel'] = True
        add_timing(result, jobs[0], args.output)
        return
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        tracks = []
        for index, track in zip(indices, pool.map(score_entry, jobs)):
            track['index'] = index
            modes = track['results']
            for mode in map(str, HORIZONS):
                score = modes[mode]['accompaniment_sdr_db']
                for base in ('forward', '0'):
                    control_score = modes[base]['accompaniment_sdr_db']
                    modes[mode][f'accompaniment_sdr_db_vs_{base}'] = score - control_score
            tracks.append(track)
            print(f'{len(tracks)}/{len(jobs)} {track["id"]}', flush=True)
    parallel_seconds = perf_counter() - started

    result = {
        'sample_rate': RATE, 'model_hop_samples': HOP, 'output_stride_samples': STRIDE,
        'raised_cosine_overlap_samples': OVERLAP, 'tile_samples': TILE,
        'fixed_reverse_window_samples': TILE + max(HORIZONS),
        'extra_future_samples_after_tile_end': list(HORIZONS),
        'required_input_from_stride_start_ms': [(TILE + h) * 1000 / RATE for h in HORIZONS],
        'stride_period_ms': STRIDE * 1000 / RATE, 'reverse_weight': 0.5, 'removal_strength': 1.0,
        'model_sha256': MODEL_SHA256, 'onnxruntime': ort.__version__, 'provider': 'CPUExecutionProvider',
        'workers': args.jobs, 'intra_threads_per_worker': 1, 'parallel_run_seconds': parallel_seconds,
        'selection': 'Indices 2,7,...,47 from the prepared test manifest. These ten were excluded from '
                     'the initial ten used to decide on the wider stride. Exploratory analysis. No fitting.',
        'protocol': 'Fixed-size reverse windows, zeros replacing unavailable context, overlap-crossfaded '
                    'outputs and continuous forward pass. Full removal. Required input delay is the time '
                    'from each stride start until the last required future sample arrives. Serial reverse '
                    'inference, capture/playback scheduling and device buffer add time. Offline RTF per '
                    'track is forward plus reverse compute / clip duration, measured under concurrent load.',
        'summary': summarize(tracks, horizons=HORIZONS),
        'tracks': tracks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print('Panel saved. Benchmarking the first panel excerpt in one process.', flush=True)
    add_timing(result, jobs[0], args.output)


if __name__ == '__main__':
    main()
