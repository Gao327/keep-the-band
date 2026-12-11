"""Render a track or route a live stereo stream through StemgenRT vocals."""
import argparse
import json
from pathlib import Path

import numpy as np

from pipeline import HOP, RATE, Separator, render_array


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("devices", help="list local audio endpoints")
    render = actions.add_parser("render", help="replay a WAV through the streaming engine")
    render.add_argument("source", type=Path)
    render.add_argument("destination", type=Path)
    render.add_argument("--vocals-out", type=Path, help="also write aligned voice for head training")
    live = actions.add_parser("live", help="run the local filter until Ctrl-C")
    live.add_argument("--input", type=int, required=True, help="virtual input device number")
    live.add_argument("--output", type=int, required=True, help="physical output device number")
    live.add_argument("--blocksize", type=int, default=512)
    live.add_argument("--queue-blocks", type=int, default=4)
    for cmd in (render, live):
        cmd.add_argument("--model", type=Path, required=True)
        cmd.add_argument("--swap", action="store_true", help="average independent L/R and R/L estimates")
        cmd.add_argument("--head", help="identity or path to a fitted .npz")
        cmd.add_argument("--keep-voice", type=float, default=0.0, help="voice retained, 0 through 1")
    args = parser.parse_args()
    if args.action == "devices":
        from live import list_devices
        print(list_devices())
        return
    if not 0 <= args.keep_voice <= 1:
        parser.error("--keep-voice must be between 0 and 1")
    if args.action == "render":
        paths = [args.source, args.destination, args.model]
        if args.head and args.head != "identity":
            paths.append(Path(args.head))
        if args.vocals_out is not None:
            paths.append(args.vocals_out)
        if len({p.resolve() for p in paths}) != len(paths):
            parser.error("use separate paths for the audio, weights and outputs")
    sep = Separator(args.model, args.swap, args.head)
    if args.action == "render":
        from audiofile import read_stereo, write_stereo
        mix = read_stereo(args.source)
        voice, times = render_array(sep, mix)
        write_stereo(args.destination, mix - (1.0 - args.keep_voice) * voice)
        if args.vocals_out is not None:
            write_stereo(args.vocals_out, voice)
        print(json.dumps({"samples": len(mix), "graph_delay_samples": sep.delay_samples,
                          "hop_budget_ms": 1000 * HOP / RATE, "p99_inference_ms": float(np.percentile(times, 99))}))
    else:
        from live import stream_live

        def factory():
            sep.reset()
            return lambda block: sep.playback(block, args.keep_voice)

        stats = stream_live(factory, args.input, args.output, blocksize=args.blocksize, queue_blocks=args.queue_blocks)
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
