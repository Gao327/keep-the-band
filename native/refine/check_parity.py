"""Compare bounded native streaming against full-clip Python reference and probe files."""
import argparse
import ctypes as c
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from flow_postfilter import load_model, render_modes
from audiofile import read_stereo
from pipeline import Separator, render_array
import identity_guard

ARRAY = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')


def native_lib(lib):
    dll = c.CDLL(str(lib))
    dll.refine_create.argtypes = [c.c_int]
    dll.refine_create.restype = c.c_void_p
    dll.refine_process_512.argtypes = [c.c_void_p, ARRAY, ARRAY, ARRAY, ARRAY]
    dll.refine_finish_512.argtypes = [c.c_void_p, ARRAY, ARRAY]
    dll.refine_reset.argtypes = [c.c_void_p]
    dll.refine_destroy.argtypes = [c.c_void_p]
    assert dll.refine_delay_frames() == 12800
    return dll


def native_render(dll, state, mix, voc):
    dll.refine_reset(state)
    n = len(mix)
    aligned_dry, restored_voice = [], []
    out = np.zeros((512,2),np.float32)
    delayed = np.zeros_like(out)
    for i in range(0,n,512):
        dry = np.zeros_like(out)
        wet = np.zeros_like(out)
        count = min(n-i,512)
        dry[:count] = mix[i:i+count]
        wet[:count] = voc[i:i+count]
        status = dll.refine_process_512(state, dry, wet, out, delayed)
        assert status == int(i >= 12800)
        if status:
            aligned_dry.append(delayed.copy())
            restored_voice.append(out.copy())
        else:
            assert not np.any(out) and not np.any(delayed)
    while True:
        status = dll.refine_finish_512(state, out, delayed)
        if not status:
            break
        assert status == 1
        aligned_dry.append(delayed.copy())
        restored_voice.append(out.copy())
    assert len(aligned_dry) == (n+511)//512
    assert dll.refine_process_512(state, dry, wet, out, delayed) == -1
    return np.concatenate(aligned_dry)[:n], np.concatenate(restored_voice)[:n]


def switched_vocal_fixture(mix, isolated_voice):
    """Play actual backing continuously, with a fade in/out of the isolated singer."""
    n = len(mix)
    if n < 3 * 44100 or mix.shape != isolated_voice.shape:
        raise ValueError("The transition test needs at least three seconds of aligned stereo stems")
    start, stop, fade = n // 3, (2 * n) // 3, 441
    envelope = np.zeros(n, np.float32)
    envelope[start:stop] = 1
    envelope[start:start + fade] = np.linspace(0, 1, fade, dtype=np.float32)
    envelope[stop:stop + fade] = np.linspace(1, 0, fade, dtype=np.float32)
    switched = mix - isolated_voice + envelope[:, None] * isolated_voice
    estimate = render_array(Separator(ROOT / 'models/vocals.onnx'), switched)[0]
    # The GUI passes 128 samples of separator priming to the postprocessor.
    prefix = ((128, 0), (0, 0))
    return np.pad(switched, prefix), np.pad(estimate, prefix), (start+128, stop+128)


def rms(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x)))


def transition_metrics(dry, wet, ys, gate, changes_at, error):
    transition = {}
    native = dry - wet
    start, stop = changes_at
    margin = 13312
    for label, begin, end in [('backing_before', 128, start - margin),
                              ('singing', start + margin, stop - margin),
                              ('backing_after', stop + margin, len(dry))]:
        region = slice(begin, end)
        changes = native[region] - ys['fixed'][region]
        transition[label] = {
            'frames': end - begin,
            'fraction_native_exact_stereo_dry': float(np.mean(np.all(native[region] == dry[region], axis=1))),
            'mean_guard': float(np.mean(gate[region])),
            'protected_minus_dry_rms': rms(native[region] - dry[region]),
            'unguarded_minus_dry_rms': rms(ys['flow-zero'][region] - dry[region]),
            'protected_minus_fixed_rms': rms(changes),
            'unguarded_minus_fixed_rms': rms(ys['flow-zero'][region] - ys['fixed'][region]),
        }
    transition['reference_peak_error'] = error
    transition['max_gate_change_per_sample'] = float(np.max(np.abs(np.diff(gate))))
    for label, sample, rising in [('onset', start, True), ('offset', stop, False)]:
        # Use the closest 50% threshold crossing within 500 ms
        # in either direction, retaining any anticipation.
        lo, hi = max(1, sample - 22050), min(len(gate), sample + 22051)
        before, after = gate[lo-1:hi-1] >= 0.5, gate[lo:hi] >= 0.5
        crossed = (~before & after) if rising else (before & ~after)
        offsets = np.flatnonzero(crossed) + lo - sample
        key = f'{label}_nearest_half_gate_crossing_ms'
        transition[key] = float(offsets[np.argmin(np.abs(offsets))] / 44.1) if offsets.size else None
    transition['reference_strength_peak_error'] = {}
    for percent in (50, 75, 100):
        gain = np.float32(percent / 100)
        expected = dry - gain * (dry - ys['protected'])
        rendered = dry - gain * wet
        err = float(np.max(np.abs(rendered - expected)))
        assert err < 2e-5, ('transition', percent, err)
        transition['reference_strength_peak_error'][str(percent)] = err
    return transition


def verify(dll,mix,voice,pairs,isolated_voice=None):
    model = load_model()
    guard = identity_guard.load_model()
    spans = (1, 53, 511, 512, 513, 12667, 12800, 12801, 26601, len(mix))
    cases = [(mix[:n],voice[:n]) for n in spans if n<=len(mix)]
    impulses = np.zeros((14593,2),np.float32)
    impulses[[0,511,512,11028,12800,-1]] = [[.67,-.1],[-.33,.8],[.56,.33],[.9,.1],[.11,-.31],[.23,.47]]
    cases.extend([(impulses, impulses*.15), (impulses*0, impulses*0), (mix[:111],voice[:111])])
    # Pure instrumental with an exactly-zero estimated vocal is a strong
    # identity invariant, even when the frozen repair model proposes changes.
    exact_clean = mix[:min(len(mix), 32769)]
    cases.append((exact_clean, np.zeros_like(exact_clean)))
    switched = None
    if isolated_voice is not None:
        switched = switched_vocal_fixture(mix, isolated_voice)
        cases.append(switched[:2])
    modes = ('fixed','regression','flow','flow-zero','protected')
    peaks = dict.fromkeys(modes,0.)
    states = [dll.refine_create(mode) for mode in range(len(modes))]
    assert all(states)
    transition = {}
    try:
        for x,v in cases:
            ys = render_modes(x,v,model)
            ys['fixed'] = x-v
            ys['protected'], gate = identity_guard.render(x, v, model, guard, return_gate=True)
            for mode,state in zip(modes,states):
                dry,wet = native_render(dll,state,x,v)
                assert np.array_equal(dry,x), 'Misaligned dry mix'
                error = float(np.max(np.abs((dry-wet)-ys[mode])))
                assert error < 2e-5, (mode,len(x),error)
                peaks[mode] = max(peaks[mode],error)
                if mode == 'protected' and x is exact_clean:
                    assert not np.any(wet) and np.array_equal(dry - wet, x)
                if mode == 'protected' and np.any(gate == 0):
                    # Both channels must be bit-identical to the original
                    # input throughout stable fully closed gate intervals.
                    quiet = gate == 0
                    if len(quiet) > 2:
                        interior = quiet[1:-1] & quiet[:-2] & quiet[2:]
                        assert not np.any(wet[1:-1][interior]), 'Closed gate leaked removed samples'
                if switched is not None and x is switched[0] and mode == 'protected':
                    transition = transition_metrics(dry, wet, ys, gate, switched[2], error)
        full_reference = render_modes(mix,voice,model)
        full_reference['fixed'] = mix-voice
        full_reference['protected'] = identity_guard.render(mix, voice, model, guard)
        end_to_end={}
        for name,level,wav in pairs:
            output = read_stereo(Path(wav)); fraction=float(level)/100
            y = mix - np.float32(fraction) * (mix-full_reference[name])
            assert output.shape==mix.shape
            err = float(np.max(np.abs(y-output)))
            assert err < 2e-4, (name,err)
            end_to_end[f'{name}_{level}'] = err
    finally:
        for state in states: dll.refine_destroy(state)
    return {'cases':len(cases),'frames':len(mix),'exact_clean_identity_frames':len(exact_clean),
            'peak_abs_stream_vs_python':peaks,
            'peak_abs_full_cli_vs_python':end_to_end, 'live_phase_continuous_transition':transition}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help='Input stereo 44.1 kHz PCM file')
    parser.add_argument('--voice',type=Path,help='Optional .npy frozen aligned vocal for the identical recording')
    parser.add_argument('--isolated-vocals',type=Path,help='Aligned clean vocal WAV for the continuous instrumental/vocal transition fixture')
    parser.add_argument('--probe',type=Path,help='Standalone RefineProbe executable, checked at 50, 75 and 100 percent removal')
    parser.add_argument('--out',type=Path,help='Save the numerical parity report as JSON')
    parser.add_argument('--compare',nargs=3,action='append',metavar=('MODE','PERCENT','WAV'),default=[])
    args=parser.parse_args()
    mix=read_stereo(args.source)
    isolated=read_stereo(args.isolated_vocals) if args.isolated_vocals else None
    voice=np.load(args.voice, allow_pickle=False) if args.voice else render_array(Separator(ROOT/'models/vocals.onnx'),mix)[0]
    assert voice.shape==mix.shape
    with tempfile.TemporaryDirectory() as temp:
        lib=Path(temp)/'post.dylib'
        subprocess.run(['xcrun','clang++','-O2','-std=c++17','-target','arm64-apple-macosx14.2',
                        '-framework','Accelerate','-dynamiclib',str(HERE/'RefineDSP.cpp'),'-o',str(lib)],check=True)
        if args.probe:
            for percent in ('50', '75', '100'):
                wav = Path(temp)/f'protected-{percent}.wav'
                subprocess.run([args.probe, '--render', 'protected', percent, args.source, wav],
                               check=True, stdout=subprocess.DEVNULL)
                args.compare.append(('protected', percent, wav))
        report = verify(native_lib(lib),mix,voice,args.compare,isolated)
    output = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if args.out:
        args.out.write_text(output, encoding='utf-8')
    print(output, end='')
