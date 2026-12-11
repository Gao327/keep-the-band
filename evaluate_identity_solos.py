"""Probe seven centered, vocal-free instrument phrases from the local macOS DLS bank."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

from evaluate_identity import fractions, restore, snr
from pipeline import RATE, Separator, render_array

BANK = Path('/System/Library/Components/CoreAudio.component/Contents/Resources/gs_instruments.dls')
PROGRAMS = {0: 'piano', 24: 'nylon_guitar', 40: 'violin', 56: 'trumpet',
            65: 'alto_sax', 73: 'flute', 81: 'saw_lead'}
NOTES = (60, 64, 67, 65, 69, 67, 62, 60)


def chunks(data):
    offset = 0
    while offset + 8 <= len(data):
        name, size = struct.unpack_from('<4sI', data, offset)
        payload = data[offset + 8:offset + 8 + size]
        if len(payload) != size:
            raise ValueError('Truncated DLS chunk')
        if name in (b'RIFF', b'LIST'):
            yield payload[:4], payload[4:]
        else:
            yield name, payload
        offset += 8 + size + (size % 2)


def region_for(instrument, note, velocity):
    for _, raw in chunks(instrument[b'lrgn']):
        region = dict(chunks(raw))
        low, high, soft, loud = struct.unpack_from('<4H', region[b'rgnh'])
        if low <= note <= high and soft <= velocity <= loud:
            return region
    raise ValueError(f'No DLS region for MIDI note {note}, velocity {velocity}')


def note_sound(wave, sample_info, note, velocity):
    tag, channels, rate, _, _, bits = struct.unpack_from('<HHIIHH', wave[b'fmt '])
    if (tag, channels, bits) != (1, 1, 8):
        raise ValueError('Expected the macOS bank mono 8-bit PCM encoding')
    pcm = (np.frombuffer(wave[b'data'], dtype=np.uint8).astype(np.float64) - 128) / 128
    header, root, cents, _, _, loops = struct.unpack_from('<IHhiII', sample_info)
    n = 26400
    position = np.arange(n) * (rate / RATE) * 2**((note - root - cents/100) / 12)
    indexes = position.astype(int)
    after = indexes + 1
    if loops:
        _, kind, start, length = struct.unpack_from('<IIII', sample_info, header)
        if kind != 0 or not (0 < length <= len(pcm) - start):
            raise ValueError('Unsupported DLS sample loop')
        for i in (indexes, after):
            past = i >= start + length
            i[past] = start + (i[past] - start) % length
    fraction = position % 1
    padded = np.append(pcm, 0)
    samples = padded[np.minimum(indexes, len(pcm))] * (1 - fraction)
    samples += padded[np.minimum(after, len(pcm))] * fraction
    samples[:120] *= np.linspace(0, 1, 120)
    samples[-2400:] *= np.linspace(1, 0, 2400)
    return samples * (velocity / 92)


def phrases(bank):
    root = dict(chunks(dict(chunks(bank))[b'DLS ']))
    waves = [dict(chunks(w)) for key, w in chunks(root[b'wvpl']) if key == b'wave']
    for key, raw in chunks(root[b'lins']):
        inst = dict(chunks(raw))
        _, bank_id, program = struct.unpack('<III', inst[b'insh'])
        if key != b'ins ' or bank_id != 0 or program not in PROGRAMS:
            continue
        notes = []
        for j, note in enumerate(NOTES):
            velocity = 92 if j % 3 == 0 else 76
            region = region_for(inst, note, velocity)
            index = struct.unpack_from('<HHII', region[b'wlnk'])[-1]
            wave = waves[index]
            notes.append(note_sound(wave, region.get(b'wsmp', wave[b'wsmp']), note, velocity))
        x = np.concatenate(notes)
        x *= 0.10 / np.sqrt(np.mean(x*x))
        yield PROGRAMS[program], np.repeat(x.astype(np.float32)[:, None], 2, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', type=Path, default=BANK)
    parser.add_argument('--out', type=Path, default=Path('results/identity_solos.json'))
    args = parser.parse_args()
    bank = args.bank.read_bytes()
    weights = Path('models')
    separator = Separator(weights/'vocals.onnx')
    report = {'bank_sha256': sha256(bank).hexdigest(), 'midi_notes': NOTES, 'rate': RATE,
              'protocol': 'Seven dry centered monophonic phrases, 8 notes each, 100% removal. '
                          'Same RMS per phrase. Program, notes and level fixed before gate results. '
                          'DLS samples looped with a short release; controlled stress test, not a song dataset.',
              'instruments': {}}
    for name, x in phrases(bank):
        vocal, _ = render_array(separator, x)
        removed, gate = restore(x, vocal, weights/'flow-postfilter-pilot.npz', weights/'identity-guard.npz')
        scores = {k: {'sdr_db_capped_120': snr(x, d), **fractions(x-d, x)}
                  for k, d in removed.items()}
        scores['closed_sample_fraction'] = float(np.mean(gate == 0))
        report['instruments'][name] = scores
    if set(report['instruments']) != set(PROGRAMS.values()):
        raise ValueError('DLS bank is missing requested instruments')
    args.out.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
