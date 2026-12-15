"""Cible du réseau : ta voix propre passée seule dans l'AEC3 (enceintes muettes), pour qu'elle subisse
exactement les mêmes déphasages que la sortie réelle (bancs de filtres de l'AEC3).

    python tools/train_res/backfill.py [--parts 4 --part k]
Écrit clean_aec.flac dans chaque session qui n'en a pas.
"""
import argparse, glob, os, subprocess, tempfile

import numpy as np
import soundfile as sf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
AEC = os.path.join(ROOT, 'app', 'target', 'release', 'nc-aec.exe')


def run_aec(x, ref, preset):
    with tempfile.TemporaryDirectory() as t:
        p = [os.path.join(t, f) for f in ('c.wav', 'z.wav', 'o.wav')]
        sf.write(p[0], x, 48000, subtype='FLOAT')
        sf.write(p[1], ref, 48000, subtype='FLOAT')
        env = dict(os.environ, NC_AEC=preset, NC_AIGUS='0')
        r = subprocess.run([AEC, *p], env=env, capture_output=True, check=True, text=True, encoding='utf-8', errors='replace')
        o, _ = sf.read(p[2], dtype='float32')
    delays = [int(l.split('délai Some(')[1].split(')')[0]) for l in r.stderr.splitlines() if 'délai Some(' in l]
    return o, (delays[-1] if delays else None)


def clean_aec(d, preset='tres-doux', suffix='aec'):
    c, sr = sf.read(os.path.join(d, 'clean.flac'), dtype='float32')
    o, _ = run_aec(c, np.zeros_like(c), preset)
    sf.write(os.path.join(d, f'clean_{suffix}.flac'), o, sr, subtype='PCM_24')


def linear(d):
    """Mode « soustraction seule » (étage de suppression coupé) : aec_lin.flac et clean_lin.flac."""
    import json
    m, sr = sf.read(os.path.join(d, 'mic.flac'), dtype='float32')
    r, _ = sf.read(os.path.join(d, 'ref.flac'), dtype='float32')
    o, delay = run_aec(m, r, 'lineaire')
    sf.write(os.path.join(d, 'aec_lin.flac'), o, sr, subtype='PCM_24')
    meta = json.load(open(os.path.join(d, 'meta.json')))
    meta['aec_lin_delay_ms'] = delay
    json.dump(meta, open(os.path.join(d, 'meta.json'), 'w'))
    clean_aec(d, 'lineaire', 'lin')


def echo_lin(d):
    """Écho seul (micro - voix) passé dans la soustraction : l'entrée du réseau sera clean_lin + echo_lin,
    parfaitement cohérente avec la cible clean_lin."""
    import json
    m, sr = sf.read(os.path.join(d, 'mic.flac'), dtype='float32')
    c, _ = sf.read(os.path.join(d, 'clean.flac'), dtype='float32')
    r, _ = sf.read(os.path.join(d, 'ref.flac'), dtype='float32')
    o, delay = run_aec(m - c, r, 'lineaire')
    sf.write(os.path.join(d, 'echo_lin.flac'), o, sr, subtype='PCM_24')
    meta = json.load(open(os.path.join(d, 'meta.json')))
    meta['echo_lin_delay_ms'] = delay
    json.dump(meta, open(os.path.join(d, 'meta.json'), 'w'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=1)
    a = ap.parse_args()
    ds = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(ROOT, '.research', 'res', '*', '*', 'aec.flac')))
    for d in ds[a.part::a.parts]:
        if not os.path.exists(os.path.join(d, 'clean_lin.flac')):
            linear(d)
        if not os.path.exists(os.path.join(d, 'echo_lin.flac')):
            echo_lin(d)
        print(d, flush=True)


if __name__ == '__main__':
    main()
