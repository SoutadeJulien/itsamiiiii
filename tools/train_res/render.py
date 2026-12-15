"""Applique le réseau anti-écho à un vrai enregistrement (micro.wav + enceintes.wav).

    python tools/train_res/render.py <dossier> [--ckpt .research/res_model/best.pt] [--out 4-reseau-anti-echo.wav]

Chaîne : AEC3 (soustraction seule, sans reprise des aigus) -> réseau -> aigus > 10 kHz repris du micro.
"""
import argparse, os, subprocess, sys, tempfile

import numpy as np
import soundfile as sf
import torch
from scipy.signal import firwin, lfilter

sys.path.insert(0, os.path.dirname(__file__))
import train as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('--ckpt', default=os.path.join(T.ROOT, '.research', 'res_model', 'best.pt'))
    ap.add_argument('--out', default='4-reseau-anti-echo.wav')
    ap.add_argument('--smooth', type=int, default=0, help='lissage des gains en fréquence (cases de 50 Hz, 0 = aucun)')
    ap.add_argument('--release', type=float, default=0.0, help='lissage temporel des gains (0..1)')
    ap.add_argument('--strength', type=float, default=1.0, help='exposant appliqué aux gains (<1 : plus doux)')
    a = ap.parse_args()
    mic, _ = sf.read(os.path.join(a.dir, 'micro.wav'), dtype='float32')
    ref, _ = sf.read(os.path.join(a.dir, 'enceintes.wav'), dtype='float32')
    with tempfile.TemporaryDirectory() as t:
        o = os.path.join(t, 'aec.wav')
        env = dict(os.environ, NC_AEC='lineaire', NC_AIGUS='0')
        r = subprocess.run([os.path.join(T.ROOT, 'app', 'target', 'release', 'nc-aec.exe'), os.path.join(a.dir, 'micro.wav'),
                            os.path.join(a.dir, 'enceintes.wav'), o], env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
        aec, _ = sf.read(o, dtype='float32')
    delays = [int(l.split('délai Some(')[1].split(')')[0]) for l in r.stderr.splitlines() if 'délai Some(' in l]
    D = int(delays[-1] * T.SR / 1000) + T.AEC_LAT
    print('retard estimé par l\'AEC3 :', delays[-1], 'ms')
    refa = np.concatenate([np.zeros(D, np.float32), ref])[:len(aec)]
    refa = np.pad(refa, (0, len(aec) - len(refa)))
    fe = T.Frontend()
    model = T.RES()
    model.load_state_dict(torch.load(a.ckpt, map_location='cpu'))
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(np.stack([aec, refa])).unsqueeze(0)
        E, X = fe.stft(x[:, 0]), fe.stft(x[:, 1])
        g, _, _ = model(fe.feats(E, X))
        g = g ** a.strength
        G = fe.gains_to_bins(g)
        if a.smooth:
            k = torch.ones(1, 1, 2 * a.smooth + 1) / (2 * a.smooth + 1)
            b, t, f = G.shape
            G = torch.nn.functional.conv1d(torch.nn.functional.pad(G.reshape(-1, 1, f), (a.smooth, a.smooth), mode='replicate'), k).reshape(b, t, f)
        if a.release:
            for i in range(1, G.shape[1]):
                G[:, i] = a.release * G[:, i - 1] + (1 - a.release) * G[:, i]
        np.save(os.path.join(a.dir, a.out + '.gains.npy'), G[0].numpy())
        y = fe.istft(E * G)[0].numpy()
    y = np.pad(y, (0, max(0, len(aec) - len(y))))[:len(aec)]
    # aigus > 10 kHz repris du micro (filtres complémentaires à phase linéaire)
    h = firwin(255, 10000, fs=T.SR)
    micd = np.concatenate([np.zeros(T.AEC_LAT, np.float32), mic])[:len(y)]
    out = lfilter(h, 1, y) + np.concatenate([np.zeros(127), micd])[:len(y)] - lfilter(h, 1, micd)
    p = os.path.join(a.dir, a.out)
    sf.write(p, out.astype(np.float32), T.SR, subtype='FLOAT')
    print('écrit', p, '| gain moyen du réseau', float(g.mean()))


if __name__ == '__main__':
    main()
