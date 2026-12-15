"""Banc d'essai : bruit seul / voix + bruit / bruit seul, pour chaque catégorie de bruit.

Mesure pour chaque mode (raw, dfn, full) :
  - fuite (dB) : niveau de sortie pendant les passages SANS voix (plus c'est bas, mieux c'est) ;
  - SI-SDR (dB) sur le passage avec voix (qualité de la voix gardée) ;
  - vad : probabilité de voix médiane / max (sortie de Silero) pendant le bruit seul.

usage : python tools/scenario.py <voix.wav> <dossier_de_bruits> [--snr 5] [--cli chemin/nc-cli.exe]
"""
import argparse, glob, os, subprocess, tempfile
import numpy as np
import soundfile as sf

SR = 48000


def load(path):
    d, sr = sf.read(path, dtype='float32', always_2d=True)
    d = d.mean(axis=1)
    if sr != SR:
        t = np.arange(int(len(d) * SR / sr)) * sr / SR
        d = np.interp(t, np.arange(len(d)), d).astype(np.float32)
    return d


def si_sdr(est, ref):
    a = np.dot(est, ref) / max(np.dot(ref, ref), 1e-12)
    t = a * ref
    return 10 * np.log10(max(np.dot(t, t), 1e-12) / max(np.dot(est - t, est - t), 1e-12))


def db(x):
    return 10 * np.log10(max(np.mean(x.astype(np.float64) ** 2), 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('speech')
    ap.add_argument('noises')
    ap.add_argument('--snr', type=float, default=5)
    ap.add_argument('--cli', default=os.path.join(os.path.dirname(__file__), '..', 'core', 'target', 'release', 'nc-cli.exe'))
    ap.add_argument('--lookahead', default='3')
    ap.add_argument('--atten', help='limite d\'atténuation de DFN (dB)')
    ap.add_argument('--keep', help='dossier où garder les wav')
    a = ap.parse_args()

    speech = load(a.speech)
    pad = 4 * SR
    clean = np.concatenate([np.zeros(pad, np.float32), speech, np.zeros(pad, np.float32)])
    noise_only = np.r_[0:pad, pad + len(speech):len(clean)]
    sp = slice(pad, pad + len(speech))

    print(f"{'bruit':<17}{'fuite raw':>10}{'dfn':>8}{'full':>8}   {'SI-SDR raw':>10}{'dfn':>7}{'full':>7}   vad(bruit) méd/max")
    tmp = a.keep or tempfile.mkdtemp()
    os.makedirs(tmp, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(a.noises, '*.wav'))):
        name = os.path.splitext(os.path.basename(f))[0]
        n = load(f)
        n = np.tile(n, int(np.ceil(len(clean) / len(n))))[:len(clean)]
        k = np.sqrt(np.mean(speech ** 2) / max(np.mean(n[sp] ** 2), 1e-12) / 10 ** (a.snr / 10))
        mix = clean + k * n
        peak = np.abs(mix).max()
        if peak > 0.95:
            mix *= 0.95 / peak
            ref = clean * 0.95 / peak
        else:
            ref = clean
        src = os.path.join(tmp, f'{name}_mix.wav')
        sf.write(src, mix, SR, subtype='FLOAT')
        leak, sdr, vad = [], [], ''
        for mode in ['raw', 'dfn', 'full']:
            out = os.path.join(tmp, f'{name}_{mode}.wav')
            csv = os.path.join(tmp, f'{name}_{mode}.csv')
            subprocess.run([a.cli, 'process', src, out, '--mode', mode, '--lookahead', a.lookahead, '--csv', csv] + (['--atten', a.atten] if a.atten else []), check=True, capture_output=True)
            y = load(out)
            leak.append(db(y[noise_only]))
            sdr.append(si_sdr(y[sp], ref[sp]))
            if mode == 'full':
                st = np.genfromtxt(csv, delimiter=',', names=True)
                fr = np.r_[0:pad // 480, (pad + len(speech)) // 480: len(clean) // 480]
                v = st['vad'][fr]
                vad = f'{np.median(v):.2f}/{v.max():.2f}  ouvert {100 * st["open"][fr].mean():.0f}%'
        print(f'{name:<17}{leak[0]:>10.1f}{leak[1]:>8.1f}{leak[2]:>8.1f}   {sdr[0]:>10.2f}{sdr[1]:>7.2f}{sdr[2]:>7.2f}   {vad}')


if __name__ == '__main__':
    main()
