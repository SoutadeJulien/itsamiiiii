"""Données pour le détecteur « toi / pas toi » sur de courts extraits (0,2-0,5 s).

Sources (16 kHz mono) :
  toi       : .research/voixpro/wav16 (voix off studio, 2 h) + essais au micro de bureau (runs/)
  pas toi   : LibriSpeech test-clean (anglais, 40 voix) + FLEURS français (test)
Tenu à part pour l'évaluation (jamais vu à l'entraînement) :
  toi       : essais 183908, 135523, 183847 (ceux de la conversation de test)
  pas toi   : Mini LibriSpeech dev-clean-2 (26 voix) + FLEURS français (dev)

Mises en situation simulées (chaque extrait, au hasard) : gain, égalisation de micro, réverbération de pièce,
bruit (fond de pièce, ESC-50, bruit coloré) ; pour les autres voix, en plus, passage « par des enceintes ».
"""
import csv, glob, os, random

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, fftconvolve, resample_poly

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
R = os.path.join(ROOT, '.research')
SR = 16000
HOLDOUT_RUNS = ('20261211-183908-full', '20261211-135523-full', '20261211-183847-full')


def load16(p):
    x, sr = sf.read(p, dtype='float32', always_2d=True)
    x = x.mean(1)
    if sr != SR:
        from math import gcd
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def voiced_regions(x, thr_db=-35.0, min_len=0.3):
    """Régions de voix par énergie (10 ms), relative au maximum du fichier (enregistrements propres)."""
    e = 10 * np.log10(np.convolve(x ** 2, np.ones(160) / 160, 'valid')[::160] + 1e-12)
    act = e > e.max() + thr_db
    # bouche les trous < 150 ms
    regs, s, gap = [], None, 0
    for i, a in enumerate(act):
        if a:
            if s is None:
                s = i
            gap = 0
        elif s is not None:
            gap += 1
            if gap > 15:
                if (i - gap - s) * 0.01 >= min_len:
                    regs.append((s * 160, (i - gap) * 160))
                s, gap = None, 0
    if s is not None and (len(act) - s) * 0.01 >= min_len:
        regs.append((s * 160, len(act) * 160))
    return regs


def run_regions(run):
    """Régions de voix d'un essai micro, d'après la détection de voix enregistrée (timeline.csv)."""
    r = list(csv.DictReader(open(os.path.join(ROOT, 'runs', run, 'timeline.csv'))))
    t = np.array([float(a['t']) for a in r])
    v = np.array([float(a['vad']) for a in r]) > 0.5
    regs, s = [], None
    for i in range(len(v)):
        if v[i] and s is None:
            s = i
        if (not v[i]) and s is not None and not v[i:i + 20].any():
            if t[i] - t[s] >= 0.3:
                regs.append((int(max(0, t[s]) * SR), int(t[i] * SR)))
            s = None
    return regs


class Source:
    """Un fichier et ses régions de voix."""

    def __init__(self, path, regions=None, run=None):
        self.path, self._x, self.run = path, None, run
        self.regions = regions

    @property
    def x(self):
        if self._x is None:
            self._x = load16(self.path)
            if self.regions is None:
                self.regions = voiced_regions(self._x)
        return self._x


def sources(split):
    """(toi, pas_toi) : listes de Source pour 'train' ou 'test'."""
    me, other = [], []
    runs = sorted(os.path.basename(d.rstrip('/\\')) for d in glob.glob(os.path.join(ROOT, 'runs', '*/')))
    for run in runs:
        if (run in HOLDOUT_RUNS) == (split == 'test'):
            me.append(Source(os.path.join(ROOT, 'runs', run, 'raw.wav'), run_regions(run), run))
    if split == 'train' and os.environ.get('NC_ME_FILES'):
        # essai « nouvel utilisateur » : seulement ces enregistrements de ta voix
        me = [Source(p) for p in os.environ['NC_ME_FILES'].split(';')]
    elif split == 'train':
        me += [Source(p) for p in sorted(glob.glob(os.path.join(R, 'voixpro', 'wav16', '*.wav')))]
    if split == 'train':
        other += [Source(p) for p in sorted(glob.glob(os.path.join(R, 'libri_test', 'LibriSpeech', 'test-clean', '*', '*', '*.flac')))]
        other += [Source(p) for p in sorted(glob.glob(os.path.join(R, 'fleurs', 'data', 'fr_fr', 'audio', 'test', '*.wav')))]
    else:
        other += [Source(p) for p in sorted(glob.glob(os.path.join(R, 'minilibri', 'LibriSpeech', 'dev-clean-2', '*', '*', '*.flac')))]
        other += [Source(p) for p in sorted(glob.glob(os.path.join(R, 'fleurs', 'data', 'fr_fr', 'audio', 'dev', '*.wav')))]
    return me, other


# ------------------------------------------------------------------ mises en situation
def _noises():
    out = []
    for p in sorted(glob.glob(os.path.join(R, 'esc50', '*.wav'))):
        out.append(load16(p))
    for run in ('20261211-183908-full', '20261211-113019-full'):
        x = load16(os.path.join(ROOT, 'runs', run, 'raw.wav'))
        out.append(x[: int(0.3 * SR)])  # fond de pièce avant de parler
    return out


NOISES = None


def rir(rt60):
    n = int(SR * min(1.0, rt60 * 1.2))
    t = np.arange(n) / SR
    h = np.random.randn(n) * np.exp(-6.9 * t / rt60)
    h[:int(0.002 * SR)] *= 0.2
    h[0] = 1.0
    return (h / np.sqrt(np.sum(h ** 2))).astype(np.float32)


def eq(x):
    """Égalisation de micro au hasard : coupe-bas, coupe-haut, pente."""
    lo = random.uniform(50, 300)
    hi = random.uniform(3500, 7900)
    sos = np.vstack([butter(2, lo, 'hp', fs=SR, output='sos'), butter(2, hi, 'lp', fs=SR, output='sos')])
    return sosfilt(sos, x).astype(np.float32)


def augment(x, loudspeaker=False):
    global NOISES
    if NOISES is None:
        NOISES = _noises()
    y = x.copy()
    if loudspeaker:  # voix sortie d'enceintes / télé
        sos = np.vstack([butter(2, random.uniform(120, 300), 'hp', fs=SR, output='sos'),
                         butter(2, random.uniform(5000, 7500), 'lp', fs=SR, output='sos')])
        y = sosfilt(sos, y).astype(np.float32)
    if random.random() < 0.6:
        y = eq(y)
    if random.random() < (0.8 if loudspeaker else 0.4):
        h = rir(random.uniform(0.15, 0.7))
        y = fftconvolve(y, h)[: len(y)].astype(np.float32)
    rms = np.sqrt(np.mean(y ** 2)) + 1e-9
    if random.random() < 0.6:
        n = random.choice(NOISES)
        if random.random() < 0.3:
            n = np.cumsum(np.random.randn(len(y))).astype(np.float32)  # bruit grave (brun)
            n -= np.convolve(n, np.ones(400) / 400, 'same')
        start = random.randint(0, max(0, len(n) - len(y)))
        n = np.resize(n[start:start + len(y)], len(y))
        snr = random.uniform(5, 30)
        y = y + n * (rms / (np.sqrt(np.mean(n ** 2)) + 1e-9)) * 10 ** (-snr / 20)
    y *= 10 ** (random.uniform(-25, 0) / 20) / (np.abs(y).max() + 1e-9)
    return y.astype(np.float32)


def crop(src, length, onset_prob=0.5):
    """Extrait de `length` s dans une région de voix ; la moitié du temps, au début d'une phrase."""
    x = src.x
    regs = [r for r in src.regions if r[1] - r[0] >= length * SR] or src.regions
    if not regs:
        return None
    a, b = random.choice(regs)
    n = int(length * SR)
    if random.random() < onset_prob:
        s = max(0, a - random.randint(0, int(0.05 * SR)))
    else:
        s = random.randint(a, max(a, b - n))
    seg = x[s:s + n]
    if len(seg) < n:
        seg = np.pad(seg, (0, n - len(seg)))
    return seg
