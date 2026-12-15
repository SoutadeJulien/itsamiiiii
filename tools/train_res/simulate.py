"""Simule des sessions « enceintes + ta voix » pour entraîner le réseau anti-écho résiduel.

    python tools/train_res/simulate.py [--n 200] [--secs 60] [--out .research/res]

Chaque session (une pièce fixe, 48 kHz) :
  ref.flac     ce qui part vers les enceintes : musique chantée (Jamendo), paroles (FLEURS, LibriSpeech), silences
  mic.flac     ce qu'entend le micro : écho (enceintes -> distorsion légère -> pièce -> retard) + ta voix + bruit
  clean.flac   la cible : ta voix (avec la coloration du micro) + le bruit de fond, sans écho
  meta.json    réglages tirés au hasard
Puis aec.flac = sortie de l'AEC3 (nc-aec, sans reprise des aigus) : l'entrée réelle du réseau.
Sessions « val » : chansons et fichiers de ta voix jamais vus à l'entraînement.
"""
import argparse, glob, json, os, random, subprocess, sys

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, fftconvolve, resample_poly

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
R = os.path.join(ROOT, '.research')
SR = 48000
AEC = os.path.join(ROOT, 'app', 'target', 'release', 'nc-aec.exe')


def load(p, sr_target=SR):
    x, sr = sf.read(p, dtype='float32', always_2d=True)
    x = x.mean(1)
    if sr != sr_target:
        from math import gcd
        g = gcd(sr, sr_target)
        x = resample_poly(x, sr_target // g, sr // g).astype(np.float32)
    return x


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-9)


def sources():
    music = sorted(glob.glob(os.path.join(R, 'music', 'wav48', '*.flac')))
    voice = sorted(glob.glob(os.path.join(R, 'voixpro', 'wav48', '*.flac')))
    speech = sorted(glob.glob(os.path.join(R, 'fleurs', 'data', 'fr_fr', 'audio', 'test', '*.wav')))
    speech += sorted(glob.glob(os.path.join(R, 'libri_test', 'LibriSpeech', 'test-clean', '*', '*', '*.flac')))
    rnd = random.Random(0)
    for l in (music, voice, speech):
        rnd.shuffle(l)
    split = lambda l, k: (l[k:], l[:k])
    return {'train': dict(zip(('music', 'voice', 'speech'), (split(music, 8)[0], split(voice, 15)[0], split(speech, 200)[0]))),
            'val': dict(zip(('music', 'voice', 'speech'), (split(music, 8)[1], split(voice, 15)[1], split(speech, 200)[1])))}


def room_ir(rt60, direct_ms):
    """Trajet enceintes -> micro : son direct, premières réflexions, traîne exponentielle."""
    n = int(SR * min(1.2, rt60 * 1.5))
    t = np.arange(n) / SR
    h = np.random.randn(n) * np.exp(-6.9 * t / rt60)
    h *= np.minimum(1.0, t / 0.004)  # la traîne démarre après quelques ms
    d = int(direct_ms * SR / 1000)
    h[d] += random.uniform(1.5, 6.0) * np.sqrt(np.mean(h[:int(0.05 * SR)] ** 2) * SR * 0.05)
    for _ in range(random.randint(3, 8)):  # réflexions
        k = d + int(random.uniform(1, 25) * SR / 1000)
        if k < n:
            h[k] += random.uniform(-1, 1) * h[d] * 0.5
    h[:d] = 0
    return (h / np.sqrt(np.sum(h ** 2))).astype(np.float32)


def speaker(x):
    """Enceinte : bande passante, bosse dans les graves, légère saturation."""
    lo, hi = random.uniform(40, 150), random.uniform(9000, 20000)
    y = sosfilt(np.vstack([butter(2, lo, 'hp', fs=SR, output='sos'), butter(2, hi, 'lp', fs=SR, output='sos')]), x)
    if random.random() < 0.7:  # graves plus forts (petites enceintes, caisson)
        y = y + random.uniform(0.3, 1.5) * sosfilt(butter(2, random.uniform(80, 250), 'lp', fs=SR, output='sos'), y)
    drive = random.choice([0, 0, random.uniform(0.5, 3)])
    if drive:
        g = rms(y)
        y = np.tanh(drive * y / (4 * g)) * 4 * g / drive
    return y.astype(np.float32)


def mic_color(x):
    lo, hi = random.uniform(40, 120), random.uniform(14000, 22000)
    sos = np.vstack([butter(2, lo, 'hp', fs=SR, output='sos'), butter(2, hi, 'lp', fs=SR, output='sos')])
    return sosfilt(sos, x).astype(np.float32)


def noise(n):
    w = np.random.randn(n).astype(np.float32)
    kind = random.random()
    if kind < 0.4:  # rose approx
        w = sosfilt(butter(1, 200, 'lp', fs=SR, output='sos'), w) * 3 + w * 0.3
    elif kind < 0.7:  # grave (ventilation)
        w = sosfilt(butter(2, random.uniform(80, 400), 'lp', fs=SR, output='sos'), w)
    rumble = sosfilt(butter(2, 40, 'lp', fs=SR, output='sos'), np.random.randn(n)) * random.uniform(0, 30)
    return (w + rumble).astype(np.float32)


def timeline(pool, n, fill, gap, rng_level):
    """Pistes : extraits de fichiers enchaînés, avec des silences, à des niveaux variés."""
    out = np.zeros(n, np.float32)
    t = int(random.uniform(0, 2) * SR)
    while t < n:
        if random.random() < fill:
            x = load(random.choice(pool))
            L = int(random.uniform(3, 15) * SR)
            s = random.randint(0, max(0, len(x) - L))
            seg = x[s:s + L]
            if rms(seg) < 1e-4:
                continue
            seg = seg / rms(seg) * 10 ** (random.uniform(*rng_level) / 20)
            e = min(n, t + len(seg))
            out[t:e] += seg[:e - t]
            t = e
        t += int(random.uniform(*gap) * SR)
    return out


def session(src, secs, i, out_dir):
    n = int(secs * SR)
    meta = {}
    # côté enceintes : musique ou paroles (ou mélange), avec des silences
    kind = random.choice(['music', 'music', 'speech', 'mix'])
    pools = {'music': src['music'], 'speech': src['speech'], 'mix': src['music'] + src['speech']}[kind]
    ref = timeline(pools, n, fill=0.85, gap=(0, 3), rng_level=(-30, -14))
    # côté micro : ta voix, avec des pauses (parfois pas du tout : écho seul)
    talk = random.random() < 0.85
    voice = timeline(src['voice'], n, fill=0.7, gap=(0.3, 4), rng_level=(-28, -16)) if talk else np.zeros(n, np.float32)
    voice = mic_color(voice)
    near_rt = random.uniform(0.05, 0.25)
    voice = (0.85 * voice + 0.15 * fftconvolve(voice, room_ir(near_rt, 1.0))[:n]).astype(np.float32)
    # écho : enceintes -> pièce -> retard du système (lecture + capture)
    rt60 = random.uniform(0.15, 0.8)
    bulk = random.uniform(0.04, 0.25)
    direct_ms = random.uniform(1, 6)
    real = os.environ.get('NC_REAL_RIR')
    if real:
        # ta vraie pièce (mesurée au balayage) : légères variations de la traîne (porte, objets, position)
        h = np.load(real).astype(np.float32)
        k = int(np.argmax(np.abs(h)))
        t = np.maximum(0, np.arange(len(h)) - k) / SR
        h = h * np.exp(random.uniform(-1.5, 1.5) * t)
        h[k + 48:] += np.random.randn(len(h) - k - 48).astype(np.float32) * np.abs(h[k + 48:]) * random.uniform(0, 0.3)
        h /= np.sqrt(np.sum(h ** 2))
        meta['room'] = 'reelle'
        sp = ref if random.random() < 0.7 else speaker(ref)  # le trajet mesuré inclut déjà tes enceintes
        echo = fftconvolve(sp, h)[:n]
    else:
        echo = fftconvolve(speaker(ref), room_ir(rt60, direct_ms))[:n]
    b = int(bulk * SR)
    echo = np.concatenate([np.zeros(b, np.float32), echo[:n - b]]).astype(np.float32)
    # niveau de l'écho par rapport à ta voix (ou absolu si tu ne parles pas)
    ser = random.uniform(-25, 8)  # écho / voix, dB
    target_echo = (rms(voice[voice != 0]) if talk else 10 ** (-24 / 20)) * 10 ** (ser / 20)
    echo *= target_echo / rms(echo[echo != 0])
    nz = noise(n)
    nz *= 10 ** (random.uniform(-75, -58) / 20) / rms(nz)
    real_noise = os.environ.get('NC_REAL_NOISE')
    if real_noise and random.random() < 0.7:  # ton vrai bruit de fond
        b0 = load(real_noise)
        nz = np.resize(np.concatenate([b0, b0[::-1]]), n) * 10 ** (random.uniform(-6, 4) / 20)
    clean = voice + nz
    mic = clean + echo
    peak = max(1.0, np.abs(mic).max() / 0.9, np.abs(ref).max() / 0.9)
    mic, clean, ref = mic / peak, clean / peak, ref / peak
    meta.update(kind=kind, talk=talk, rt60=rt60, bulk=bulk, ser=ser, near_rt=near_rt)
    d = os.path.join(out_dir, f'{i:04d}')
    os.makedirs(d, exist_ok=True)
    for name, x in (('ref', ref), ('mic', mic), ('clean', clean)):
        sf.write(os.path.join(d, name + '.flac'), x.astype(np.float32), SR, subtype='PCM_24')
    json.dump(meta, open(os.path.join(d, 'meta.json'), 'w'))
    # entrée réelle du réseau : l'AEC3 (suppression très douce, sans reprise des aigus)
    tmp = [os.path.join(d, f) for f in ('_mic.wav', '_ref.wav', '_aec.wav')]
    sf.write(tmp[0], mic.astype(np.float32), SR, subtype='FLOAT')
    sf.write(tmp[1], ref.astype(np.float32), SR, subtype='FLOAT')
    env = dict(os.environ, NC_AEC=os.environ.get('NC_AEC', 'tres-doux'), NC_AIGUS='0')
    r = subprocess.run([AEC, tmp[0], tmp[1], tmp[2]], env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    delays = [int(l.split('délai Some(')[1].split(')')[0]) for l in r.stderr.splitlines() if 'délai Some(' in l]
    meta['aec_delay_ms'] = delays[-1] if delays else None
    json.dump(meta, open(os.path.join(d, 'meta.json'), 'w'))
    a, _ = sf.read(tmp[2], dtype='float32')
    sf.write(os.path.join(d, 'aec.flac'), a, SR, subtype='PCM_24')
    for f in tmp:
        os.remove(f)
    sys.path.insert(0, os.path.dirname(__file__))
    from backfill import clean_aec
    clean_aec(d)  # cible : ta voix passée seule dans l'AEC3
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--val', type=int, default=12)
    ap.add_argument('--secs', type=float, default=60)
    ap.add_argument('--out', default=os.path.join(R, 'res'))
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--part', type=int, default=0, help='processus k sur --parts (en parallèle)')
    ap.add_argument('--parts', type=int, default=1)
    a = ap.parse_args()
    src = sources()
    for split, n in (('val', a.val), ('train', a.n)):
        od = os.path.join(a.out, split)
        for i in range(a.part, n, a.parts):
            random.seed(a.seed * 100003 + i + (0 if split == 'train' else 50000))
            np.random.seed(a.seed * 100003 + i + (0 if split == 'train' else 50000))
            if os.path.exists(os.path.join(od, f'{i:04d}', 'aec.flac')):
                continue
            m = session(src[split], a.secs, i, od)
            print(split, i, m, flush=True)


if __name__ == '__main__':
    main()
