"""Affinage du détecteur « toi / pas toi » sur la voix d'un utilisateur, lancé par l'appli.
Autonome : ce fichier seul + le paquet de données (build_pack.py).

    python affiner.py --voix enregistrement.wav [autre.wav ...] --profil profil.json --donnees pack/
                      --sortie toi.onnx [--pas 600] [--lot 64]

Écrit toi.onnx et toi.json (seuils). Messages pour l'appli, une ligne chacun :
    ETAPE <texte>      PROGRES <fait> <total>      FINI <texte>      ERREUR <texte>

Méthode (voir train.py) : CAM++ affiné de bout en bout sur des extraits de 0,2 à 0,5 s, ta voix contre
d'autres voix, avec des mises en situation au hasard (égalisation, réverbération, bruits, et pour les autres
voix, passage par des enceintes). Mesuré avec 80 s de voix : 93 % des débuts de phrase des autres reconnus
en 0,3 s (21 % avant affinage), aucun de tes débuts de phrase coupé ; ~11 min sur un processeur à 6 cœurs.
Le dernier cinquième de ta voix est gardé à part pour régler les seuils.
"""
import argparse, glob, json, os, random, sys, time

import numpy as np


def say(*a):
    print(*a, flush=True)


FR = False


def tr(en, fr):
    """Message dans la langue de l'appli (--langue en|fr)."""
    return fr if FR else en


SR = 16000
LENGTHS = (0.2, 0.25, 0.3, 0.4, 0.5)


def load16(p):
    import soundfile as sf
    from scipy.signal import resample_poly
    from math import gcd
    x, sr = sf.read(p, dtype='float32', always_2d=True)
    x = x.mean(1)
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def regions(x, thr_db=-35.0, min_len=0.3):
    """Régions de voix (énergie par 10 ms relative au maximum), trous < 150 ms bouchés."""
    e = 10 * np.log10(np.convolve(x ** 2, np.ones(160) / 160, 'valid')[::160] + 1e-12)
    # au-dessus du fond de la pièce, et pas trop loin des passages les plus forts
    act = e > max(np.percentile(e, 99) + thr_db, np.percentile(e, 10) + 10)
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


class Clip:
    def __init__(self, x, regs):
        self.x, self.regions = x, regs


def crop(c, length, onset_prob=0.5):
    regs = [r for r in c.regions if r[1] - r[0] >= length * SR] or c.regions
    if not regs:
        return None
    a, b = random.choice(regs)
    n = int(length * SR)
    s = max(0, a - random.randint(0, int(0.05 * SR))) if random.random() < onset_prob else random.randint(a, max(a, b - n))
    seg = c.x[s:s + n]
    return np.pad(seg, (0, n - len(seg))) if len(seg) < n else seg


def augment(x, noises, loudspeaker=False):
    from scipy.signal import butter, sosfilt, fftconvolve
    y = x.copy()
    if loudspeaker:
        sos = np.vstack([butter(2, random.uniform(120, 300), 'hp', fs=SR, output='sos'),
                         butter(2, random.uniform(5000, 7500), 'lp', fs=SR, output='sos')])
        y = sosfilt(sos, y).astype(np.float32)
    if random.random() < 0.6:
        sos = np.vstack([butter(2, random.uniform(50, 300), 'hp', fs=SR, output='sos'),
                         butter(2, random.uniform(3500, 7900), 'lp', fs=SR, output='sos')])
        y = sosfilt(sos, y).astype(np.float32)
    if random.random() < (0.8 if loudspeaker else 0.4):
        rt60 = random.uniform(0.15, 0.7)
        t = np.arange(int(SR * min(1.0, rt60 * 1.2))) / SR
        h = np.random.randn(len(t)) * np.exp(-6.9 * t / rt60)
        h[:int(0.002 * SR)] *= 0.2
        h[0] = 1.0
        y = fftconvolve(y, h / np.sqrt(np.sum(h ** 2)))[: len(y)].astype(np.float32)
    rms = np.sqrt(np.mean(y ** 2)) + 1e-9
    if random.random() < 0.6:
        n = random.choice(noises)
        if random.random() < 0.3:
            n = np.cumsum(np.random.randn(len(y))).astype(np.float32)
            n -= np.convolve(n, np.ones(400) / 400, 'same')
        st = random.randint(0, max(0, len(n) - len(y)))
        n = np.resize(n[st:st + len(y)], len(y))
        y = y + n * (rms / (np.sqrt(np.mean(n ** 2)) + 1e-9)) * 10 ** (-random.uniform(5, 30) / 20)
    y *= 10 ** (random.uniform(-25, 0) / 20) / (np.abs(y).max() + 1e-9)
    return y.astype(np.float32)


def tract_friendly(path):
    """Simplifie le graphe exporté (onnx2torch laisse des centaines d'opérations de forme) et remplace le
    produit final [1, 512] x [512] par multiplication + somme : le moteur de l'appli (tract) ne compile pas
    ce MatMul."""
    import onnx, onnxslim
    from onnx import helper, numpy_helper
    m = onnxslim.slim(onnx.load(path))
    g = m.graph
    for n in [n for n in g.node if n.op_type == 'MatMul']:
        out = n.output[0]
        ax = numpy_helper.from_array(np.array([-1], dtype=np.int64), name=n.name + '_axes')
        g.initializer.append(ax)
        k = list(g.node).index(n)
        g.node.remove(n)
        g.node.insert(k, helper.make_node('ReduceSum', [out + '_mul', ax.name], [out], name=n.name + '_rs', keepdims=0))
        g.node.insert(k, helper.make_node('Mul', list(n.input), [out + '_mul'], name=n.name + '_mul'))
    onnx.checker.check_model(m)
    onnx.save(m, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--voix', nargs='+', required=True)
    ap.add_argument('--profil', required=True)
    ap.add_argument('--donnees', required=True)
    ap.add_argument('--sortie', required=True)
    ap.add_argument('--pas', type=int, default=600)
    ap.add_argument('--lot', type=int, default=64)
    ap.add_argument('--langue', default='en')
    a = ap.parse_args()
    global FR
    FR = a.langue == 'fr'
    random.seed(1)
    np.random.seed(1)

    say('ETAPE ' + tr('Loading PyTorch', 'Chargement de PyTorch'))
    import torch, torchaudio, onnx, onnx2torch
    torch.manual_seed(1)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cpu':
        torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))

    def fbank(x):
        f = torchaudio.compliance.kaldi.fbank(torch.from_numpy(x * 32768.0).unsqueeze(0), num_mel_bins=80, frame_length=25,
                                              frame_shift=10, dither=0.0, sample_frequency=SR, window_type='hamming')
        return f - f.mean(0, keepdim=True)

    class Model(torch.nn.Module):
        def __init__(self, onnx_path, init):
            super().__init__()
            self.backbone = onnx2torch.convert(onnx.load(onnx_path))
            self.ref = torch.nn.Parameter(torch.tensor(init, dtype=torch.float32))
            self.scale = torch.nn.Parameter(torch.tensor(10.0))
            self.bias = torch.nn.Parameter(torch.tensor(-2.0))

        def forward(self, feats):
            e = torch.nn.functional.normalize(self.backbone(feats), dim=-1)
            return self.scale * (e @ torch.nn.functional.normalize(self.ref, dim=0)) + self.bias

    say('ETAPE ' + tr('Reading your voice and the sample voices', 'Lecture de ta voix et des voix d\'exemple'))
    mine, held, room = [], [], []
    for p in a.voix:
        x = load16(p)
        regs = regions(x)
        if not regs:
            continue
        # le dernier cinquième (dans le temps) est gardé à part pour les seuils
        cut = int(len(x) * 0.8)
        first = [(a, min(b, cut)) for a, b in regs if a < cut - SR // 2]
        last = [(max(a, cut), b) for a, b in regs if b > cut + SR // 2]
        mine.append(Clip(x, first or regs))
        if last:
            held.append(Clip(x, last))
        # fond de ta pièce, entre les phrases
        for (_, b), (c, _) in zip(regs, regs[1:]):
            if c - b > 0.3 * SR:
                room.append(x[b + 800:c - 800])
    total = sum(r[1] - r[0] for c in mine for r in c.regions) / SR
    if total < 30:
        say('ERREUR ' + tr(f'Not enough of your voice ({total:.0f} s): record your voice in the app first.', f'Trop peu de ta voix ({total:.0f} s) : enregistre ta voix dans l\'appli d\'abord.'))
        sys.exit(1)
    if not held:
        held = mine
    others = []
    for p in sorted(glob.glob(os.path.join(a.donnees, 'voix', '*.flac'))):
        x = load16(p)
        others.append(Clip(x, [(0, len(x))]))
    noises = [load16(p) for p in sorted(glob.glob(os.path.join(a.donnees, 'bruits', '*.flac')))] + [r for r in room if len(r) > SR // 10]
    if len(others) < 100 or not noises:
        say('ERREUR ' + tr('Incomplete data pack: download it again.', 'Paquet de données incomplet : relance le téléchargement.'))
        sys.exit(1)
    init = np.array(json.load(open(a.profil))['print'], dtype=np.float32)
    say('ETAPE ' + tr(f'Fine-tuning ({total:.0f} s of your voice, {len(others)} other voices, {"GPU" if dev == "cuda" else "CPU"})',
                      f'Affinage ({total:.0f} s de ta voix, {len(others)} autres voix, {"carte graphique" if dev == "cuda" else "processeur"})'))
    model = Model(os.path.join(a.donnees, 'modele', 'campplus.onnx'), init).to(dev)
    opt = torch.optim.AdamW([{'params': model.backbone.parameters(), 'lr': 3e-5},
                             {'params': [model.ref, model.scale, model.bias], 'lr': 1e-3}], weight_decay=1e-4)
    lossf = torch.nn.BCEWithLogitsLoss()
    t0 = time.time()
    for step in range(1, a.pas + 1):
        L = random.choice(LENGTHS)
        xs, ys = [], []
        while len(xs) < a.lot:
            pos = len(xs) % 2 == 0
            seg = crop(random.choice(mine if pos else others), L)
            if seg is None or np.sqrt(np.mean(seg ** 2)) < 1e-4:
                continue
            xs.append(fbank(augment(seg, noises, (not pos) and random.random() < 0.5)))
            ys.append(1.0 if pos else 0.0)
        loss = lossf(model(torch.stack(xs).to(dev)), torch.tensor(ys).to(dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 5 == 0 or step == a.pas:
            say(f'PROGRES {step} {a.pas} {time.time() - t0:.0f}')

    say('ETAPE ' + tr('Setting thresholds and exporting', 'Réglage des seuils et export'))
    model.eval().cpu()
    with torch.no_grad():
        n = int(0.3 * SR)
        # tranches de 0,3 s vraiment parlées : pas plus de 30 dB sous les passages les plus forts
        sl = []
        for c in held:
            loud = np.percentile(np.abs(c.x), 99.9)
            for s, e in c.regions:
                for k in range(s, e - n, int(0.1 * SR)):
                    w = c.x[k:k + n]
                    if np.sqrt(np.mean(w ** 2)) > loud * 10 ** (-30 / 20):
                        sl.append(fbank(w))
        if len(sl) < 20:
            raise RuntimeError(tr('not enough speech at the end of the recording to set the thresholds', 'pas assez de voix à la fin de l\'enregistrement pour régler les seuils'))
        mine_s = torch.cat([model(torch.stack(sl[i:i + 128])) for i in range(0, len(sl), 128)]).numpy()
        osl = [fbank(c.x[:n]) for c in others[::7] if len(c.x) >= n]
        oth_s = torch.cat([model(torch.stack(osl[i:i + 128])) for i in range(0, len(osl), 128)]).numpy()
    # seuil « pas toi » réglé sur les voix d'exemple (des milliers, donc stable) : 80 % d'entre elles reconnues
    # en 0,3 s. La partie mise de côté de ta voix (~80 tranches) est trop petite pour régler un seuil :
    # son 1er centile n'est que son minimum, et un souffle ou un bruit le fait plonger.
    other_thr = float(np.quantile(oth_s, 0.80))
    me_thr = float(max(2.0, other_thr + 1.0))
    caught = float(np.mean(oth_s < other_thr))
    kept = float(np.mean(mine_s >= other_thr))
    # taille fixe : 0,3 s = 28 trames (ce que l'appli lui donne) ; une taille variable ajoute des milliers
    # d'opérations de forme que le moteur de l'appli (tract) ne sait pas compiler
    torch.onnx.export(model, torch.randn(1, 28, 80), a.sortie, input_names=['feats'], output_names=['logit'],
                      opset_version=17, dynamo=False)
    tract_friendly(a.sortie)
    json.dump({'me': me_thr, 'other': other_thr, 'autres_reconnus': caught, 'toi_garde': kept, 'voix_s': total,
               'quand': int(time.time())}, open(os.path.splitext(a.sortie)[0] + '.json', 'w'))
    say('FINI ' + tr(f'Detector fine-tuned: {100 * kept:.0f} % of your voice kept, {100 * caught:.0f} % of other voices recognised within 0.3 s.',
                     f'Détecteur affiné : {100 * kept:.0f} % de ta voix gardée, {100 * caught:.0f} % des autres voix reconnues en 0,3 s.'))


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:  # message lisible pour l'appli
        say(f'ERREUR {type(e).__name__} : {e}')
        sys.exit(1)
