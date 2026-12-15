"""Réseau anti-écho résiduel : après l'AEC3, retire ce qui reste du son des enceintes (réverbération
de la pièce, distorsion) sans toucher à ta voix.

    python tools/train_res/train.py [--steps 20000] [--out .research/res_model]

Entrées par trame de 10 ms (48 kHz, fenêtre 20 ms) : énergies en 64 bandes (échelle ERB) de la sortie
AEC3 et du son des enceintes recalé (retard estimé par l'AEC3). Sortie : 64 gains (0..1) appliqués à la
sortie AEC3. Réseau récurrent (GRU) : il garde en mémoire ce qui est passé dans les enceintes.
"""
import argparse, glob, json, math, os, random, sys, time

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SR, NFFT, HOP, NB = 48000, 960, 480, 64
AEC_LAT = 562          # retard de la sortie AEC3 sur le micro (échantillons)
MIN_GAIN = 10 ** (-40 / 20)
# variante « fine » (NC_RES_FINE=1) : gains par case de 50 Hz (481) au lieu de 64 bandes, et le réseau
# voit aussi le détail des cases jusqu'à 8 kHz (harmoniques de la voix / de la musique)
FINE = os.environ.get('NC_RES_FINE') == '1'
FB = 161  # cases 0..8 kHz données en détail
BINS = NFFT // 2 + 1


def erb_bands(nb=NB, nfft=NFFT, sr=SR, fmin=30.0):
    """Bancs triangulaires sur l'échelle ERB ; chaque case de fréquence est partagée entre 2 bandes
    (somme = 1), ce qui permet d'interpoler les gains."""
    erb = lambda f: 21.4 * np.log10(1 + 0.00437 * f)
    inv = lambda e: (10 ** (e / 21.4) - 1) / 0.00437
    centers = inv(np.linspace(erb(fmin), erb(sr / 2), nb))
    freqs = np.arange(nfft // 2 + 1) * sr / nfft
    W = np.zeros((nb, len(freqs)), np.float32)
    for k in range(nb):
        lo = centers[k - 1] if k > 0 else 0.0
        hi = centers[k + 1] if k < nb - 1 else sr / 2 + 1
        c = centers[k]
        up = (freqs >= lo) & (freqs <= c)
        dn = (freqs > c) & (freqs <= hi)
        W[k, up] = (freqs[up] - lo) / max(c - lo, 1e-6) if k > 0 else 1.0
        W[k, dn] = (hi - freqs[dn]) / max(hi - c, 1e-6) if k < nb - 1 else 1.0
    W /= W.sum(0, keepdims=True)
    return W, centers


class RES(nn.Module):
    def __init__(self, nb=NB, hidden=256):
        super().__init__()
        nin = 2 * nb + (2 * FB if FINE else 0)
        self.inp = nn.Sequential(nn.Linear(nin, hidden), nn.ReLU())
        self.gru1 = nn.GRU(hidden, hidden, batch_first=True)
        self.gru2 = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Linear(2 * hidden, BINS if FINE else nb)

    def forward(self, feats, h1=None, h2=None):
        x = self.inp(feats)
        y1, h1 = self.gru1(x, h1)
        y2, h2 = self.gru2(y1, h2)
        g = torch.sigmoid(self.out(torch.cat([y1, y2], -1)))
        return MIN_GAIN + (1 - MIN_GAIN) * g, h1, h2


class Session:
    def __init__(self, d):
        self.meta = json.load(open(os.path.join(d, 'meta.json')))
        rd = lambda n: sf.read(os.path.join(d, n + '.flac'), dtype='float32')[0]
        # soustraction seule (AEC3 linéaire) : voix et écho passés séparément, puis additionnés
        clean, echo, ref = rd('clean_lin'), rd('echo_lin'), rd('ref')
        n = min(len(clean), len(echo))
        clean, echo = clean[:n], echo[:n]
        aec = clean + echo
        D = int((self.meta.get('echo_lin_delay_ms') or 0) * SR / 1000) + AEC_LAT
        ref = np.concatenate([np.zeros(D, np.float32), ref])[:len(aec)]
        clean = clean[:len(aec)]
        self.x = torch.from_numpy(np.stack([aec, ref, clean])).half()


def load_split(split):
    ds = sorted(glob.glob(os.path.join(ROOT, '.research', 'res', split + ('*' if split == 'train' else ''), '*', 'echo_lin.flac')))
    return [Session(os.path.dirname(d)) for d in ds]


class Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        W, _ = erb_bands()
        self.register_buffer('W', torch.from_numpy(W))
        self.register_buffer('win', torch.hann_window(NFFT, periodic=True).sqrt())

    def stft(self, x):
        return torch.stft(x, NFFT, HOP, window=self.win, return_complex=True, center=True).transpose(1, 2)  # B,T,F

    def istft(self, X):
        return torch.istft(X.transpose(1, 2), NFFT, HOP, window=self.win, center=True)

    def feats(self, E, X):
        pe = (E.abs() ** 2) @ self.W.T
        px = (X.abs() ** 2) @ self.W.T
        f = [torch.log10(pe + 1e-10), torch.log10(px + 1e-10)]
        if FINE:
            f += [torch.log10(E[..., :FB].abs() ** 2 + 1e-10), torch.log10(X[..., :FB].abs() ** 2 + 1e-10)]
        return torch.cat(f, -1) / 4 + 2

    def gains_to_bins(self, g):
        return g if FINE else g @ self.W  # B,T,F


def batch(sessions, n, secs, skip=6.0):
    L = int(secs * SR)
    xs = []
    for _ in range(n):
        s = random.choice(sessions)
        T = s.x.shape[1]
        a = random.randint(int(skip * SR), T - L)
        xs.append(s.x[:, a:a + L].float())
    x = torch.stack(xs)  # B,3,L
    g = 10 ** (torch.empty(n, 1, 1).uniform_(-12, 6) / 20)  # niveaux variés
    return x * g


def loss_fn(Y, S, c=0.3):
    my, ms = Y.abs().clamp_min(1e-8) ** c, S.abs().clamp_min(1e-8) ** c
    over = (ms > my).float()  # ta voix retirée par erreur : pénalisé plus fort
    l_mag = ((my - ms) ** 2 * (1 + 1.0 * over)).mean()
    l_cplx = ((Y / Y.abs().clamp_min(1e-8) * my - S / S.abs().clamp_min(1e-8) * ms).abs() ** 2).mean()
    return l_mag + 0.3 * l_cplx


@torch.no_grad()
def evaluate(model, fe, val, dev, secs=30.0):
    """Sessions de validation (après 8 s). L'entrée étant voix + écho exactement, on mesure séparément
    l'écho retiré par le réseau et ce qu'il retire de ta voix (gains appliqués à chaque composante)."""
    model.eval()
    erle, dist = [], []
    db = lambda v: 10 * torch.log10(v + 1e-12).item()
    for s in val:
        x = s.x[:, int(8 * SR):int((8 + secs) * SR)].float().unsqueeze(0).to(dev)
        E, X, S = fe.stft(x[:, 0]), fe.stft(x[:, 1]), fe.stft(x[:, 2])
        g, _, _ = model(fe.feats(E, X))
        G = fe.gains_to_bins(g)
        R = E - S
        erle.append(db((R.abs() ** 2).sum()) - db(((G * R).abs() ** 2).sum()))
        if s.meta['talk']:
            dist.append(db((((1 - G) * S).abs() ** 2).sum()) - db((S.abs() ** 2).sum()))
    model.train()
    return float(np.mean(erle)), float(np.mean(dist))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--secs', type=float, default=4.0)
    ap.add_argument('--out', default=os.path.join(ROOT, '.research', 'res_model'))
    ap.add_argument('--init', help='repartir de ce modèle')
    ap.add_argument('--lr', type=float, default=1e-3)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = 'cuda'
    t0 = time.time()
    train, val = load_split('train'), load_split('val')
    print(f'{len(train)} sessions d\'entraînement, {len(val)} de validation ({time.time() - t0:.0f} s)', flush=True)
    fe = Frontend().to(dev)
    model = RES().to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev))
    print(f'{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M paramètres', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    r = evaluate(model, fe, val, dev)
    print(f'[    0] écho résiduel retiré {r[0]:5.1f} dB | ta voix abîmée à {r[1]:6.1f} dB', flush=True)
    best = -1e9
    for step in range(1, a.steps + 1):
        x = batch(train, a.batch, a.secs).to(dev)
        E, X, S = fe.stft(x[:, 0]), fe.stft(x[:, 1]), fe.stft(x[:, 2])
        g, _, _ = model(fe.feats(E, X))
        loss = loss_fn(E * fe.gains_to_bins(g), S)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0:
            print(f'  pas {step} perte {loss.item():.4f} ({time.time() - t0:.0f} s)', flush=True)
        if step % 1000 == 0 or step == a.steps:
            r = evaluate(model, fe, val, dev)
            print(f'[{step:5d}] écho résiduel retiré {r[0]:5.1f} dB | ta voix abîmée à {r[1]:6.1f} dB', flush=True)
            score = r[0] - max(0.0, r[1] + 25)  # voix abîmée au-delà de -25 dB : pénalisé
            torch.save(model.state_dict(), os.path.join(a.out, 'last.pt'))
            if score > best:
                best = score
                torch.save(model.state_dict(), os.path.join(a.out, 'best.pt'))
                print('  -> meilleur, sauvegardé', flush=True)


if __name__ == '__main__':
    main()
