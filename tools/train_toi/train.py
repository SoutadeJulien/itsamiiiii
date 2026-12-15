"""Affine CAM++ (WeSpeaker, converti d'ONNX) en détecteur « toi / pas toi » sur 0,2-0,5 s de voix.

    python tools/train_toi/train.py [--steps 3000] [--out .research/toi]

Évaluation (voix et enregistrements jamais vus à l'entraînement), sur des débuts de phrase :
  - « toi coupé » : part de TES débuts de phrase (micro de bureau, essais tenus à part) classés « pas toi »
  - « autres reconnus » : part des débuts de phrase d'autres voix classés « pas toi »
    (propres, et passées par des enceintes simulées)
pour le seuil le plus strict qui ne coupe aucun de tes débuts de phrase (et à 1 % de coupure).
"""
import argparse, os, random, sys, time

import numpy as np
import onnx, onnx2torch
import torch, torchaudio

sys.path.insert(0, os.path.dirname(__file__))
import data  # noqa: E402

SR = 16000
LENGTHS = (0.2, 0.25, 0.3, 0.4, 0.5)


def fbank(x):
    f = torchaudio.compliance.kaldi.fbank(torch.from_numpy(x * 32768.0).unsqueeze(0), num_mel_bins=80, frame_length=25,
                                          frame_shift=10, dither=0.0, sample_frequency=SR, window_type='hamming')
    return f - f.mean(0, keepdim=True)


class Model(torch.nn.Module):
    """CAM++ -> empreinte 512 -> score « toi » (logit)."""

    def __init__(self, onnx_path, init_print):
        super().__init__()
        self.backbone = onnx2torch.convert(onnx.load(onnx_path))
        self.ref = torch.nn.Parameter(torch.tensor(init_print, dtype=torch.float32))
        self.scale = torch.nn.Parameter(torch.tensor(10.0))
        self.bias = torch.nn.Parameter(torch.tensor(-2.0))

    def forward(self, feats):
        e = torch.nn.functional.normalize(self.backbone(feats), dim=-1)
        r = torch.nn.functional.normalize(self.ref, dim=0)
        return self.scale * (e @ r) + self.bias


def batch(me, other, n, length, rng):
    xs, ys = [], []
    while len(xs) < n:
        pos = len(xs) % 2 == 0
        src = rng.choice(me if pos else other)
        seg = data.crop(src, length)
        if seg is None or np.sqrt(np.mean(seg ** 2)) < 1e-4:
            continue
        loudspeaker = (not pos) and random.random() < 0.5
        xs.append(fbank(data.augment(seg, loudspeaker)))
        ys.append(1.0 if pos else 0.0)
    return torch.stack(xs), torch.tensor(ys)


def eval_set(me_test, other_test, seed=0):
    """Ensemble d'évaluation figé, extraits de 0,2 / 0,3 / 0,4 s :
    tes débuts de phrase réels + toutes tes tranches (pas de 0,1 s) des essais tenus à part ;
    débuts de phrase d'autres voix, propres et passées par des enceintes simulées."""
    random.seed(seed)
    np.random.seed(seed)
    out = {}
    for L in (0.2, 0.3, 0.4):
        n = int(L * SR)
        onsets, mine = [], []
        for s in me_test:  # sans mise en situation : c'est ton vrai micro
            _ = s.x
            for a, b in s.regions:
                if a + n <= len(s.x):
                    onsets.append(fbank(s.x[a:a + n]))
                for k in range(a, b - n, int(0.1 * SR)):
                    mine.append(fbank(s.x[k:k + n]))
        oth = []
        for s in other_test[::3]:
            _ = s.x
            for a, b in s.regions[:1]:
                seg = s.x[a:a + n]
                if len(seg) == n:
                    oth.append(fbank(seg))
                    oth.append(fbank(data.augment(seg, loudspeaker=True)))
        out[L] = (torch.stack(onsets), torch.stack(mine), torch.stack(oth))
    return out


@torch.no_grad()
def evaluate(model, ev, dev):
    """Seuil = 1er centile de tes tranches (1 % de ta voix prise pour un autre).
    Renvoie (n débuts, n tranches, n autres, autres reconnus, tes débuts coupés)."""
    model.eval()
    run = lambda t: torch.cat([model(t[i:i + 256].to(dev)).cpu() for i in range(0, len(t), 256)])
    res = {}
    for L, (on, m, o) in ev.items():
        son, sm, so = run(on), run(m), run(o)
        thr = torch.quantile(sm, 0.01).item()
        res[L] = (len(son), len(sm), len(so), (so < thr).float().mean().item(), (son < thr).float().mean().item())
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--out', default=os.path.join(data.R, 'toi'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    rng = random.Random(1)
    me, other = data.sources('train')
    me_t, other_t = data.sources('test')
    print(f'entraînement : {len(me)} fichiers toi, {len(other)} autres | test : {len(me_t)} toi, {len(other_t)} autres', flush=True)
    ev = eval_set(me_t, other_t)
    print('évaluation : ' + ', '.join(f'{L}s {len(v[0])} débuts + {len(v[1])} tranches de toi / {len(v[2])} autres' for L, v in ev.items()), flush=True)
    init = np.load(os.path.join(data.R, 'spk', 'enrol_E.npy'))
    model = Model(os.path.join(data.R, 'spk', 'voxceleb_CAM++_LM.onnx'), init).to(dev)

    def show(step):
        r = evaluate(model, ev, dev)
        print(f'[{step:5d}] (1 % de ta voix prise pour un autre) ' + ' | '.join(f'{L}s : autres reconnus {100 * v[3]:4.1f} %, tes débuts coupés {100 * v[4]:3.0f} %' for L, v in r.items()), flush=True)
        return r

    show(0)
    head = [model.ref, model.scale, model.bias]
    opt = torch.optim.AdamW([{'params': model.backbone.parameters(), 'lr': 3e-5}, {'params': head, 'lr': 1e-3}], weight_decay=1e-4)
    lossf = torch.nn.BCEWithLogitsLoss()
    best, t0 = -1, time.time()
    for step in range(1, a.steps + 1):
        L = rng.choice(LENGTHS)
        x, y = batch(me, other, a.batch, L, rng)
        loss = lossf(model(x.to(dev)), y.to(dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f'  pas {step} perte {loss.item():.3f} ({time.time() - t0:.0f} s)', flush=True)
        if step % 500 == 0 or step == a.steps:
            r = show(step)
            score = r[0.3][3] + r[0.2][3] - 2 * (r[0.3][4] + r[0.2][4])
            if score > best:
                best = score
                torch.save(model.state_dict(), os.path.join(a.out, 'best.pt'))
                print('  -> meilleur, sauvegardé', flush=True)


if __name__ == '__main__':
    main()
