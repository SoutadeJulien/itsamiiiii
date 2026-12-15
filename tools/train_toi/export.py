"""Exporte le détecteur « toi / pas toi » entraîné en ONNX (entrée [1, T, 80], sortie logit « toi »)
et calcule les seuils : pour chaque durée, le 1er centile des scores de tes tranches tenues à part
(1 % de ta voix prise pour un autre).

    python tools/train_toi/export.py [--ckpt .research/toi/best.pt] [--out core/models/toi.onnx]
"""
import argparse, json, os, sys

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, os.path.dirname(__file__))
import data  # noqa: E402
import train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.path.join(data.R, 'toi', 'best.pt'))
    ap.add_argument('--out', default=os.path.join(data.ROOT, 'core', 'models', 'toi.onnx'))
    a = ap.parse_args()
    init = np.load(os.path.join(data.R, 'spk', 'enrol_E.npy'))
    model = train.Model(os.path.join(data.R, 'spk', 'voxceleb_CAM++_LM.onnx'), init)
    model.load_state_dict(torch.load(a.ckpt, map_location='cpu'))
    model.eval()
    x = torch.randn(1, 28, 80)
    torch.onnx.export(model, x, a.out, input_names=['feats'], output_names=['logit'],
                      dynamic_axes={'feats': {1: 'T'}}, opset_version=17, dynamo=False)
    sess = ort.InferenceSession(a.out, providers=['CPUExecutionProvider'])
    with torch.no_grad():
        for T in (18, 28, 38, 98):
            f = torch.randn(1, T, 80)
            d = abs(sess.run(None, {'feats': f.numpy()})[0].item() - model(f).item())
            print(f'T={T} : écart ONNX / PyTorch {d:.2e}')
    me_t, other_t = data.sources('test')
    ev = train.eval_set(me_t, other_t)
    thr = {}
    with torch.no_grad():
        for L, (on, m, o) in ev.items():
            sm, so, son = model(m).numpy(), model(o).numpy(), model(on).numpy()
            t = float(np.quantile(sm, 0.01))
            thr[str(L)] = t
            print(f'{L} s : seuil {t:+.2f} -> autres reconnus {100 * np.mean(so < t):.1f} %, tes débuts coupés {100 * np.mean(son < t):.0f} %'
                  f' (tes tranches : méd {np.median(sm):+.1f}, autres : méd {np.median(so):+.1f})')
    json.dump(thr, open(os.path.splitext(a.out)[0] + '_seuils.json', 'w'), indent=1)
    print('écrit', a.out, os.path.getsize(a.out) // 1024, 'Ko')


if __name__ == '__main__':
    main()
