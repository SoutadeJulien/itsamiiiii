"""Exporte le réseau anti-écho pour le moteur Rust (tract), en version trame par trame :
    entrées  feats [1, 1, 128], h1 [1, 1, 256], h2 [1, 1, 256]
    sorties  gains [1, 1, 64],  h1, h2
et la matrice des bandes (64 x 481, f32 petit-boutiste) qui sert aux énergies et à l'interpolation des gains.

    python tools/train_res/export.py [--ckpt .research/res_model2/best.pt]
"""
import argparse, os, sys

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, os.path.dirname(__file__))
import train as T  # noqa: E402


class Step(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, feats, h1, h2):
        return self.m(feats, h1, h2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.path.join(T.ROOT, '.research', 'res_model2', 'best.pt'))
    ap.add_argument('--out', default=os.path.join(T.ROOT, 'app', 'models'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = T.RES()
    m.load_state_dict(torch.load(a.ckpt, map_location='cpu'))
    m.eval()
    H = m.gru1.hidden_size
    NIN = m.inp[0].in_features
    f, h1, h2 = torch.randn(1, 1, NIN), torch.zeros(1, 1, H), torch.zeros(1, 1, H)
    p = os.path.join(a.out, 'res.onnx')
    torch.onnx.export(Step(m), (f, h1, h2), p, input_names=['feats', 'h1', 'h2'], output_names=['gains', 'h1o', 'h2o'],
                      opset_version=17, dynamo=False)
    # contrôle : 200 trames en continu, ONNX pas à pas == PyTorch sur la séquence
    sess = ort.InferenceSession(p, providers=['CPUExecutionProvider'])
    seq = torch.randn(1, 200, NIN)
    with torch.no_grad():
        ref, _, _ = m(seq)
    a1, a2, outs = np.zeros((1, 1, H), np.float32), np.zeros((1, 1, H), np.float32), []
    for t in range(200):
        g, a1, a2 = sess.run(None, {'feats': seq[:, t:t + 1].numpy(), 'h1': a1, 'h2': a2})
        outs.append(g)
    print('écart ONNX pas à pas / PyTorch :', float(np.abs(np.concatenate(outs, 1) - ref.numpy()).max()))
    W, _ = T.erb_bands()
    W.astype('<f4').tofile(os.path.join(a.out, 'res_bands.bin'))
    print('écrit', p, os.path.getsize(p) // 1024, 'Ko, et res_bands.bin', W.shape)


if __name__ == '__main__':
    main()
