"""Construit le paquet de données de l'affinage, à télécharger par l'appli (« Améliorer la reconnaissance ») :

    pack/
      modele/campplus.onnx     CAM++ (WeSpeaker, Apache 2.0), point de départ de l'affinage
      voix/*.flac              autres voix, 16 kHz, jusqu'à 6 s de parole par fichier
                               (LibriSpeech test-clean, CC BY 4.0 ; FLEURS français test, CC BY 4.0)
      bruits/*.flac            bruits de fond (ESC-50, CC BY-NC 3.0 : usage non commercial)
      LICENCES.txt

    python tools/train_toi/build_pack.py [--out dist/affinage-donnees.zip]
"""
import argparse, glob, os, shutil, sys, zipfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(__file__))
import data  # noqa: E402

KEEP = 6.0

LICENCES = """Données de l'affinage de noiseCanceller

modele/campplus.onnx : CAM++ entraîné sur VoxCeleb, projet WeSpeaker (https://github.com/wenet-e2e/wespeaker),
  licence Apache 2.0.
voix/libri-* : extraits de LibriSpeech test-clean (V. Panayotov et al., https://www.openslr.org/12),
  licence CC BY 4.0. Extraits raccourcis et rééchantillonnés à 16 kHz.
voix/fleurs-* : extraits de FLEURS, français, test (Google, https://huggingface.co/datasets/google/fleurs),
  licence CC BY 4.0. Extraits raccourcis.
bruits/* : ESC-50 (K. J. Piczak, https://github.com/karolpiczak/ESC-50), licence CC BY-NC 3.0 :
  usage non commercial seulement.
"""


def best_part(x):
    """Jusqu'à KEEP s de parole : les régions de voix mises bout à bout."""
    regs = data.voiced_regions(x)
    parts, n = [], 0
    for a, b in regs:
        parts.append(x[a:b])
        n += b - a
        if n >= KEEP * data.SR:
            break
    if not parts:
        return None
    return np.concatenate(parts)[: int(KEEP * data.SR)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(data.ROOT, 'dist', 'affinage-donnees.zip'))
    a = ap.parse_args()
    tmp = os.path.join(data.R, 'pack')
    shutil.rmtree(tmp, ignore_errors=True)
    for d in ('modele', 'voix', 'bruits'):
        os.makedirs(os.path.join(tmp, d))
    shutil.copy(os.path.join(data.ROOT, 'core', 'models', 'campplus_voxceleb_lm.onnx'), os.path.join(tmp, 'modele', 'campplus.onnx'))
    srcs = [('libri', p) for p in sorted(glob.glob(os.path.join(data.R, 'libri_test', 'LibriSpeech', 'test-clean', '*', '*', '*.flac')))]
    srcs += [('fleurs', p) for p in sorted(glob.glob(os.path.join(data.R, 'fleurs', 'data', 'fr_fr', 'audio', 'test', '*.wav')))]
    n = 0
    for tag, p in srcs:
        y = best_part(data.load16(p))
        if y is None or len(y) < data.SR:
            continue
        name = f'{tag}-{os.path.splitext(os.path.basename(p))[0]}.flac'
        sf.write(os.path.join(tmp, 'voix', name), y, data.SR, subtype='PCM_16')
        n += 1
    for p in sorted(glob.glob(os.path.join(data.R, 'esc50', '*.wav'))):
        sf.write(os.path.join(tmp, 'bruits', os.path.splitext(os.path.basename(p))[0] + '.flac'), data.load16(p), data.SR, subtype='PCM_16')
    open(os.path.join(tmp, 'LICENCES.txt'), 'w', encoding='utf-8').write(LICENCES)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with zipfile.ZipFile(a.out, 'w', zipfile.ZIP_STORED) as z:
        for root, _, files in os.walk(tmp):
            for f in files:
                full = os.path.join(root, f)
                z.write(full, os.path.relpath(full, tmp))
    print(f'{n} voix, paquet {a.out} : {os.path.getsize(a.out) / 1e6:.0f} Mo')


if __name__ == '__main__':
    main()
