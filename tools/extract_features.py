"""Extract frozen image features for the class-balanced CIFAR-10 subsets used in the paper and cache them as
data/cifar_features/cifar{C}_{key}_{n}.npz (unscaled; data/cifar.py scales them at load time).

Standalone (imports nothing from this repository, whose `kernels/` package would shadow the one of transformers):

    cd tools && uv run --with 'transformers>=4.56' python extract_features.py dinov2b --n 10000   # main results
    cd tools && uv run --with 'transformers>=4.56' python extract_features.py dinov2 dinov2b siglip2 dinov3s --n 1000  # sweep

DINOv3 is gated on Hugging Face (accept the licence and `huggingface-cli login`).
"""
import sys, time, argparse
from pathlib import Path
import numpy as np

MODELS = {  # key: (Hugging Face id, how to read the global embedding)
  'dinov2':  ('facebook/dinov2-small', 'cls'),                       # paper (d=384)
  'dinov2b': ('facebook/dinov2-base', 'cls'),                        # d=768
  'siglip2': ('google/siglip2-base-patch16-224', 'image_features'),  # d=768
  'dinov3s': ('facebook/dinov3-vits16-pretrain-lvd1689m', 'pooler'), # d=384, gated on Hugging Face (accept licence + login)
  'dinov3b': ('facebook/dinov3-vitb16-pretrain-lvd1689m', 'pooler'), # d=768, gated
}
CACHE = Path(__file__).resolve().parent.parent / 'data' / 'cifar_features'


def cifar_subset(n_samples, n_classes):
  """Same subset as data/cifar.py: make_cifar (first n/C images of each class from OpenML CIFAR_10)."""
  from sklearn.datasets import fetch_openml
  X, y = fetch_openml('CIFAR_10', return_X_y=True, as_frame=False)
  idxs = [np.argwhere(y == str(i))[:int(n_samples / n_classes)] for i in range(n_classes)]
  X = np.concatenate([X[idx].squeeze() for idx in idxs], axis=0) / 255
  y = np.concatenate([y[idx].squeeze() for idx in idxs], axis=0).astype(int)
  return X.reshape(-1, 3, 32, 32).astype(np.float32), y


def extract(key, n_samples=1000, n_classes=10, batch_size=64):
  out = CACHE / f'cifar{n_classes}_{key}_{n_samples}.npz'
  if out.exists(): print(f'{key}: cached at {out}'); return True
  import torch
  from transformers import AutoImageProcessor, AutoModel
  name, how = MODELS[key]
  dev = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
  t0 = time.time()
  proc = AutoImageProcessor.from_pretrained(name)
  model = AutoModel.from_pretrained(name).eval().to(dev)
  X, y = cifar_subset(n_samples, n_classes)
  feats = []
  with torch.inference_mode():
    for i in range(0, len(X), batch_size):
      inp = {k: v.to(dev) for k, v in proc(images=torch.from_numpy(X[i:i + batch_size]), return_tensors='pt', do_rescale=False).items()}
      if how == 'image_features':
        f = model.get_image_features(**inp)
        f = getattr(f, 'pooler_output', f)  # newer transformers return an output object
      else:
        o = model(**inp)
        f = o.pooler_output if how == 'pooler' and getattr(o, 'pooler_output', None) is not None else o.last_hidden_state[:, 0]
      feats.append(f.float().cpu())
  F = torch.cat(feats).double().numpy()
  CACHE.mkdir(parents=True, exist_ok=True); np.savez_compressed(out, X=F, y=y)
  print(f'{key}: {F.shape} features in {time.time() - t0:.0f} s -> {out}')
  return True


if __name__ == '__main__':
  ap = argparse.ArgumentParser(); ap.add_argument('models', nargs='+'); ap.add_argument('--n', type=int, default=10000)
  a = ap.parse_args(); failed = []
  for k in a.models:
    try: extract(k, a.n)
    except Exception as e: print(f'{k}: FAILED ({type(e).__name__}: {e})'); failed.append(k)
  sys.exit(1 if failed else 0)
