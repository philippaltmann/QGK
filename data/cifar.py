"""CIFAR-10 for the paper: frozen pretrained image features of a class-balanced subset.

The features are extracted once with tools/extract_features.py (Hugging Face transformers) and cached as
data/cifar_features/cifar10_<model>_<n>.npz (unscaled). A smaller subset is the first n/C images per class of a larger
cached one, so it is taken from the larger cache.
"""
from pathlib import Path
import numpy as np
from sklearn.datasets import fetch_openml

CACHE = Path(__file__).resolve().parent / 'cifar_features'


def make_cifar(n_samples, n_classes=10):
  """Raw CIFAR-10 pixels in [0,1] of a class-balanced subset (first n/C images of each class, OpenML CIFAR_10)."""
  X, y = fetch_openml("CIFAR_10", return_X_y=True, as_frame=False)
  idxs = [np.argwhere(y == str(i))[:int(n_samples / n_classes)] for i in range(n_classes)]
  X = np.concatenate([X[idx].squeeze() for idx in idxs], axis=0) / 255
  y = np.concatenate([y[idx].squeeze() for idx in idxs], axis=0).astype(int)
  return X, y


def load_features(n_samples, n_classes=10, model='dinov2b'):
  """Cached frozen features (unscaled) for the class-balanced subset of n_samples images."""
  exact = CACHE / f"cifar{n_classes}_{model}_{n_samples}.npz"
  if exact.exists():
    with np.load(exact) as f: return f["X"], f["y"]
  for f in sorted(CACHE.glob(f"cifar{n_classes}_{model}_*.npz"), key=lambda f: int(f.stem.split('_')[-1])):
    if int(f.stem.split('_')[-1]) > n_samples:
      with np.load(f) as c: X, y = c["X"], c["y"]
      idx = np.concatenate([np.flatnonzero(y == c)[:n_samples // n_classes] for c in range(n_classes)])
      return X[idx], y[idx]
  raise FileNotFoundError(f"No cached {model} features for n={n_samples}: run "
                          f"`cd tools && uv run --with 'transformers>=4.56' python extract_features.py {model} --n {n_samples}`")


def make_cifar_features(n_samples, n_classes=10, model='dinov2b', scale=True):
  """Frozen pretrained features (default: DINOv2 ViT-B/14 CLS token, d=768) of a class-balanced CIFAR-10 subset.
  With scale=True, each feature is min-max scaled to [0,1] (label-free), the input range of all other benchmarks."""
  X, y = load_features(n_samples, n_classes, model)
  if scale:
    from sklearn.preprocessing import MinMaxScaler
    X = MinMaxScaler().fit_transform(X)
  return X, y
