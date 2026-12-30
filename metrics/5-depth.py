"""Compiled kernel circuits (appendix parameter table): mean depth and number of two-qubit gates of the kernel circuit
U(b)^dagger U(a) (incl. state preparation and measurement) over n random input pairs, transpiled to IBM Heron r2
(FakeFez) with optimisation level 3, compiled as defined ('unitary') and as state preparations ('state').
Usage: uv run python metrics/5-depth.py"""
from kernels import *
import numpy as np; import torch as th
from qiskit_ibm_runtime.fake_provider import FakeFez

n = 8
np.random.seed(42); th.manual_seed(42)

def kernels(eta, d, static_eta, hee_d_layers, pca):
  return {
    'QGK (ours)': dict(cls=QGK, eta=eta, inputs=d, optimizer='Adam'),
    'QGK Static': dict(cls=QGK, eta=static_eta, inputs=d),
    'QEK':        dict(cls=QEK, eta=eta, inputs=d, reupload=1, optimizer='Adam'),
    'QEK-N':      dict(cls=QEK, eta=eta, inputs=d, reupload=0, optimizer='Adam'),
    'HEE':        dict(cls=HEE, eta=eta, inputs=pca, layers=2),
    'HEE-D':      dict(cls=HEE, eta=eta, inputs=pca, layers=hee_d_layers),
    'NQE':        dict(cls=NQE, eta=eta, inputs=d, hidden_dims=[]),
    'PQK':        dict(cls=PQK, eta=eta + 1, inputs=pca),
  }

config = {
  'moons / circles': kernels(eta=2, d=2, static_eta=2, hee_d_layers=3, pca=2),
  'bank':            kernels(eta=2, d=16, static_eta=3, hee_d_layers=3, pca=2),
  'MNIST':           kernels(eta=4, d=784, static_eta=5, hee_d_layers=166, pca=4),
  'CIFAR10 (DINOv2-B)':kernels(eta=4, d=768, static_eta=5, hee_d_layers=166, pca=4),
}

if __name__ == '__main__':
  backend = FakeFez()
  for ds, cfg in config.items():
    print(f"== {ds}")
    for name, kw in cfg.items():
      kw = dict(kw); cls = kw.pop('cls'); row = []
      for compile in ['unitary', 'state']:
        if compile == 'state' and name == 'PQK': row += ['-', '-']; continue  # PQK measures its own circuit
        kernel = cls(mode='simulation', **kw)
        kernel.backend = backend; kernel.compile = compile
        a = th.rand(n, kw['inputs'], dtype=th.float64); b = th.rand(n, kw['inputs'], dtype=th.float64)
        depth = int(np.mean(kernel.kernel(a, b, dry_run=True))); twoq = int(np.mean(kernel.twoq)) if kernel.twoq else 0
        row += [depth, twoq]
      print(f"{name:12s} unitary: depth={row[0]!s:>7} 2q={row[1]!s:>6}   state: depth={row[2]!s:>5} 2q={row[3]!s:>4}")
