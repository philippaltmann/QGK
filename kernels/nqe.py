from typing import Optional
import math
import numpy as np
import torch as th
import torch.nn as nn
import torchquantum as tq
import torchquantum.functional as tqf
from torch.optim import Adam, SGD
import torch.nn.functional as F

from kernels.base import BQK


def _to_pm1(y: th.Tensor) -> th.Tensor:
    """Convert labels {0,1} -> {-1,1} if needed."""
    y = y.view(-1)
    vals = set(th.unique(y).detach().cpu().tolist())
    if vals <= {0, 1}: return 2 * y - 1
    return y


class ZZFeatureMap:
    """
    Standalone ZZ feature map matching the paper's central circuit.

    One layer applies:
      H on all qubits
      Rz(g_i) on each qubit
      for each selected pair (i,j):
          CX(i,j) - Rz(phi_ij) on j - CX(i,j)

    Paper-inspired default:
      phi_ij = (pi - g_i) * (pi - g_j)

    For hardware-friendly use, nearest_neighbor=True restricts pairs to (i, i+1).
    """
    def __init__(self, n_qubits: int, layers: int = 1, nearest_neighbor: bool = False):
        self.n_qubits = n_qubits
        self.layers = layers
        self.nearest_neighbor = nearest_neighbor

    def edges(self):
        if self.nearest_neighbor: return [(i, i + 1) for i in range(self.n_qubits - 1)]
        return [(i, j) for i in range(self.n_qubits) for j in range(i + 1, self.n_qubits)]

    def pair_angle(self, g: th.Tensor, i: int, j: int) -> th.Tensor:
        # paper's common ZZ choice
        return (math.pi - g[..., i]) * (math.pi - g[..., j])

    def _rz(self, qdev: tq.QuantumDevice, wires: int, angle: th.Tensor):
        # TorchQuantum expects shape [bsz, 1] for batched params
        if angle.ndim == 0: angle = angle.view(1, 1)
        elif angle.ndim == 1: angle = angle.view(-1, 1)
        tqf.rz(qdev, wires=wires, params=angle)

    def _forward_layer(self, qdev: tq.QuantumDevice, g: th.Tensor):
        for w in range(self.n_qubits):
            tqf.h(qdev, wires=w)
            self._rz(qdev, w, g[..., w])

        for i, j in self.edges():
            phi = self.pair_angle(g, i, j)
            tqf.cnot(qdev, wires=[i, j])
            self._rz(qdev, j, phi)
            tqf.cnot(qdev, wires=[i, j])

    def _inverse_layer(self, qdev: tq.QuantumDevice, g: th.Tensor):
        # reverse order, negate angles
        rev_edges = list(self.edges())[::-1]
        for i, j in rev_edges:
            phi = -self.pair_angle(g, i, j)
            tqf.cnot(qdev, wires=[i, j])
            self._rz(qdev, j, phi)
            tqf.cnot(qdev, wires=[i, j])

        for w in reversed(range(self.n_qubits)):
            self._rz(qdev, w, -g[..., w])
            tqf.h(qdev, wires=w)

    def apply(self, qdev: tq.QuantumDevice, g: th.Tensor, inverse: bool = False):
        for _ in range(self.layers):
            if inverse: self._inverse_layer(qdev, g)
            else: self._forward_layer(qdev, g)


class NQE(BQK):
    """ Neural Quantum Embedding kernel: https://arxiv.org/pdf/2401.04642
      x -> g(x,w) -> ZZFeatureMap -> state
      k(x_i, x_j) = |<psi_i | psi_j>|^2
    """
    def __init__(self, eta: int, inputs: int, layers: int = 1, nearest_neighbor: bool = False, 
                 mode: str = "fidelity", hidden_dims=(12, 12), optimizer: str = "Adam", 
                 lr: float = 1e-3, verbose: bool = False):
        super().__init__(eta=eta, inputs=inputs, mode=mode, verbose=verbose)

        # paper-core choice for kernel embedding:
        # g(x,w) outputs one value per qubit, then phi_ij is derived from g_i, g_j
        self.embedding = ZZFeatureMap(n_qubits=eta,layers=layers,nearest_neighbor=nearest_neighbor)

        fe_dims = [self.inputs, *hidden_dims, eta]
        self.feature_extractor = th.nn.Sequential(*[
            layer for i,o in zip(fe_dims[:-1], fe_dims[1:]) 
          for layer in [th.nn.Linear(i, o, dtype=th.float64), th.nn.ReLU()] # Note, QGK uses th.nn.Sigmoid()
        ][:-1])

        self.optimizer = eval(optimizer)(lr=lr, params=self.feature_extractor.parameters())
        self.F = lambda x: self.feature_extractor(x.to(dtype=th.float64))

    def process(self, data, inverse: bool = False):
        if not th.is_tensor(data): data = th.tensor(data, dtype=th.float64)
        if data.ndim == 1: data = data.unsqueeze(0)
        g = self.F(data).squeeze(0)
        self.embedding.apply(self.device, g, inverse=inverse)

    def evolve(self, data: th.Tensor) -> th.Tensor:
        if not th.is_tensor(data): data = th.tensor(data, dtype=th.float64)
        if data.ndim == 1: data = data.unsqueeze(0)

        qdev = tq.QuantumDevice(n_wires=self.eta, bsz=data.shape[0], record_op=False)
        g = self.F(data)
        self.embedding.apply(qdev, g, inverse=False)
        return qdev.get_states_1d()


def nqe_fidelity_loss(kernel: NQE, X: th.Tensor, y: th.Tensor, one_hot:bool = True, pair_batch: Optional[int] = None) -> th.Tensor:
    """ Paper Eq. (3): mean ( |<x_i(w)|x_j(w)>|^2 - 0.5*(1 + y_i*y_j) )^2 """
    y = _to_pm1(y).to(dtype=th.float64)
    n = X.shape[0]
    m = n if pair_batch is None else min(pair_batch, n)

    idx_i = th.randint(0, n, (m,), device=X.device)
    idx_j = th.randint(0, n, (m,), device=X.device)

    Xa, Xb = X[idx_i], X[idx_j]
    ya, yb = y[idx_i], y[idx_j]

    psi_a = kernel.evolve(Xa)
    psi_b = kernel.evolve(Xb)

    fid = th.abs(th.sum(psi_a * psi_b.conj(), dim=1)) ** 2
    if one_hot: target = (ya == yb).to(fid.dtype)
    else: target = 0.5 * (1.0 + ya * yb)  # 1 if same class, 0 if different class

    return th.mean((fid - target) ** 2)


def class_simplex_codes(num_classes: int, dtype=th.float64, device=None):
    # Regular simplex in R^(C-1), normalized so same-class dot=1
    I = th.eye(num_classes, dtype=dtype, device=device)
    ones = th.ones((num_classes, num_classes), dtype=dtype, device=device) / num_classes
    C = I - ones
    C = F.normalize(C, dim=1)
    return C[:, :-1] if num_classes > 1 else C

def nqe_multiclass_loss(kernel, X, y, pair_batch=64, target="simplex"):
    n = X.shape[0]
    idx_i = th.randint(0, n, (pair_batch,), device=X.device)
    idx_j = th.randint(0, n, (pair_batch,), device=X.device)

    Xa, Xb = X[idx_i], X[idx_j]
    ya, yb = y[idx_i], y[idx_j]

    psi_a = kernel.evolve(Xa)
    psi_b = kernel.evolve(Xb)
    fid = th.abs(th.sum(psi_a * psi_b.conj(), dim=1)) ** 2

    if target == "onehot":
        t = (ya == yb).to(fid.dtype)

    elif target == "simplex":
        num_classes = int(y.max().item()) + 1
        codes = class_simplex_codes(num_classes, dtype=fid.dtype, device=X.device)
        ca = codes[ya]
        cb = codes[yb]
        t = 0.5 * (1.0 + th.sum(ca * cb, dim=1))

    else:
        raise ValueError("target must be 'onehot' or 'simplex'")

    return th.mean((fid - t) ** 2)