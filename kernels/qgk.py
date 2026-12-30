from typing import Optional
import numpy as np
import torch as th
from torch.optim import Adam, SGD

import torchquantum as tq
import torchquantum.functional as tqf
from kernels.vgg import VGG
from kernels.base import BQK

class QGK(BQK):

  def __init__(self, eta:int, inputs:int, groups:Optional[int]=None, projection:int=1,
               mode='fidelity', hidden_dims:list[int]=[], optimizer:Optional[str]=None,
               verbose:bool=False) -> None:
    """Quantum Generator Kernel Args:  
        eta (int): number of qubits
        mode (str): projector | fidelity | simulation (mode of kernel computation)
          fidelity supports batched execution and is executed using einsum
          projector is executed using bmm and might be slower for batched inputs
        inputs (int): input dimension (sigma), defaults to 1/2 of the available groups
        groups (int): number of groups, defaults to inputs
        projection (int): projection width for merging generators in [1,2eta] (comparable to stride),
        hidden_dims (list): hidden dimensions for feature extractor, defaults to [], i.e. no feature extractor
        optimizer (str): optimizer for training [Adam, SGD, None], defaults to None
        verbose (bool): print training progress, defaults to True"""
    
    super().__init__(eta, inputs, mode=mode, verbose=verbose)
    if groups is None and optimizer is None: groups = inputs

    comp_method = 'bmm' if mode == 'projector' else 'einsum'
    self.vgg = VGG(eta, groups=groups, projection=projection, comp_method=comp_method, verbose=verbose)
    bias = True
    fe_dims = [self.inputs, *hidden_dims, self.vgg.groups]

    self.feature_extractor = th.nn.Sequential(*[
        layer for i,o in zip(fe_dims[:-1], fe_dims[1:]) 
      for layer in [th.nn.Linear(i, o, bias, dtype=th.float64), th.nn.Sigmoid()]
    ][:-1]) if optimizer else None

    lr = min(0.1, 10**(-(eta - 1)))
    self.optimizer = eval(optimizer)(lr=lr, params=self.feature_extractor.parameters()) if optimizer else None
    if self.inputs != self.vgg.groups: assert self.optimizer is not None, "Optimizer required for feature extractor"
    self.F = lambda x: self.feature_extractor(x) if optimizer else x


  def process(self, data, inverse=False):
    if not inverse: [self.device.h(i) for i in range(self.eta)]
    self.vgg.sigma = self.F(data if th.is_tensor(data) else th.tensor(data))
    self.vgg(self.device, range(self.eta), inverse=inverse)
    if inverse: [self.device.h(i) for i in range(self.eta)]


  def evolve(self, data):
    """Init device and evolve the data, supporting batched execution in fidelity mode"""
    qc = tq.QuantumDevice(self.eta, bsz=data.shape[0])
    self.vgg.sigma = self.F(data if th.is_tensor(data) else th.tensor(data))
    [tqf.h(qc, i) for i in range(self.eta)]
    self.vgg(qc, range(self.eta))
    return qc.get_states_1d()
  

# Kernel-target alignment (binary labels in {0,1}, multiclass same-class indicator) is defined
# in metrics.target_alignment; the variants below are kept for optional ablations of the objective.

# # cta
def cta(kernel, X, Y, K=None, eps=1e-12):
    """ Centered kernel-target alignment for binary or multiclass labels. """
    if K is None: K = kernel(X, X)
    Y = th.unique(Y, return_inverse=True)[1].view(-1)

    # One-hot label representation: shape (n_samples, n_classes)
    Y_onehot = th.nn.functional.one_hot(Y, num_classes=th.unique(Y).numel()).to(dtype=K.dtype, device=K.device)

    # Multiclass double-centererd label Gram matrix and kernel
    centered = lambda K: K - K.mean(dim=1, keepdim=True) - K.mean(dim=0, keepdim=True) + K.mean()
    Tc = centered(Y_onehot @ Y_onehot.T); Kc = centered(K)
    return th.sum(Kc * Tc) / th.sqrt(th.sum(Kc.square()) * th.sum(Tc.square())).clamp_min(eps)

def odka(kernel, X, Y, K=None, eps=1e-12):
    if K is None: K = kernel(X, X)

    y = Y.view(-1, 1)
    T = (y == y.T).to(dtype=K.dtype, device=K.device)

    mask = ~th.eye(K.shape[0], dtype=th.bool, device=K.device)

    K_values = K[mask]
    T_values = T[mask]

    numerator = th.sum(K_values * T_values)
    denominator = th.sqrt(
        th.sum(K_values.square())
        * th.sum(T_values.square())
    )

    return numerator / denominator.clamp_min(eps)

if __name__ == '__main__':
  # Minimal usage example: train QGK on moons and report the final test accuracy.
  from config import *
  from run.train import train, execute
  metrics, kernel, D, cfg = execute({**MOONS(100), **QGK(2, 20)}, [42], train)
  print(f"Final Accuracy: {metrics['Test/Accuracy'][:,-1]}")
