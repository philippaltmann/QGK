from typing import Optional
import numpy as np
import torch as th
import torchquantum as tq
import torchquantum.functional as tqf

from math import sqrt 
from scipy.special import factorial

import time


class VGG(tq.QuantumModule):
  """Adapted from torchquantum.operator OpHamilExpMatrix"""

  def __init__(self, eta:int, groups:Optional[int]=None, projection:int=1, 
               comp_method:str='bmm', fast_exp:bool=True, verbose:bool=False) -> None:
    """Variational Generator Group, merging available generators for eta qubits into groups Args: 
        eta (int): number of qubits
        groups (int): number of groups
        projection (int): projection width for merging generators in [0,eta] (comparable to stride),
        projection (int): projection width for merging generators in [1,2eta] (comparable to stride),
        # projection (str): projection method for merging generators ['wide' | 'narrow']
        comp_method (str): computation method for matrix multiplication ['bmm' | 'einsum']
        fast_exp (bool):  use fast matrix exponential computation (i.e., e^∑-i*h_i*p_i over ∏e^-i*h_i*p_i) (default: True)"""
    super().__init__(); start = time.time()
    self.fast_exp = fast_exp
    self.comp_method = comp_method

    # Determine dimension of the Hilbert space for eta qubits and number of generators
    self.eta = eta; _H = 2 ** self.eta; self.generators = _H ** 2 - 1
    g = lambda n: g(n-1) * 2 + (n%2!=0) * 2 - 1 if n > 1 else 1
    groups = groups or int(self.generators / g(eta))
    assert groups <= self.generators, f"{groups} > {self.generators}"; self.groups = groups

    assert 0 <= projection <= eta, f" 0 <= {projection} <= {eta}"
    Gamma = self.generators // groups
    stride = projection / eta * groups
    perm = [int(group + stride * index) for group in range(groups) for index in range(Gamma)]
    if len(set(perm)) / self.generators < 1 or Gamma == 1: 
      stride = max(1, float(2 ** np.floor(np.log2(max(1,stride)))))
      perm = [int(k * stride) % self.generators for k in range(self.generators)]
    assert len(set(perm)) / self.generators == 1
    self.perm = lambda idx: [idx[i] for i in perm]

    # Build Hamiltonian Matrix H and init input parameter sigma
    self.sigma = th.ones(self.groups) # Input Data / Context 
    self.H = self.build_groups()

    if verbose: print(f"Merged {self.generators} generators into {self.groups} groups for {self.eta} qubits in {time.time()-start}s")


  def build_groups(self):
    """Build the VGGs from the generators. """
    h = 2 ** self.eta  # Dimension of the Hilber space
    H = th.zeros(1, self.groups, h, h, dtype=th.complex128) 
    
    # Construct the set of generators for the VGGs
    norm = lambda i: sqrt(2/(i*(i+1)))
    G = [
      *[[((i,j),(j,i)), (1+0j, 1+0j)] for i in range(h - 1) for j in range(i + 1, h)],
      *[[((i,j),(j,i)), (0-1j, 0+1j)] for i in range(h - 1) for j in range(i + 1, h)],
      *[[2*((*(range(i+1)),),), (*(i)*(norm(i),), *[-i*norm(i)])] for i in range(1, h)]
    ]

    off_diagonal = int((4**self.eta - h)/2); Gamma = self.generators // self.groups
    idx = [x for i in range(off_diagonal) for x in [i, i+off_diagonal]] # Alternate off diagonal generators 
    [idx.insert((i+1) * h + i, d) for i,d in enumerate(range(2*off_diagonal, self.generators))] # Then insert diagonal
    idx = self.perm(idx)  # Then apply stride permutatio  ([0;\eta])



    # Merge the generators into groups and assert that the generated H is hermitian 
    for group in range(self.groups):
      for item in range(Gamma):
        i = idx[group * Gamma + item]
        H[0][group][G[i][0]] += th.tensor(G[i][1], dtype=th.complex128)

    assert all([th.allclose(h, th.conj_physical(h.T)) for h in H[0]]) 
    return H


  @property
  def phi(self): return self.sigma.view(*self.sigma.shape,1,1)


  @property
  def exponent_matrix(self): 
    matrix = self.H * -1j * self.phi
    if self.fast_exp: return matrix.sum(dim=1)
    return matrix
  

  @property 
  def matrix(self): return th.matrix_exp(self.exponent_matrix)
  

  def forward(self, qdev, wires, inverse=False):
    """Forward the OpHamilExp module. Args:
      qdev: The QuantumDevice.
      wires: The wires. """
    if self.fast_exp: 
      tqf.qubitunitaryfast(qdev, wires, params=self.matrix.to(qdev.device), 
                           inverse=inverse, comp_method=self.comp_method)
    else: 
      import warnings
      warnings.warn("Using less efficient product execution ∏e^-i*h_i*p_i) rather than default e^∑-i*h_i*p_i.")
      [tqf.qubitunitaryfast(qdev, wires, params=matrix.to(qdev.device), 
                            inverse=inverse, comp_method=self.comp_method) 
      for matrix in (self.matrix.swapaxes(0,1).flip(dims=(0,)) if inverse else self.matrix.swapaxes(0,1) )]
