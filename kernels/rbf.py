import torch as th
from kernels.base import BCK

class RBF(BCK):
  def __init__(self, **kwargs):
    super().__init__(**kwargs)
    # Bandwidth gamma = 1/d of the raw input dimension d, also with the KTA-trained projection (RBF KTA).
    self.gamma = th.tensor(1.0 / self.inputs)
    
  def kernel(self, A: th.tensor, B: th.tensor):
    """Compute the RBF kernel between preprocessed inputs A and B."""
    if not th.is_tensor(A): A = th.tensor(A)
    if not th.is_tensor(B): B = th.tensor(B)
    return th.exp(-self.gamma * th.cdist(A, B) ** 2)


if __name__ == '__main__':
  # Minimal usage example: evaluate the kernel on moons and report the test accuracy.
  from config import *
  from run.train import fit, execute
  metrics, kernel, D, cfg = execute({**MOONS(100), **RBF()}, [42], fit)
  acc = metrics['Test/Accuracy']; print(f"Test accuracy: {acc.reshape(len(acc), -1)[:, -1]}")
