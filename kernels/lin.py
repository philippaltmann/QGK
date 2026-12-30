import torch as th
from kernels.base import BCK

class Linear(BCK):
  def __init__(self, **kwargs):
    super().__init__(**kwargs)
    
  def kernel(self, A: th.tensor, B: th.tensor):
    """Compute the linear kernel between preprocessed inputs A and B."""
    return th.mm(A, B.T)


if __name__ == '__main__':
  # Minimal usage example: evaluate the kernel on moons and report the test accuracy.
  from config import *
  from run.train import fit, execute
  metrics, kernel, D, cfg = execute({**MOONS(100), **LIN()}, [42], fit)
  acc = metrics['Test/Accuracy']; print(f"Test accuracy: {acc.reshape(len(acc), -1)[:, -1]}")
