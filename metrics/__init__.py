import numpy as np
import torch as th
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error
import scipy
from typing import Callable



def target_matrix(Y):
    """Ideal target kernel T for kernel-target alignment: T = y y^T with the binary labels y in {0,1}
    (similarity within the positive class), and the same-class indicator T_ij = 1[y_i = y_j] for more classes."""
    classes = th.unique(Y)
    if len(classes) > 2:
      y = Y.view(-1, 1)
      return (y == y.T).float()
    y = th.where(Y == classes.max(), 1.0, 0.0).float()
    return th.outer(y, y)


def target_alignment(kernel, X, Y, K=None):
    """Kernel-target alignment A(K,T) = <K,T>_F / (||K||_F ||T||_F)."""
    if K is None: K = kernel(X, X)
    T = target_matrix(Y).to(dtype=K.dtype, device=K.device)
    inner_product = th.sum(K * T)
    norm = th.sqrt(th.sum(K * K) * th.sum(T * T))
    return inner_product / norm

class TrainableSVC(th.nn.Module):
    def __init__(self, n_samples, n_classes):
        super().__init__()
        self.W = th.nn.Parameter(th.randn(n_samples, n_classes) * 0.01)
        self.b = th.nn.Parameter(th.zeros(n_classes))

    def forward(self, K):
        return K @ self.W + self.b  # logits: (n_samples, n_classes)
    
    def fit(self, K, Y, optimizer=None, epochs=100):
        optimizer = optimizer or th.optim.Adam(self.parameters(), lr=0.01)
        for _ in range(epochs):
            loss = th.nn.functional.cross_entropy(self.forward(K), Y)
            loss.backward(); optimizer.step(); optimizer.zero_grad()
        return loss.item()

def cross_entropy(kernel, X, Y):
    """
    kernel_fn: a differentiable function returning K(X): (n, n)
    X: input data
    Y: class labels (LongTensor, shape: (n,))
    """
    n_classes = Y.max().item() + 1
    K = kernel(X)
    model = TrainableSVC(K.size(0), n_classes)
    model.fit(K.detach(), Y)
    loss = th.nn.functional.cross_entropy(model(K), Y)
    accuracy = accuracy_score(Y, model(K).argmax(dim=1))
    return loss


evaluate = lambda model, X, y: { f'Test/{key}': metric(X, y) 
  for key, metric in {
    'Accuracy': lambda X,y: accuracy_score(model.predict(X), y),
    'L1': lambda X,y: mean_absolute_error(model.predict(X), y),
    'L2': lambda X,y: mean_squared_error(model.predict(X), y),
    # **({'KTA': lambda X,y: target_alignment(model.kernel, X, y)} if hasattr(model, 'kernel') and callable(model.kernel) else {}),
  }.items()
}


def CI(data, confidence=0.95):
  """Student-t interval over seeds (axis 0) per step, clipped to [0, 1] for plotting."""
  return range(data.shape[1]), *np.clip(scipy.stats.t.interval(
     confidence=confidence, 
     df=data.shape[0] - 1,
     loc=np.mean(data, axis=0), 
     scale=scipy.stats.sem(data, axis=0)
  ),0,1)


def entanglement(kernel, bounds=(0,1), seed=None, n_shots:int=100):
    """Computes Meyer Wallach entanglement capability for a kernel. Args:
        kernel: A function that takes a batch of states and returns a fidelity tensor [A, B] -> [F]
        bounds: Range to sample kernel input from
        seed: Random seed for reproducibility.
        n_shots: How many fidelity samples to generate.
        n_bins: Number of equal-width bins.
        return_histogram: If `True`, additionally returns a tuple
            `(p_haar, p_circuit)`containing the normalized histogram data of the fidelity
            distributions.
    Returns: The expressiblity of the circuit. """
    if seed is not None: th.manual_seed(seed)
    dim = getattr(kernel, "inputs", None)
    # Generate random inputs and evlolve states
    data = (max(bounds) - min(bounds)) * th.rand(n_shots, dim, dtype=th.float64) + min(bounds)


    # Evolve in chunks to bound memory for large eta (identical result; data drawn once above)
    chunk = max(1, int(2**24 // (getattr(kernel, 'inputs', 1) * 4**kernel.eta)))
    with th.no_grad(): states = th.cat([kernel.evolve(d) for d in th.split(data, chunk)])
    
    # Alternating masks for partial entanglement
    masked = lambda k, x, y: states[:, x == th.arange(2**kernel.eta) // 2**k % 2][:, y]
    
    # Compute the wedge distance over all 2^(eta-1) amplitudes of the two branches
    i, j = np.triu_indices(2 ** (kernel.eta - 1), k=1)
    wedges = lambda k: masked(k,0,i) * masked(k,1,j) - masked(k,0,j) * masked(k,1,i)
    
    entanglement = sum([th.sum(th.abs(wedges(k)) ** 2) for k in range(kernel.eta)])

    return 4 / kernel.eta * entanglement / n_shots


"""Versions:
- AB / A 
- float / 
"""

def kernel_expressibility(kernel: Callable, inputs=None, bounds=(0, 1), seed=None,
    n_shots: int = 100, return_histogram=False, epstol=1e-18, epochs=0):
    """
    Estimates kernel expressibility via either histogram of kernel values
    or KL divergence on the normalized eigenvalue spectrum.

    Args:
        kernel: Function taking (A, B) and returning similarity matrix.
        inputs: Dimensionality of synthetic input.
        bounds: Sampling range for synthetic input.
        seed: Optional seed for reproducibility.
        n_shots: Number of synthetic input points.
        return_histogram: Whether to return histogram data.
        epstol: Epsilon to avoid log(0).
    Returns:
        KL divergence (either histogram-based or eigenvalue-based),
        and optionally histogram or spectrum data.
    """
    if seed is not None:
        th.manual_seed(seed)

    dim = inputs or getattr(kernel, "inputs", None)
    if dim is None: raise ValueError("Input dimension must be provided.")

    A = (max(bounds) - min(bounds)) * th.rand(n_shots, dim, dtype=th.float64) + min(bounds)

    losses = []
    # from kernel.train
    for _ in range(epochs):
      kernel.optimizer.zero_grad()

      # Compute normalized eigenvalue spectrum
      eigvals = th.linalg.eigvalsh(kernel(A, A))
      eigvals = eigvals.clamp(min=0)  # remove tiny negative values
      spectrum = eigvals / eigvals.sum()

      # Uniform reference distribution
      ref = th.ones_like(spectrum) / len(spectrum)

      # KL divergence
      valid = spectrum > epstol
      D_kl = th.sum(spectrum[valid] * th.log(spectrum[valid] / (ref[valid] + epstol)))
      losses.append(D_kl)

      losses[-1].backward()
      kernel.optimizer.step()


    with th.no_grad(): K = kernel(A, A)

    # Compute normalized eigenvalue spectrum
    eigvals = th.linalg.eigvalsh(K)
    eigvals = eigvals.clamp(min=0)  # remove tiny negative values
    spectrum = eigvals / eigvals.sum()

    # Uniform reference distribution
    ref = th.ones_like(spectrum) / len(spectrum)

    # KL divergence
    valid = spectrum > epstol
    D_kl = th.sum(spectrum[valid] * th.log(spectrum[valid] / (ref[valid] + epstol)))

    return (D_kl, (ref, spectrum)) if return_histogram else D_kl

