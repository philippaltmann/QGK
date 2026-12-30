# Computes expressbility of circuits
# inspired by: https://arxiv.org/abs/1905.10876, and https://github.com/vbelis/triple_e
# Generalized to Spectral Concentration (KL divergence on the normalized eigenvalue spectrum) 
# for comparability to classical kernels 
from typing import Callable


import torch as th


def normalize_kernel(K, eps=1e-12):
    """
    Normalize a kernel matrix to unit diagonal when possible.
    This makes pairwise values more comparable across kernels.
    """
    diag = th.diag(K).clamp(min=eps)
    scale = th.sqrt(diag[:, None] * diag[None, :])
    return K / scale


def offdiag_values(K):
    n = K.shape[0]
    mask = ~th.eye(n, dtype=th.bool, device=K.device)
    return K[mask]


def offdiag_variance(K, normalize=True, eps=1e-12):
    """
    Pairwise kernel-value variance over off-diagonal entries.

    Low values indicate empirical concentration of pairwise similarities.
    This is closer to quantum-kernel concentration diagnostics than
    eigenvalue KL alone.
    """
    if normalize:
        K = normalize_kernel(K, eps=eps)

    vals = offdiag_values(K)
    return vals.var(unbiased=False)


def offdiag_mean(K, normalize=True, eps=1e-12):
    if normalize:
        K = normalize_kernel(K, eps=eps)
    return offdiag_values(K).mean()


def class_conditional_gap(K, y, normalize=True, eps=1e-12):
    """
    Difference between average within-class and between-class similarity.

    This measures task-relevant kernel separation.
    """
    if normalize:
        K = normalize_kernel(K, eps=eps)

    y = y.to(K.device)
    n = K.shape[0]
    offdiag = ~th.eye(n, dtype=th.bool, device=K.device)

    same = (y[:, None] == y[None, :]) & offdiag
    diff = (y[:, None] != y[None, :]) & offdiag

    if same.sum() == 0 or diff.sum() == 0:
        return th.tensor(float("nan"), dtype=K.dtype, device=K.device)

    return K[same].mean() - K[diff].mean()


def kernel_target_alignment(K, y, eps=1e-12):
    """
    KTA with label kernel Y_ij = 1 if same class, -1 otherwise.
    """
    y = y.to(K.device)
    Y = th.where(y[:, None] == y[None, :], 1.0, -1.0).to(dtype=K.dtype, device=K.device)
    return th.sum(K * Y) / ((th.linalg.norm(K) * th.linalg.norm(Y)) + eps)


def spectral_kl_to_uniform(K, epstol=1e-18):
    """
    Current spectral concentration diagnostic:
    KL divergence between normalized eigenvalue spectrum and uniform spectrum.
    """
    eigvals = th.linalg.eigvalsh(K)
    eigvals = eigvals.clamp(min=0)
    spectrum = eigvals / (eigvals.sum() + epstol)

    ref = th.ones_like(spectrum) / len(spectrum)
    valid = spectrum > epstol
    return th.sum(spectrum[valid] * th.log(spectrum[valid] / (ref[valid] + epstol)))


def effective_rank(K, seed=None, epstol=1e-18):
    """
    Entropy effective rank of the normalized kernel eigenspectrum.
    Higher values indicate broader spectrum utilization.
    """
    eigvals = th.linalg.eigvalsh(K).clamp(min=0)
    spectrum = eigvals / (eigvals.sum() + epstol)
    valid = spectrum > epstol
    entropy = -th.sum(spectrum[valid] * th.log(spectrum[valid]))
    return th.exp(entropy)


def normalized_effective_rank(K, epstol=1e-18):
    """
    Effective rank normalized by number of samples.
    Range roughly [1/n, 1].
    """
    return effective_rank(K, epstol=epstol) / K.shape[0]


def identity_kernel_distance(K, normalize=True, eps=1e-12):
    """
    Distance from the identity kernel.

    Reviewer concern addressed:
    If the kernel eigenspectrum becomes uniform, the kernel may be approaching
    the identity matrix. This metric tests that directly.

    Returns:
        0      -> exact identity kernel, i.e. complete identity collapse
        larger -> more nontrivial off-diagonal kernel structure
    """
    if normalize:
        K = normalize_kernel(K, eps=eps)

    n = K.shape[0]
    I = th.eye(n, dtype=K.dtype, device=K.device)
    return th.linalg.norm(K - I, ord="fro") / (th.sqrt(th.tensor(n, dtype=K.dtype, device=K.device)) + eps)

def offdiag_frobenius_mass(K, normalize=True, eps=1e-12):
    """
    Root-mean-square off-diagonal kernel mass.

    0      -> identity kernel
    larger -> nontrivial off-diagonal similarities remain

    This directly detects the identity-kernel collapse described by the reviewer.
    """
    if normalize:
        K = normalize_kernel(K, eps=eps)

    n = K.shape[0]
    mask = ~th.eye(n, dtype=th.bool, device=K.device)
    vals = K[mask]
    return th.sqrt(th.mean(vals ** 2) + eps)

def kernel_expressibility(kernel: Callable, metric=Callable, inputs=None, bounds=(0, 1), seed=None,
    n_shots: int = 100, return_histogram=False, epochs=0):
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
      losses.append(-offdiag_frobenius_mass(kernel(A, A)))
      losses[-1].backward()
      kernel.optimizer.step()

    with th.no_grad(): K = kernel(A, A)

    return metric(K)


def normalized_eigenvalue_spectrum(K, epstol=1e-18, return_histogram=False):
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



if __name__ == '__main__':
    from kernels import QGK, QEK, HEE, PQK, RBF, Linear
    import matplotlib.pyplot as plt
    from metrics.styles import *


    plt.figure(figsize=(4, 3))
    metric = spectral_kl_to_uniform

    etas = range(1, 7) ; seed = 42; G = lambda n: ( 2**n )**2 - 1; q = lambda n: n**2

    results = [kernel_expressibility(Linear(inputs=G(eta)), metric=metric, seed=seed) for eta in etas]
    plt.plot(etas, results, label=f"Linear",color=orange, **pltargs)

    results = [kernel_expressibility(RBF(inputs=G(eta)), metric=metric, seed=seed) for eta in etas]
    plt.plot(etas, results, label=f"RBF",color=yellow, **pltargs)

    results = [None, *[kernel_expressibility(PQK(eta, eta-1), metric=metric, seed=seed) for eta in etas[1:]]]
    plt.plot(etas, results, label='PQK$^*$', color=darkgreen, **pltargs)

    results = [None, *[kernel_expressibility(HEE(eta, eta, optimizer='Adam'), metric=metric, seed=seed) for eta in etas[1:]]]
    plt.plot(etas, results, label='HEE$^*$', color=green, **pltargs)

    results = [None, *[kernel_expressibility(QEK(eta, q(eta)), metric=metric, seed=seed) for eta in etas[1:]]] 
    plt.plot(etas, results, label='QEK$^*$', color=red, **pltargs)

    results = [kernel_expressibility(QGK(eta, G(eta), G(eta), optimizer='Adam'), metric=metric, seed=seed) for eta in etas]
    plt.plot(etas, results, label=f"QGK (ours)",color=blue, **pltargs)


    results = [kernel_expressibility(QGK(eta, G(eta), G(eta), optimizer='Adam'), epochs=10, metric=metric, seed=seed) for eta in etas]
    plt.plot(etas, results, label=f"QGK trained (ours)",color=dark_blue, **pltargs)

    results = [kernel_expressibility(QGK(eta, G(eta), G(eta)), metric=metric, seed=seed) for eta in etas]
    plt.plot(etas, results, label=f"QGK Static",color=light_blue, **pltargs)

    plt.ylabel('← Spectral Concentration')
    plt.xlabel('Number of inputs (Number of qubits $\eta$)')  # ($4^\eta-1$)
    plt.xticks(range(1, len(etas)+1), [f'{G(eta)}({eta})' for eta in etas])
    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles[::-1], labels[::-1], loc='lower left')
    plt.tight_layout()
    plt.savefig(f"plots/analysis/3-spectral_kl_to_uniform.pdf")


