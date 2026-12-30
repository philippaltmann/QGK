import os
import csv
import time

import numpy as np
import torch as th

from sklearn.svm import SVC

from config import *
from data import *
from metrics import *
from kernels import *
from kernels.nqe import nqe_fidelity_loss

def setup(config, pca_features=None):
  """Setup the provided conifg. Returns:
  D=(X_train, X_test, y_train, y_test) and kernel"""
  np.random.seed(config.seed); th.manual_seed(config.seed)
  if config.dataset in ['moons', 'circles']: config.data_kwargs['random_state'] = config.seed
  D = make(eval(config.dataset), **config.data_kwargs)
  if pca_features is not None: D = pca(pca_features, *D)
  K = eval(config.kernel)
  kernel = K(inputs=D[0].size(1), verbose=config.verbose, **config.kernel_kwargs)
  return D, kernel, config


# ------------------------------------------------------------------------------------------------
# Noisy hardware simulation
# ------------------------------------------------------------------------------------------------
SIM_KEYS = ['Simulation/Accuracy', 'Simulation/AccuracyMitigated', 'Simulation/AccuracyFull', 'Simulation/AccuracyFullMitigated',
            'Simulation/AccuracyFullSplit', 'Simulation/Lambda', 'Simulation/Depth', 'Simulation/TwoQubit']


def sim_backend():
  """IBM Heron r2 (156 qubits, CZ), the current IBM processor generation, as fake backend with its noise model."""
  from qiskit_ibm_runtime.fake_provider import FakeFez
  return FakeFez()


def mitigate(K, lam, eta):
  """Depolarising-noise mitigation (Hubregtsen et al., 2022, 'mean' strategy): assuming
  K_noisy = lam * K + (1 - lam) / 2^eta, invert the map with lam estimated from the self-overlaps K(x, x) = 1."""
  return (K - (1 - lam) / 2 ** eta) / lam


def mitigate_split(K, lam_a, lam_b, eta):
  """Per-sample ('split') depolarising-noise mitigation (Hubregtsen et al., 2022): lam_i from each sample's own
  self-overlap, K_ij = (K_noisy_ij - (1 - sqrt(lam_i lam_j)) / 2^eta) / sqrt(lam_i lam_j)."""
  L = np.sqrt(np.outer(lam_a, lam_b))
  return (K - (1 - L) / 2 ** eta) / L


def to_lambda(diag, eta): return np.clip((np.asarray(diag) - 2 ** -eta) / (1 - 2 ** -eta), 1e-3, 1)


def simulate_kernel(kernel, model, X_train, X_test, y_train, y_test, simulate, n_self=20, ideal=None, seed=None, save=None):
  """Noisy evaluation of a trained kernel on the IBM Heron r2 noise model.
  'Simulation/Accuracy': noisy test-vs-train kernel, SVM fit on the noise-free training kernel ('test' protocol);
  '.../AccuracyMitigated': the same after depolarising-noise mitigation (lambda from n_self training self-overlaps).
  protocol='full' additionally estimates the training kernel on the simulator and re-fits the SVM on it
  ('.../AccuracyFull', '.../AccuracyFullMitigated', and the per-sample mitigation '.../AccuracyFullSplit').
  With save=<dir>, the noisy and noise-free kernel matrices, labels and self-overlaps are stored as <dir>/seed<k>.npz."""
  out = {k: np.nan for k in SIM_KEYS}
  protocol = simulate.get('protocol', 'test')
  eta = getattr(kernel, 'eta', None)
  mode = kernel.mode; kernel.mode = 'simulation'
  kernel.backend = sim_backend(); kernel.compile = simulate.get('compile', 'unitary'); kernel.depths = []; kernel.twoq = []
  if hasattr(kernel, '_proj_cache'): kernel._proj_cache = {}  # PQK feature cache (per evaluation)
  try:
    K_test = kernel(X_test, X_train).numpy()
    depths, twoq = list(kernel.depths), list(kernel.twoq)
    out['Simulation/Accuracy'] = accuracy_score(model.predict(K_test), y_test)
    pqk = type(kernel).__name__ == 'PQK'   # projected kernel (classical RBF on measured 1-RDMs): no fidelity diagonal
    diag = diag_test = K_train = None
    if protocol == 'full':
      K_train = kernel(X_train, X_train).numpy()
      full = SVC(kernel='precomputed').fit(K_train, y_train)
      out['Simulation/AccuracyFull'] = accuracy_score(full.predict(K_test), y_test)
      diag = np.diag(K_train)
      if not pqk: diag_test = np.diag(kernel(X_test, X_test).numpy())
    elif not pqk:
      Xs = X_train[:n_self]
      diag = np.diag(kernel(Xs, Xs).numpy())  # one batch (upper triangle of n_self x n_self)
    if not pqk and eta:
      lam = float(to_lambda(diag.mean(), eta))
      out['Simulation/Lambda'] = lam
      out['Simulation/AccuracyMitigated'] = accuracy_score(model.predict(mitigate(K_test, lam, eta)), y_test)
      if protocol == 'full':
        fm = SVC(kernel='precomputed').fit(mitigate(K_train, lam, eta), y_train)
        out['Simulation/AccuracyFullMitigated'] = accuracy_score(fm.predict(mitigate(K_test, lam, eta)), y_test)
        la, lb = to_lambda(diag, eta), to_lambda(diag_test, eta)
        fs = SVC(kernel='precomputed').fit(mitigate_split(K_train, la, la, eta), y_train)
        out['Simulation/AccuracyFullSplit'] = accuracy_score(fs.predict(mitigate_split(K_test, lb, la, eta)), y_test)
    out['Simulation/Depth'] = float(np.mean(depths)); out['Simulation/TwoQubit'] = float(np.mean(twoq))
    if save:
      os.makedirs(save, exist_ok=True)
      arr = lambda x: np.array([]) if x is None else np.asarray(x.numpy() if th.is_tensor(x) else x)
      np.savez_compressed(os.path.join(save, f'seed{seed}.npz'), K_test_noisy=K_test, K_train_noisy=arr(K_train),
        K_train_ideal=arr(ideal[0] if ideal else None), K_test_ideal=arr(ideal[1] if ideal else None),
        diag_train=arr(diag), diag_test=arr(diag_test), y_train=arr(y_train), y_test=arr(y_test), eta=eta or 0,
        backend='FakeFez', opt=kernel.optimization_level, shots=getattr(kernel, 'shots', 0), compile=kernel.compile)
  finally:
    kernel.depths = []; kernel.twoq = []; kernel.mode = mode
  return out


def fit(kernel, D, config, add_loss=False, simulate=None, save=None, callback=None):
  """Fit an SVM on the precomputed kernel and evaluate it; simulate (dict, see simulate_kernel) adds the noisy evaluation."""
  X_train, X_test, y_train, y_test = D
  with th.no_grad():
    if hasattr(kernel, 'predict'):  # MLP baseline
      model = kernel
      metrics = evaluate(model, X_test, y_test)
      if add_loss: metrics['Train/Loss'] = - target_alignment(kernel, X_train, y_train)
    else:
      K_train = kernel(X_train, X_train)
      K_test = kernel(X_test, X_train)
      model = SVC(kernel='precomputed')
      model.fit(K_train, y_train)
      metrics = evaluate(model, K_test, y_test)
      if add_loss: metrics['Train/Loss'] = - target_alignment(kernel, X_train, y_train, K_train)
    if simulate:
      ideal = (K_train, K_test) if not hasattr(kernel, 'predict') else None
      metrics.update(simulate_kernel(kernel, model, X_train, X_test, y_train, y_test, simulate, ideal=ideal, seed=config.seed, save=save))
    else:
      metrics.update({k: np.nan for k in SIM_KEYS})
  if callback is not None: metrics = callback(kernel, D, config, model, metrics)
  return metrics


def pca(dataset_dim, x_train, x_test, y_train, y_test):
    from sklearn.decomposition import PCA
    feature_mean = th.mean(x_train, axis=0)
    scikit_pca = PCA(n_components=dataset_dim)
    x_train = scikit_pca.fit_transform(x_train - feature_mean)
    x_test = scikit_pca.transform(x_test - feature_mean)
    return *[th.tensor(d) for d in [x_train, x_test]], y_train, y_test


def train(kernel, D, config, kta=target_alignment, simulate=None, save=None, callback=None):
  """Pre-train the kernel (KTA; NQE: its fidelity loss; MLP: cross-entropy) and evaluate it every log interval.
  The noisy evaluation (simulate) runs once, after the last epoch."""
  X_train, X_test, y_train, y_test = D
  metrics = {k: [v] for k, v in fit(kernel, D, config, callback=callback).items()}
  if hasattr(kernel, 'predict'): loss = th.nn.CrossEntropyLoss()
  elif config.kernel == 'NQE': loss = nqe_fidelity_loss
  else: loss = lambda K, X, y: -kta(K, X, y)
  last = config.train_kwargs['epochs']
  eval_callback = lambda K, l, s: [metrics[k].append(v) for k, v in fit(
    K, D, config, simulate=simulate if s == last else None, save=save, callback=callback).items()]
  losses = kernel.train(X_train, y_train, loss, callback=eval_callback, **config.train_kwargs)
  numeric = lambda v: all(isinstance(x, (int, float, np.number)) or (th.is_tensor(x) and x.numel() == 1) for x in v)
  # metrics are evaluated every log interval; numeric ones are interpolated to one value per epoch, others (e.g. callback outputs) kept as is
  interpolate = lambda v: np.interp(np.linspace(0, len(v) - 1, config.train_kwargs.get('epochs', 100)), np.arange(len(v)), [float(x) for x in v]).tolist() if len(v) > 1 and numeric(v) else v
  return {'Train/Loss': [l.detach() for l in losses], **{k: interpolate(v) for k, v in metrics.items()}}


def execute(config:dict, seeds:list[int], training:callable, pca_features=None, **kwargs):
  metrics = []; start = time.process_time()
  from tqdm import tqdm
  for seed in tqdm(seeds, desc=f"Executing {config['kernel']} in {config['dataset']}"):
    D, kernel, cfg = setup(Config({**BASE(seed), **config}), pca_features)
    metrics.append(training(kernel, D, cfg, **kwargs))
  metrics = {k: np.array([m[k] for m in metrics]) for k in metrics[0]}
  if not os.path.exists('runs.csv'): 
    with open(r'runs.csv', 'w') as f: csv.writer(f).writerow(['config', 'seeds', 'time'])
  with open(r'runs.csv', 'a') as f: csv.writer(f).writerow([config, seeds, time.process_time()-start])  
  return metrics, kernel, D, cfg
