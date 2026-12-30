"""Method registry and runner shared by all experiment scripts in run/.

Every script builds its methods with `methods(...)` and runs them with `run_all(...)`. Methods can be selected on the
command line (exact label, else prefix match):

    uv run python run/1-moons.py                        # all methods
    uv run python run/1-moons.py "QGK (ours)" "RBF KTA"  # selected methods
    uv run python run/1-moons.py --list                 # available labels

Each method runs seed by seed. After every seed, <path>/<dataset>/<label>.json is rewritten with all seeds so far,
the trained kernel is saved to <path>/<dataset>/checkpoints/<label>/seed<k>.pt and, for noisy runs, the noisy and
noise-free kernel matrices to <path>/<dataset>/noisy_kernels/<label>/seed<k>.npz. A run that already holds k seeds
continues with seed k, so an interrupted script resumes where it stopped.
"""
import os, sys, json, time, datetime
import numpy as np
import torch as th
from config import *
from run.train import execute, train, fit
from run.plot import write, LOGS
from metrics.styles import *

SEEDS = list(range(8))  # eight random seeds (data split, sampling and initialisation)
STEPS = 100             # KTA / training epochs (full batch, Adam)


def methods(eta, d, g, classes, pca=None, qgk_static_eta=None, hee_d_layers=3, mlp_hidden=True, simulate=None):
  """Methods for a benchmark with eta qubits, input dimension d, g VGGs and `classes` classes.
  pca:             number of PCA features for HEE / HEE-D / PQK (None if d already equals eta)
  qgk_static_eta:  qubits of QGK Static, which uses the raw inputs as VGG coefficients (needs 4^eta - 1 >= d)
  hee_d_layers:    rotation layers of the deeper HEE-D ablation
  mlp_hidden:      MLP with one hidden layer of width g (False: multinomial logistic regression)
  simulate:        noisy evaluation of the quantum kernels, {'protocol': 'test' | 'full', 'compile': 'unitary' | 'state'};
                   the classical methods are evaluated noise-free on the same data as a reference"""
  lr = 10 ** -(eta - 1)
  sim = {'simulate': simulate} if simulate else {}
  p = {'pca_features': pca} if pca else {}
  return {
    # Trained kernels and models
    'QGK (ours)': (QGK(eta, STEPS), train, {**sim}, (blue, True, False)),
    'QEK':        (QEK(eta, STEPS), train, {**sim}, (red, True, False)),
    'QEK-N':      (QEK(eta, STEPS, 0), train, {**sim}, (lightred, True, False)),          # no re-uploading
    'NQE':        (NQE(eta, STEPS, [g]), train, {**sim}, (purple, True, False)),
    'HEE Linear': (HEE(eta, STEPS), train, {**sim}, (green, True, False)),                 # HEE on the affine KTA projection
    'RBF KTA':    (RBF(STEPS, [], d / g, lr), train, {}, (yellow, True, False)),           # RBF kernel on the affine KTA projection
    'Linear KTA': (LIN(STEPS, [], d / g, lr), train, {}, (orange, True, False)),           # linear kernel on the affine KTA projection
    'MLP':        (BASELINE(STEPS, [g] if mlp_hidden else [], classes), train, {}, (grey, True, False)),
    # Static kernels
    'QGK Static': (QGK_STATIC(qgk_static_eta or eta), fit, {'add_loss': True, **sim}, (blue, True, True)),
    'PQK':        (PQK(eta + 1), fit, {'add_loss': True, **p, **sim}, (darkgreen, True, True)),
    'HEE':        (HEE(eta), fit, {'add_loss': True, **p, **sim}, (green, True, True)),
    'HEE-D':      (HEE(eta, 0, hee_d_layers), fit, {'add_loss': True, **p, **sim}, (darkgreen, True, True)),
    'RBF':        (RBF(), fit, {'add_loss': True}, (yellow, True, True)),
    'Linear':     (LIN(), fit, {'add_loss': True}, (orange, True, True)),
  }


QUANTUM = ['QGK (ours)', 'QEK-N', 'NQE', 'HEE', 'PQK']   # quantum kernels shown in the noisy part of Tab. 1


def select(registry, argv=None):
  """Filter the registry by command line arguments (case-insensitive; exact label, else prefix match)."""
  argv = [a for a in (sys.argv[1:] if argv is None else argv) if not a.startswith('--') or a == '--list']
  if '--list' in argv: print('\n'.join(registry.keys())); sys.exit(0)
  if not argv: return registry
  def match(a):
    exact = [k for k in registry if k.lower() == a.lower()]
    return exact or [k for k in registry if k.lower().startswith(a.lower())]
  chosen = {k: v for k, v in registry.items() if k in {k for a in argv for k in match(a)}}
  assert chosen, f"No method matches {argv}. Available: {list(registry.keys())}"
  return chosen


def _logfile(data, path, label):
  classes = data['data_kwargs'].get('n_classes', 2)
  return os.path.join(path, f"{data['dataset']}{classes if classes != 2 else ''}", f'{label}.json')


def _as_array(v):
  try: return np.array([[float(x) for x in np.ravel(np.array(r, dtype=object))] if np.ndim(r) else float(r) for r in v], dtype=float)
  except Exception: return np.array(v, dtype=object)


def _checkpoint(kernel, logfile, label, seed):
  if not isinstance(kernel, th.nn.Module): return
  d = os.path.join(os.path.dirname(logfile), 'checkpoints', label.strip()); os.makedirs(d, exist_ok=True)
  th.save(kernel.state_dict(), os.path.join(d, f'seed{seed}.pt'))


def run_all(data, registry, path=None, argv=None, seeds=SEEDS):
  """Run the selected methods seed by seed (resuming existing logs) and write <path>/<dataset>/<label>.json."""
  path = path or LOGS
  for label, (alg, run, args, cfg) in select(registry, argv).items():
    f = _logfile(data, path, label)
    done, results = 0, {}
    if os.path.exists(f):
      results = {k: np.array(v, dtype=float) for k, v in json.load(open(f))['results'].items()}
      done = len(next(iter(results.values())))
    for seed in seeds[done:]:
      t0 = time.time()
      kw = {**args, 'save': os.path.join(os.path.dirname(f), 'noisy_kernels', label.strip())} if 'simulate' in args else args
      new, kernel = execute({**data, **alg}, [seed], run, **kw)[:2]
      _checkpoint(kernel, f, label, seed)
      new = {k: _as_array(v) for k, v in new.items()}
      results = {k: np.concatenate([results[k], new[k]], axis=0) for k in new} if results else new
      write(label, *cfg, data, alg.get('train_kwargs', {}).get('epochs') or STEPS, results, path=path)
      print(f'{datetime.datetime.now():%H:%M:%S} {label}: seed {seed} saved ({len(next(iter(results.values())))}/{len(seeds)}, '
            f'{time.time() - t0:.0f} s)', flush=True)
