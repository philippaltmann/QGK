"""CIFAR-10 feature ablation (appendix): frozen feature extractors x QGK qubit count (n=1000, min-max scaled features).
QGK with the affine projection (eta=3/4/5), QGK with a sigmoid hidden layer of width 51 (eta=4), QGK on unscaled
DINOv2-S features, and the linear kernel and MLP (no hidden layer) on the same features.
Features: data/cifar_features/cifar10_<extractor>_1000.npz (tools/extract_features.py <extractor> --n 1000)."""
import sys
from config import *
from run.train import train, fit
from run.plot import LOGS
from run.experiments import STEPS, run_all
from metrics.styles import *

EXTRACTORS = ['dinov2', 'dinov2b', 'siglip2', 'dinov3s']   # DINOv2-S/B, SigLIP2-B, DINOv3-S
registry = {
  'QGK eta3':        (QGK(3, STEPS), train, {}, (blue, True, False)),
  'QGK eta4':        (QGK(4, STEPS), train, {}, (blue, True, False)),
  'QGK eta5':        (QGK(5, STEPS), train, {}, (blue, True, False)),
  'QGK hidden eta4': (QGK(4, STEPS, None, [51]), train, {}, (blue, True, False)),
  'Linear':          (LIN(), fit, {'add_loss': True}, (orange, True, True)),
  'MLP':             (BASELINE(STEPS, [], 10), train, {}, (grey, True, False)),
}

if __name__ == '__main__':
  for e in [e for e in EXTRACTORS if not any(a in EXTRACTORS for a in sys.argv[1:]) or e in sys.argv[1:]]:
    argv = [a for a in sys.argv[1:] if a not in EXTRACTORS]
    run_all(CIFAR_FEATURES(1000, e), registry, path=f"{LOGS}/ablation/cifar_features/{e}", argv=argv)
  if not any(a in EXTRACTORS for a in sys.argv[1:]) or 'dinov2' in sys.argv[1:]:  # without min-max scaling
    data = CIFAR_FEATURES(1000, 'dinov2'); data['data_kwargs']['scale'] = False
    run_all(data, {'QGK eta4 (unscaled)': registry['QGK eta4']}, path=f"{LOGS}/ablation/cifar_features/dinov2",
            argv=[])
