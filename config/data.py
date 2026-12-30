# Dataset configurations (all with a 90/10 train/test split).
#   moons    n=200,  d=2,   20% noise
#   circles  n=200,  d=2,    5% noise
#   bank     n=2000, d=16,  UCI Bank Marketing (bank-full.csv), balanced, rows drawn without replacement
#   MNIST    n=10k,  d=784, 10 classes, raw pixels in [0,1]
#   CIFAR10  n=10k,  d=768, 10 classes, frozen DINOv2 ViT-B/14 CLS features, min-max scaled to [0,1]
# The noisy simulations use n=200 of each (for the 10-class tasks: the first 20 samples per class).

MOONS = lambda n=200, split=0.1, noise=0.2: { 'dataset': 'moons', 'data_kwargs': { 'n_samples': n, 'test_size': split, 'noise': noise}}
CIRCLES = lambda n=200, split=0.1, noise=0.05: { 'dataset': 'circles', 'data_kwargs': { 'n_samples': n, 'test_size': split, 'noise': noise}}
BANK = lambda n=2000, split=0.1: { 'dataset': 'bank', 'data_kwargs': { 'n_samples': n, 'test_size': split, 'path': 'data/bank-full.csv' }}
MNIST10 = lambda n=10000, split=0.1: { 'dataset': 'mnist', 'data_kwargs': { 'n_samples': n, 'test_size': split, 'n_classes': 10}}
CIFAR_FEATURES = lambda n=10000, model='dinov2b', split=0.1: { 'dataset': 'cifar_features', 'data_kwargs': {
  'n_samples': n, 'test_size': split, 'n_classes': 10, 'model': model}}
