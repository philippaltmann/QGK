"""Noise-free results (Tab. 1, Fig. 3, appendix result table): CIFAR-10 (n=10k) on frozen DINOv2 ViT-B/14 features (d=768, min-max scaled), eta=4, g=51 VGGs, HEE-D with 166 layers as for MNIST; the MLP has no
hidden layer (multinomial logistic regression). Features: data/cifar_features/cifar10_dinov2b_10000.npz."""
from config import *
from run.experiments import methods, run_all

data = CIFAR_FEATURES(10000, 'dinov2b')
registry = methods(eta=4, d=768, g=51, classes=10, pca=4, qgk_static_eta=5, hee_d_layers=166, mlp_hidden=False)

if __name__ == '__main__': run_all(data, registry)
