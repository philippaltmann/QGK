"""Noise-free results (Tab. 1, Fig. 3, appendix result table): MNIST (n=10k, d=784, 10 classes), eta=4, g=51 VGGs; HEE/PQK use PCA to 4 features, QGK Static needs
eta=5 to expose g=d=784 coefficients, HEE-D uses 166 layers."""
from config import *
from run.experiments import methods, run_all

data = MNIST10()
registry = methods(eta=4, d=784, g=51, classes=10, pca=4, qgk_static_eta=5, hee_d_layers=166)

if __name__ == '__main__': run_all(data, registry)
