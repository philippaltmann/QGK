"""Noise-free results (Tab. 1, Fig. 3, appendix result table): bank (n=2000, d=16, UCI Bank Marketing), eta=2, g=15 VGGs; HEE/PQK use PCA to 2 features,
QGK Static needs eta=3 to expose g=d=16 coefficients."""
from config import *
from run.experiments import methods, run_all

data = BANK()
registry = methods(eta=2, d=16, g=15, classes=2, pca=2, qgk_static_eta=3)

if __name__ == '__main__': run_all(data, registry)
