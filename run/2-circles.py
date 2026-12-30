"""Noise-free results (Tab. 1, Fig. 3, appendix result table): circles (n=200, d=2, 5% noise), eta=2, g=15 VGGs."""
from config import *
from run.experiments import methods, run_all

data = CIRCLES()
registry = methods(eta=2, d=2, g=15, classes=2, qgk_static_eta=2)

if __name__ == '__main__': run_all(data, registry)
