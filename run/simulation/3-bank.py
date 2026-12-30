"""Noisy simulation (Tab. 1, appendix simulation table): bank, n=200, all methods: quantum kernels on the IBM Heron r2 noise model
(FakeFez, optimisation level 3, 8192 shots).
Protocol 'test': SVM fit on the noise-free training kernel, evaluated on the noisy test kernel (with and without
depolarising-noise mitigation); classical methods noise-free on the same data. --full also estimates the training kernel on the simulator (noisy-training variants)."""
import sys
from config import *
from run.plot import LOGS
from run.experiments import methods, run_all

simulate = {'protocol': 'full' if '--full' in sys.argv else 'test', 'compile': 'unitary'}
data = BANK(200)
registry = methods(eta=2, d=16, g=15, classes=2, pca=2, qgk_static_eta=3, simulate=simulate)

if __name__ == '__main__': run_all(data, registry, path=f"{LOGS}/simulation")
