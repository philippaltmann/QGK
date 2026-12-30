"""Noisy simulation (Tab. 1, appendix simulation table): MNIST, n=200, all methods: quantum kernels on the IBM Heron r2 noise model
(FakeFez, optimisation level 3, 8192 shots).
The 4-qubit circuits are compiled as state preparations of the embedded states (compile='state'), see kernels/base.py.
Protocol 'test': SVM fit on the noise-free training kernel, evaluated on the noisy test kernel (with and without
depolarising-noise mitigation); classical methods noise-free on the same data. --full also estimates the training kernel on the simulator (noisy-training variants)."""
import sys
from config import *
from run.plot import LOGS
from run.experiments import methods, run_all

simulate = {'protocol': 'full' if '--full' in sys.argv else 'test', 'compile': 'state'}
data = MNIST10(200)
registry = methods(eta=4, d=784, g=51, classes=10, pca=4, qgk_static_eta=5, hee_d_layers=166, simulate=simulate)

if __name__ == '__main__': run_all(data, registry, path=f"{LOGS}/simulation")
