import numpy as np
import torch as th
from config import *
from run import *
import matplotlib.pyplot as plt
from metrics.visualization import kernel_surface_callback, _build_norm, plot_surface, plot_kernel_surface, animate_surface_from_metrics

eta = 2
seed = 0
steps = 100
data = MOONS()


kernels = {
    'QGK': execute({**data, **QGK(eta, steps)}, [seed], train, callback=kernel_surface_callback),
    'QEK': execute({**data, **QEK(eta, steps)}, [seed], train, callback=kernel_surface_callback),
    'NQE': execute({**data, **NQE(eta, steps)}, [seed], train, callback=kernel_surface_callback),
    'PQK': execute({**data, **PQK(eta+1)}, [seed], fit, callback=kernel_surface_callback),
    'HEE': execute({**data, **HEE(eta)}, [seed], fit, callback=kernel_surface_callback),
    'RBF': execute({**data, **RBF()}, [seed], fit, callback=kernel_surface_callback),
    # 'Linear': execute({**data, **LIN()}, [seed], fit, callback=kernel_surface_callback),
}

fig = plt.figure(figsize=((4*len(kernels)), 4))

for i, (name, (metrics, kernel, D, config)) in enumerate(kernels.items()):
    X_train, X_test, y_train, y_test = D
    if config.train_kwargs['epochs'] == 0: 
      accuracy = metrics['Test/Accuracy'][0]
      XX = metrics['kernel_surface'][0]['XX']
      YY = metrics['kernel_surface'][0]['YY'] 
      ZZ = metrics['kernel_surface'][0]['ZZ'][0]
    else: 
      accuracy = metrics['Test/Accuracy'][0,-1]
      XX = metrics['kernel_surface'][0,-1]['XX']
      YY = metrics['kernel_surface'][0,-1]['YY'] 
      ZZ = metrics['kernel_surface'][0,-1]['ZZ'][0]

    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_subplot(1, 1, 1, projection="3d")


    norm, z_floor = _build_norm(ZZ)
    plot_surface(ax, XX, YY, ZZ, X_train, y_train, norm, z_floor, title=f"{name} decision surface\n Test Accuracy: {accuracy:.2f}")
    fig.tight_layout()
    fig.savefig(f"plots/appendix/surface_{name}.pdf")




