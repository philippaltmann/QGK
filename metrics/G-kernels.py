import numpy as np
import torch as th
import matplotlib.pyplot as plt

from config import *
from run.train import execute, train, fit
from metrics.styles import *
from metrics.bloch_multi import plot_bloch, make_3d, paulis, plot_bloch_multi

eta = 1; seed = 4; steps = 100; data = MOONS()




# QGK Untrained 
metrics, kernel, D, config = execute({**data, **QGK(eta, 0, hidden_dims=[])}, [seed], train) 


# Plot generators 
print(f"Plotted {kernel.vgg.groups} generators") # print(kernel.vgg.H)
# [plot_bloch(make_3d(fig, 0+i, 3*eta), kernel.vgg.H[0], None, pauli, title=f'QGK Generators \\ Qubit {i}', point_size=50, style='arrows', mode='generators', normalize_generators=True,) for i, pauli in enumerate(paulis(eta))]

# single figures
fig = plt.figure(figsize=(3, 3))
plot_bloch_multi(
    make_3d(fig, 0, 1), # make_3d(fig, 0, 3), 
    kernel.vgg.H[0], 
    paulis_per_qubit=paulis(eta),
    mode='generators',
    qubit_style='arrows',
    connect_qubits=True,
    connect_style='surface',
    normalize_generators=True,
)
fig.tight_layout()
fig.savefig(f"plots/analysis/bloch_generators.pdf")



# Plot Untrained Projection
X_train, X_test, y_train, y_test = D; 
X, y = X_train, y_train
# X, y = X_test, y_test
with th.no_grad(): states = kernel.evolve(X)
# [plot_bloch(make_3d(fig, eta+i, 3*eta), states, y, pauli, title=f'QGK_{i} Unrained', point_size=50, style='points+lines') for i, pauli in enumerate(paulis(eta))]

# single figures
fig = plt.figure(figsize=(3, 3))
plot_bloch_multi(
    make_3d(fig, 0, 1), # make_3d(fig, 0, 3), 
    states,
    labels=y,
    paulis_per_qubit=paulis(eta),
    qubit_style='points+lines',
    connect_qubits=True,
    connect_style='surface',
    point_size=28,
)
print(metrics['Test/Accuracy'][-1])
fig.tight_layout()
fig.savefig(f"plots/analysis/bloch_untrained.pdf")


# QGK Trained 
metrics, kernel, D, config = execute({**data, **QGK(eta, steps, hidden_dims=[])}, [seed], train) #, log_interval=20
with th.no_grad(): states = kernel.evolve(X)
# [plot_bloch(make_3d(fig, 2*eta+i, 3*eta), states, y, pauli, title=f'QGK_{i} Trained', point_size=50, style='points+lines') for i, pauli in enumerate(paulis(eta))]
fig = plt.figure(figsize=(3, 3))
plot_bloch_multi(
    make_3d(fig, 0, 1), # make_3d(fig, 0, 3), 
    states,
    labels=y,
    paulis_per_qubit=paulis(eta),
    qubit_style='points+lines',
    connect_qubits=True,
    connect_style='surface',
    point_size=28,
)
print(metrics['Test/Accuracy'][:,-1])
fig.tight_layout()
fig.savefig(f"plots/appendix/bloch_trained.pdf")


