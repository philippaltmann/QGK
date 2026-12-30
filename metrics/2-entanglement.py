# Computes entanglement capability of circuits
# based on: https://arxiv.org/abs/1905.10876

import numpy as np
import torch as th


if __name__ == '__main__':
    from kernels import QGK, QEK, HEE, PQK
    import matplotlib.pyplot as plt
    import numpy as np
    from metrics.styles import *
    from metrics import entanglement

    # Plot entanglement for QGK and QEK for |VGG.groups| parameters over 2..8 qubits
    plt.figure(figsize=(4, 3))

    etas = range(1, 7) ; seed = 42 
    G = lambda n: ( 2**n )**2 - 1; q=lambda n: n**2
    G_eta = lambda n: n * (( 2**n )**2 - 1)

    results = [entanglement(PQK(eta, eta-1), seed=seed) for eta in etas[1:]]
    plt.plot(etas, [None, *results], label='PQK$^*$', color=darkgreen, **pltargs)

    results = [entanglement(HEE(eta, eta), seed=seed) for eta in etas[1:]]
    plt.plot(etas, [None, *results], label='HEE$^*$', color=green, **pltargs)

    results = [entanglement(QEK(eta, q(eta)), seed=seed) for eta in etas[1:]]
    plt.plot(etas, [None, *results], label='QEK$^*$', color=red, **pltargs)

    results = [entanglement(QGK(eta, G(eta), G(eta), optimizer='Adam'), seed=seed) for eta in etas[1:]]
    plt.plot(etas, [None, *results], label=f"QGK (ours)", color=blue, **pltargs) 

    plt.xlabel('Number of qubits $\eta$ (Number of inputs)')
    plt.ylabel('Entanglement'); # plt.xticks(etas)
    plt.xticks(range(1, len(etas)+1), [f'{eta}({G(eta)})' for eta in etas])

    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles[::-1], labels[::-1], loc='upper left')
    plt.tight_layout()

    plt.savefig(f"plots/analysis/2-entanglement.pdf")

