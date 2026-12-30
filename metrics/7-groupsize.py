
if __name__ == '__main__':
    from kernels import QGK, QEK
    import matplotlib.pyplot as plt
    import numpy as np
    import math
    from metrics.styles import *
    from metrics import kernel_expressibility, entanglement
    
    seed = 42; inputs = [15, 60, 240]
    for label, title, metric in [('ent', 'Entanglement', entanglement),('exp', 'Spectral Concentration', kernel_expressibility)]:
      plt.figure(figsize=(4, 3))
      for i,c in zip(inputs, [light_blue, blue, dark_blue]):
        etas = range(math.ceil(math.log(i+1,4)), 6)
        results = np.array([[metric(QGK(eta, i, i, w), seed=seed)for w in [0,1,eta]] for eta in etas])
        plt.errorbar(etas, results.mean(axis=1), results.std(axis=1), label=f'{i} inputs',  color=c, **pltargs)
      
      plt.legend(loc='lower left'); plt.ylabel(title)
      plt.xlabel('Number of qubits $\eta$'); plt.xticks(range(2,6))
      plt.savefig(f"plots/analysis/6-groupsize_{label}.pdf", bbox_inches='tight')
