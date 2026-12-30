# Computes expressbility of circuits
# inspired by: https://arxiv.org/abs/1905.10876, and https://github.com/vbelis/triple_e
# Generalized to Spectral Concentration (KL divergence on the normalized eigenvalue spectrum) 
# for comparability to classical kernels 

import numpy as np; import torch as th

def print_grouping_depth():
  from kernels import QGK

  from qiskit_ibm_runtime.fake_provider import FakeQuitoV2


  n = 8
  np.random.seed(42)
  th.manual_seed(42)

  config = {
    'moons / circles / bank': { 'eta': 2, 'd': 2, 'n': 200, 'kernels': {
        'QGK (w=0, g=2)': {'optimizer':'Adam', 'groups': 2, 'projection': 0}, 
        'QGK (w=1, g=2)': {'optimizer':'Adam', 'groups': 2, 'projection': 1}, 
        'QGK (w=2, g=2)': {'optimizer':'Adam', 'groups': 2, 'projection': 2}, 

        'QGK (w=0, g=15)': {'optimizer':'Adam', 'groups': 15, 'projection': 0}, 
        'QGK (w=1, g=15)': {'optimizer':'Adam', 'groups': 15, 'projection': 1}, 
        'QGK (w=2, g=15)': {'optimizer':'Adam', 'groups': 15, 'projection': 2}, 
    }},

    'mnist / cifar': { 'eta': 5, 'd': 784, 'n': 200, 'kernels': {
        'QGK (w=0, g=25)': {'optimizer':'Adam', 'groups': 25, 'projection': 0}, 
        'QGK (w=2, g=25)': {'optimizer':'Adam', 'groups': 25, 'projection': 2}, 
        'QGK (w=5, g=25)': {'optimizer':'Adam', 'groups': 25, 'projection': 5}, 

        'QGK (w=0, g=93)': {'optimizer':'Adam', 'groups': 93, 'projection': 0}, 
        'QGK (w=2, g=93)': {'optimizer':'Adam', 'groups': 93, 'projection': 2}, 
        'QGK (w=5, g=93)': {'optimizer':'Adam', 'groups': 93, 'projection': 5}, 

        'QGK (w=0, g=1023)': {'optimizer':'Adam', 'groups': 1023, 'projection': 0}, 
        'QGK (w=2, g=1023)': {'optimizer':'Adam', 'groups': 1023, 'projection': 2}, 
        'QGK (w=5, g=1023)': {'optimizer':'Adam', 'groups': 1023, 'projection': 5}, 
    }},
  }

  for ds, cfg in config.items():
    print(' & '.join(cfg['kernels'].keys()) + "\\\\")
    a = th.randn(n, cfg['d'], dtype=th.float64)
    b = th.randn(n, cfg['d'], dtype=th.float64)
    print(f"{ds}: ", end='')

    for kernel, kwargs in cfg['kernels'].items():
      if 'inputs' not in kwargs: kwargs['inputs'] = cfg['d']
      if 'eta' not in kwargs: kwargs['eta'] = cfg['eta']
      kernel = eval(kernel.split(' ')[0])(mode='simulation', **kwargs)
      kernel.backend = FakeQuitoV2()
      depths = kernel.kernel(a, b, dry_run=True)
      print(int(np.mean(depths)), end=' & ')
    print('\\\\')
    print()




def grouping_ablation(metric, name, etas, scaling, widths, inlcude_classical=False, seed=42):
  fig, axes = plt.subplots(1, len(scaling), figsize=(4*len(scaling), 2.8))

  print("\\begin{tabular}{"+'|c'*(3+len(etas))+"|}\hline")
  print("Scaling & Width & " + " & ".join(["$\eta={"+str(eta)+"}$" for eta in etas]) + " & Total $\\downarrow$\\\\")

  for (ax, lbl, inputs) in zip(axes, *zip(*scaling)):
    rs = []
    for l,c,w in widths:
      results = [metric(QGK(eta, inputs(eta), inputs(eta), w(eta), optimizer='Adam'), seed=seed) for eta in etas]
      ax.plot(etas, results, label=f"QGK ($w={l}$)", color=c, **pltargs); rs.append(th.tensor(results))

    # Calc Mean Anomaly Table: each series minus the mean at each timestep
    R = th.stack(rs); mean_t = R.mean(dim=0); anomaly = (R - mean_t).abs(); mr = "\multirow{4}{*}{"+lbl+"}"
    print(f"\hline {mr} &  & {' & '.join([f'{str(inputs(eta))} inputs' for eta in etas])} & -\\\\ ")
    for line, w in zip(anomaly, list(zip(*widths))[0]):
      print(f" & ${w}$ & ${'$ & $'.join([f'{a:.2f}' for a in line])}$ & ${line.sum():.2f}$ \\\\")

    if "Linear" in lbl or "Quadratic" in lbl:
      results = [None, *[metric(QEK(eta, inputs(eta)), seed=seed) for eta in etas[1:]]]
      ax.plot(etas, results, label='QEK', color=red, **pltargs)

    if "Linear" in lbl:
      results = [None, *[metric(HEE(eta, inputs(eta)), seed=seed) for eta in etas[1:]]]
      ax.plot(etas, results, label='HEE', color=green, **pltargs)

      results = [None, *[metric(PQK(eta, eta - 1), seed=seed) for eta in etas[1:]]]
      ax.plot(etas, results, label='PQK', color=darkgreen, **pltargs)

    if inlcude_classical:
      results = [metric(RBF(inputs=inputs(eta)), seed=seed) for eta in etas]
      ax.plot(etas, results, label=f"RBF",color=yellow, **pltargs)

      results = [metric(Linear(inputs=inputs(eta)), seed=seed) for eta in etas]
      ax.plot(etas, results, label=f"Linear",color=orange, **pltargs)

    ax.set_ylabel(name)
    ax.set_xlabel('Number of inputs (Number of qubits $\eta$) \n'+lbl)
    ax.set_xticks(list(etas))
    ax.set_xticklabels([f'{inputs(eta)}({eta})' for eta in etas])

  print("\\hline\\end{tabular}")


  return fig, axes

if __name__ == '__main__':
    import sys
    from kernels import *
    import matplotlib.pyplot as plt
    import numpy as np
    import math
    from metrics.styles import *
    from metrics import entanglement, kernel_expressibility

    
    assert len(sys.argv) > 1 and sys.argv[1] in ['entanglement', 'expressibility', 'depth'], "Please provide the metric to analyze [entanglement | expressibility, depth]"
    
    if sys.argv[1] == 'depth': print_grouping_depth(); sys.exit()

    scaling = [
      # ('Linear', lambda n: n),
      ('Linear (like HEE)', lambda n: n), 
      ('Quadratic (like QEK)', lambda n: n**2), 
      ('Exponential (like QGK)', lambda eta: 3*2**eta - 6*(eta%2) + 3 ), # Current implementation 
      ('All $4^\eta-1$ Generators', lambda n: ( 2**n )**2 - 1)
    ]

    widths = [
      ('0', light_blue, lambda eta: 0),
      ('1', dark_blue, lambda eta: 1),
      ('\eta', blue, lambda eta: eta),
    ]

    config = {
      'entanglement': [entanglement, 'Entanglement', range(2,7), scaling, widths],
      'expressibility': [kernel_expressibility, '← Spectral Concentration', range(1,7), scaling, widths, True]
    }[sys.argv[1]]

    fig, axes = grouping_ablation(*config)

    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc='upper center', ncols=100, bbox_to_anchor = [0, -1])

    bbox = legend.get_window_extent()
    bbox = bbox.from_extents(*(bbox.extents + np.array([-5,-5,5,5])))
    bbox = bbox.transformed(fig.dpi_scale_trans.inverted())
    fig.savefig("plots/analysis/6-Legend.pdf", bbox_inches=bbox)   # axes[0].legend(loc="lower right")
    legend.remove()
    fig.savefig(f"plots/analysis/6-{sys.argv[1]}.pdf", bbox_inches='tight')

