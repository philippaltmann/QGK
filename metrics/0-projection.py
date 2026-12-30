import numpy as np

def heatmap(matrix, ax=None, title='', **kwargs):
  if ax == None: fig, ax = plt.subplots(1, 1, figsize=(2, 2))
  else: fig = None
  magnitude = np.abs(matrix) / np.max(np.abs(matrix))
  phase = (np.angle(matrix) + np.pi) / (2 * np.pi)
  blue = np.array([0.1,1,1.4])
  green = np.array([0.1,0.7,0.4])
  rgb = phase[..., np.newaxis] * blue + magnitude[..., np.newaxis] * green
  ax.imshow(rgb , interpolation='nearest', **kwargs)
  ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
  if fig != None: fig.tight_layout(); return fig 






def generator_coverage(eta, compact=True):
  # Projection Comparison 
  groups=4**eta-1
  fig, axes = plt.subplots(1, groups, figsize=(2*groups, 2))
  if compact: fig, axes = plt.subplots(1, 7, figsize=(2*7, 2))

  kernel = VGG(eta, groups=groups)
  generators = kernel.H[0].numpy() * -1j
  N = 2**eta

  off_diagonal = int((4**kernel.eta - N)/2); Gamma = kernel.generators // kernel.groups
  idx = [x for i in range(off_diagonal) for x in [i, i+off_diagonal]] # Alternate off diagonal generators 
  [idx.insert((i+1) * N + i, d) for i,d in enumerate(range(2*off_diagonal, kernel.generators))] # Then insert diagonal
  idx = kernel.perm(idx)  # Then apply stride permutatio  ([0;\eta])
  print(idx)
  inv = np.empty_like(idx)
  inv[idx] = np.arange(len(idx))
  generators = generators[inv]

    
  diag = N - 1
  od = int((N*(N-1))/2)
  print(f"{generators.shape[0]} generators | su({N}): {od} + {od} + {diag}")
  i = 1
  if compact:
    heatmap(generators[0+i], axes[0], title='$h^{(S)}_{2,2}$')
    heatmap(generators[:od].sum(0), axes[1], title='$\sum_{h\in\mathcal{H}^{(S)}} h$')

    heatmap(generators[od+i], axes[2], title='$h^{(A)}_{2,2}$')
    heatmap(generators[od:2*od].sum(0), axes[3], title='$\sum_{h\in\mathcal{H}^{(A)}} h$')

    heatmap(generators[2*od+i], axes[4], title='$h^{(D)}_{2}$')
    heatmap(generators[-diag:].sum(0), axes[5], title='$\sum_{h\in\mathcal{H}^{(D)}} h$')

    heatmap(generators.sum(0), axes[6], title='$\sum_{h\in\mathcal{H}} h$')

  
  else: 
    for j in range(groups): heatmap(generators[j], axes[j], title=f'$h_{j}$')


  fig.tight_layout()
  fig.savefig(f'plots/analysis/0-generator_coverage-{eta}.pdf')



def generator_coverage_single(eta):
  # Projection Comparison 
  groups=4**eta-1

  kernel = VGG(eta, groups=groups)
  generators = kernel.H[0].numpy() * -1j
  N = 2**eta

  off_diagonal = int((4**kernel.eta - N)/2); Gamma = kernel.generators // kernel.groups
  idx = [x for i in range(off_diagonal) for x in [i, i+off_diagonal]] # Alternate off diagonal generators 
  [idx.insert((i+1) * N + i, d) for i,d in enumerate(range(2*off_diagonal, kernel.generators))] # Then insert diagonal
  idx = kernel.perm(idx)  # Then apply stride permutatio  ([0;\eta])
  inv = np.empty_like(idx)
  inv[idx] = np.arange(len(idx))
  generators = generators[inv]
  
  diag = N - 1
  od = int((N*(N-1))/2)
  i = 1

  
  heatmap(generators[0+i]).savefig('plots/analysis/0-coverage_1.pdf')
  heatmap(generators[:od].sum(0)).savefig('plots/analysis/0-coverage_2.pdf') 
  heatmap(generators[od+i]).savefig('plots/analysis/0-coverage_3.pdf') 
  heatmap(generators[od:2*od].sum(0)).savefig('plots/analysis/0-coverage_4.pdf') 
  heatmap(generators[2*od+i]).savefig('plots/analysis/0-coverage_5.pdf') 
  heatmap(generators[-diag:].sum(0)).savefig('plots/analysis/0-coverage_6.pdf')
  heatmap(generators.sum(0)).savefig('plots/analysis/0-coverage_7.pdf')


def viz(eta, groups=None, compact=True):
  # Projection Comparison 
  groups = groups or 3*2**eta - 6*(eta%2) + 3
  projections = range(1, eta+1)
  fig, axes = plt.subplots(eta, groups, figsize=(2*groups, 2*(eta)))
  if compact: fig, axes = plt.subplots(eta, 5, figsize=(10, 2*(eta)))

  for i, projection in enumerate(projections):
    kernel = VGG(eta, groups=groups, projection=projection)
    generators = kernel.H[0].numpy() * -1j
    if compact:
      heatmap(generators[0], axes[i][0], title=f'$VGG_{0}$ (w={projection})')
      heatmap(generators[1], axes[i][1], title=f'$VGG_{1}$ (w={projection})')
      heatmap(generators[2], axes[i][2], title=f'$VGG_{2}$ (w={projection})')
      heatmap(generators[groups-2], axes[i][3], title=f'$VGG_{{ {groups-2} }}$ (w={projection})')
      heatmap(generators[groups-1], axes[i][4], title=f'$VGG_{{ {groups-1} }}$ (w={projection})')
    
    else: 
      for j in range(groups): heatmap(generators[j], axes[i][j], title=f'$VGG_{j+1}$ (w={projection})')

  fig.tight_layout()
  fig.savefig(f'plots/analysis/0-VGG-{eta}-projections.pdf')



if __name__ == "__main__":
  from kernels.vgg import VGG
  import matplotlib.pyplot as plt

  generator_coverage_single(2)

  viz(3, 4, False)

  # Generate VGGs For QGK Figure
  fig, axes = plt.subplots(1, 5, figsize=(20, 4))
  vggs = VGG(4).H[0].numpy() #* -1j
  for i,g in enumerate([0,1,2,vggs.shape[0]-2,vggs.shape[0]-1]): heatmap(vggs[g], axes[i], title=f'VGG {g+1}')
  fig.savefig(f'plots/analysis/0-VGG-QGK-Figure_4.pdf')

  # Generate VGGs For QGK Figure
      

