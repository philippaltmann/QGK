"""Appendix figure: synthetic benchmarks at different noise levels (moons: 20% used, circles: 5% used). Usage: python metrics/8-data.py  ->  plots/appendix/8-data.pdf"""
import os
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, make_circles

noise_levels = [0.05, 0.1, 0.2]
used = {'moons': 0.2, 'circles': 0.05}
cmap = 'coolwarm'

if __name__ == '__main__':
  fig, axes = plt.subplots(2, len(noise_levels), figsize=(2.4 * len(noise_levels), 4.8), constrained_layout=True)
  for row, (name, make) in enumerate([('moons', make_moons), ('circles', make_circles)]):
    for col, noise in enumerate(noise_levels):
      X, y = make(n_samples=200, noise=noise, random_state=0)
      ax = axes[row, col]
      ax.scatter(X[:, 0], X[:, 1], c=y, s=8, cmap=cmap)
      ax.set_title(f"{name}, {int(noise*100)}% noise" + (" (used)" if used[name] == noise else ""), fontsize=10,
                   fontweight='bold' if used[name] == noise else 'normal')
      ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal')
  os.makedirs('plots/appendix', exist_ok=True)
  plt.savefig('plots/appendix/8-data.pdf')
