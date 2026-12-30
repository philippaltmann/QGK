"""Training curves (Fig. 3) and LaTeX tables from the experiment logs.

  python run/plot.py <dataset>              training curves + noise-free accuracies
  python run/plot.py <dataset> simulation   noisy-simulation table (logs/simulation/<dataset>)
  python run/plot.py <dataset> ablation     grouping-ablation table (logs/ablation/<dataset>)

Datasets: moons, circles, bank, mnist10, cifar_features10. Accuracies are reported in % (mean +- 95% CI over seeds).
"""
import json, os, re, sys
import numpy as np, scipy.stats
import matplotlib.pyplot as plt
from metrics import CI

LOGS = os.environ.get('QGK_LOGS', 'logs')
PLOTS = os.environ.get('QGK_PLOTS', 'plots')
ORDER = ['QGK (ours)', 'QEK', 'NQE', 'HEE Linear', 'RBF KTA', 'Linear KTA', 'MLP', 'QGK Static', 'PQK', 'HEE', 'RBF', 'Linear']
HIDDEN = ['HEE-D', 'QEK-N', 'RBF', 'Linear']   # reported in the appendix table only

DATASETS = {
  'moons': '\\texttt{moons} ($2$)',
  'circles': '\\texttt{circles} ($2$)',
  'bank': '\\texttt{bank} ($16$)',
  'mnist10': '\\texttt{MNIST} ($784$)',
  'cifar_features10': '\\texttt{CIFAR10} ($768$ DINOv2-B features)',
}


def write(label, *args, suffix='', path=None):
  """Store one method's results (used by run/train.py)."""
  data = dict(zip(('color', 'kta', 'const', 'data', 'steps', 'results'), args))
  data['results'] = {k: v.tolist() for k, v in data['results'].items()}
  classes = data['data']['data_kwargs'].get('n_classes', 2)
  path = f'{path or LOGS}/{data["data"]["dataset"]}{classes if classes != 2 else ""}'
  os.makedirs(path, exist_ok=True)
  with open(f'{path}/{label}{suffix}.json', 'w') as f: json.dump(data, f)


def load(path):
  data = {f[:-5]: json.load(open(os.path.join(path, f))) for f in os.listdir(path) if f.endswith('.json')}
  data = {f: {**d, 'results': {k: np.array(v, dtype=float) for k, v in d['results'].items()}} for f, d in data.items()}
  rank = lambda label: ORDER.index(label) if label in ORDER else len(ORDER)
  return dict(sorted(data.items(), key=lambda item: rank(item[0].strip())))


# Final-step statistics; static kernels store a single value per seed
fill = lambda d, data: np.repeat(np.expand_dims(d, axis=1), 2, axis=1) if data['const'] else d.reshape(len(d), -1)
final = lambda d, key: (lambda v: v[~np.isnan(v)])(fill(d['results'][key], d)[:, -1])
mean = lambda d, key: 100 * final(d, key).mean()
moe = lambda d, key: 100 * scipy.stats.t.ppf(.975, len(final(d, key)) - 1) * scipy.stats.sem(final(d, key))  # 95% t-interval half-width
has = lambda d, key: key in d['results'] and not np.all(np.isnan(fill(d['results'][key], d)[:, -1]))
fmt = lambda d, key: f"${mean(d, key):.1f}{{\\pm}}{moe(d, key):.1f}$"


def plot_curves(data, dataset, legend=True):
  fig, axes = plt.subplots(2, 1, figsize=(4, 6))
  for label, d in reversed(list(data.items())):
    metrics = [('Test/Accuracy', 1), *([('Train/Loss', -1)] if d['kta'] else [])]
    for i, (key, sign) in enumerate(metrics):
      values = sign * fill(d['results'][key], d)
      m, ci = values.mean(axis=0), CI(values)
      if d['const']:
        axes[i].plot((0, d['steps']), m, label=label, color=d['color'], linestyle='--')
        axes[i].fill_between((0, d['steps']), *ci[1:], color=d['color'], alpha=.1)
      else:
        axes[i].plot(m, label=label, color=d['color']); axes[i].fill_between(*ci, color=d['color'], alpha=.1)
  axes[0].set_title('Test Accuracy'); axes[1].set_title('KTA')
  for ax in axes:
    ax.title.set_fontsize(16); ax.tick_params(axis='both', which='major', labelsize=12)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim([max(np.floor(ymin * 10) / 10, 0), min(np.ceil(ymax * 10) / 10, 1)]); ax.set_xlim([0, 100])
  fig.tight_layout()
  os.makedirs(f'{PLOTS}/training', exist_ok=True)
  fig.savefig(f'{PLOTS}/training/{dataset}-p.pdf')
  if legend:  # shared legend strip (generate it from a dataset that contains all shown methods)
    handles, labels = axes[0].get_legend_handles_labels()
    leg = plt.legend(handles[::-1], labels[::-1], loc='upper center', ncols=100, bbox_to_anchor=[0, -1])
    bbox = leg.get_window_extent(); bbox = bbox.from_extents(*(bbox.extents + np.array([-5, -5, 5, 5])))
    fig.savefig(f'{PLOTS}/training/Legend.pdf', bbox_inches=bbox.transformed(fig.dpi_scale_trans.inverted()))
  plt.close(fig)


def print_results(data, dataset):
  print('% ' + ' & '.join(data))
  print(f"{DATASETS[dataset]} & " + ' & '.join(fmt(d, 'Test/Accuracy') for d in data.values()) + ' \\\\')
  for k, d in data.items(): print(f"  {k}: {mean(d, 'Test/Accuracy'):.1f} +- {moe(d, 'Test/Accuracy'):.1f}")


def print_simulation(data, dataset):
  """Noise-free and noisy accuracy (test protocol), plus noisy-training and mitigated variants where logged."""
  keys = ['Test/Accuracy', 'Simulation/Accuracy', 'Simulation/AccuracyMitigated',
          'Simulation/AccuracyFull', 'Simulation/AccuracyFullMitigated', 'Simulation/AccuracyFullSplit']
  print(f"% {dataset}: method & " + ' & '.join(k.split('/')[-1] for k in keys) + ' & lambda & depth & two-qubit')
  for k, d in data.items():
    cells = [fmt(d, key) if has(d, key) else '' for key in keys]
    extra = [f"{np.nanmean(fill(d['results'][key], d)[:, -1]):.{p}f}" if has(d, key) else ''
             for key, p in [('Simulation/Lambda', 3), ('Simulation/Depth', 0), ('Simulation/TwoQubit', 0)]]
    print(f"{k} & " + ' & '.join(cells + extra) + ' \\\\')


def print_ablation(data, dataset, metric='Test/Accuracy'):
  find = lambda pattern: sorted({int(m.group(1)) for k in data for m in [re.search(pattern, k)] if m})
  widths, groups = find(r'w=(\d+)'), find(r'g=(\d+)')
  eta = {'moons': 2, 'bank': 2, 'mnist10': 4}[dataset]
  scaling = {'\\eta': lambda n: n, 'Q': lambda n: n**2, 'g': lambda n: 3*2**n - 6*(n % 2) + 3, '|\\mathfrak{H}|': lambda n: 4**n - 1}
  grouping = {f(eta): f'${k}\\ ({f(eta)})$' for k, f in scaling.items()}
  print('Groups & Generators per group & ' + ' & '.join(f'$w={w}$' for w in widths) + ' \\\\')
  for g in groups:
    cells = [fmt(data[f'QGK (g={g}, w={w})'], metric) for w in widths if f'QGK (g={g}, w={w})' in data]
    print(f"{grouping.get(g, g)} & {int((4**eta - 1) / g)} & " + ' & '.join(cells) + ' \\\\')


if __name__ == '__main__':
  assert len(sys.argv) > 1, 'Usage: python run/plot.py <dataset> [simulation|ablation]'
  dataset, mode = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
  data = load(f'{LOGS}/{mode}/{dataset}' if mode else f'{LOGS}/{dataset}')
  if mode == 'ablation': print_ablation(data, dataset)
  elif mode == 'simulation': print_simulation(data, dataset)
  else:
    plot_curves({k: d for k, d in data.items() if k.strip() not in HIDDEN}, dataset, legend=dataset == 'mnist10')
    print_results(data, dataset)
