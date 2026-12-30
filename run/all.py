"""Reproduce all results of the paper: runs the experiment scripts one after another.

    uv run python run/all.py                         # everything (finished seeds are skipped, see run/experiments.py)
    uv run python run/all.py --only main             # selected steps (substring match on the step names below)
    uv run python run/all.py --only simulation --methods PQK   # selected methods within the steps
    uv run python run/all.py --list                  # steps with approximate runtimes on an Apple M5 Pro
    uv run python run/all.py --get-bank              # only download data/bank-full.csv

Each script resumes its logs, so the command can be stopped at any time and started again. Output of every step is
appended to logs/all.log. On macOS, the runner keeps the machine awake with `caffeinate`.
"""
import os, sys, io, shutil, zipfile, subprocess, argparse, datetime, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES = os.path.join(ROOT, 'data', 'cifar_features')

# (step, script, approximate minutes on an Apple M5 Pro for all methods and eight seeds, from the measured run times)
STEPS = [
  ('main/moons',              'run/1-moons.py',                 10),
  ('main/circles',            'run/2-circles.py',               10),
  ('main/bank',               'run/3-bank.py',                  15),
  ('main/mnist',              'run/4-mnist10.py',              330),
  ('main/cifar10',            'run/5-cifar10.py',              340),
  ('simulation/moons',        'run/simulation/1-moons.py',      45),
  ('simulation/circles',      'run/simulation/2-circles.py',    50),
  ('simulation/bank',         'run/simulation/3-bank.py',       60),
  ('simulation/mnist',        'run/simulation/4-mnist10.py',   400),
  ('simulation/cifar10',      'run/simulation/5-cifar10.py',   400),
  ('ablation/grouping-moons', 'run/ablation/1-moons.py',         5),
  ('ablation/grouping-bank',  'run/ablation/3-bank.py',          5),
  ('ablation/grouping-mnist', 'run/ablation/4-mnist10.py',      40),
  ('ablation/cifar-features', 'run/ablation/5-cifar_features.py', 65),
]
# frozen CIFAR-10 features needed by the steps (extracted with tools/extract_features.py if missing)
NEEDS = {'main/cifar10': [('dinov2b', 10000)], 'simulation/cifar10': [('dinov2b', 10000)],
         'ablation/cifar-features': [(m, 1000) for m in ['dinov2', 'dinov2b', 'siglip2', 'dinov3s']]}


def log(msg, f=None):
  line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
  print(line, flush=True)
  if f: f.write(line + '\n'); f.flush()


def get_bank():
  """Download bank-full.csv (UCI Bank Marketing, https://doi.org/10.24432/C5K306) into data/."""
  dst = os.path.join(ROOT, 'data', 'bank-full.csv')
  if os.path.exists(dst): return True
  url = 'https://archive.ics.uci.edu/static/public/222/bank+marketing.zip'
  with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url, timeout=300).read())) as outer:
    inner = [n for n in outer.namelist() if n.endswith('bank.zip')]
    z = zipfile.ZipFile(io.BytesIO(outer.read(inner[0]))) if inner else outer
    open(dst, 'wb').write(z.read([n for n in z.namelist() if n.endswith('bank-full.csv')][0]))
  return True


def extract(model, n, f):
  if any(int(p.split('_')[-1][:-4]) >= n for p in os.listdir(FEATURES) if p.startswith(f'cifar10_{model}_')): return True
  cmd = (['uv', 'run', '--with', 'transformers>=4.56', 'python'] if shutil.which('uv') else [sys.executable]) + \
        ['extract_features.py', model, '--n', str(n)]
  env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
  return subprocess.run(cmd, cwd=os.path.join(ROOT, 'tools'), env=env, stdout=f, stderr=subprocess.STDOUT).returncode == 0


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--only', default='', help='comma-separated substrings of step names')
  ap.add_argument('--methods', nargs='*', default=[], help='method labels passed to the scripts')
  ap.add_argument('--list', action='store_true'); ap.add_argument('--get-bank', action='store_true')
  args = ap.parse_args()
  os.chdir(ROOT); os.makedirs('logs', exist_ok=True); os.makedirs(FEATURES, exist_ok=True)
  if args.get_bank: sys.exit(0 if get_bank() else 1)
  only = [o.strip() for o in args.only.split(',') if o.strip()]
  steps = [s for s in STEPS if not only or any(o in s[0] for o in only)]
  if args.list:
    for name, script, minutes in steps: print(f'{name:26s} {script:36s} ~{minutes} min')
    print(f'total ~{sum(m for *_, m in steps) / 60:.1f} h'); return
  if sys.platform == 'darwin' and not os.environ.get('QGK_CAFFEINATED') and shutil.which('caffeinate'):
    os.environ['QGK_CAFFEINATED'] = '1'
    os.execvp('caffeinate', ['caffeinate', '-ims', sys.executable] + sys.argv)

  get_bank()
  env = {**os.environ, 'PYTHONPATH': ROOT, 'PYTHONUNBUFFERED': '1'}
  with open(os.path.join('logs', 'all.log'), 'a') as f:
    for name, script, minutes in steps:
      if not all(extract(m, n, f) for m, n in NEEDS.get(name, [])):
        log(f'{name}: features could not be extracted, skipped (see logs/all.log)', f); continue
      log(f'{name}: start (~{minutes} min) -> {script}', f)
      code = subprocess.run([sys.executable, script, *args.methods], env=env, stdout=f, stderr=subprocess.STDOUT).returncode
      log(f'{name}: {"done" if code == 0 else f"failed (exit {code}), see logs/all.log"}', f)


if __name__ == '__main__': main()
