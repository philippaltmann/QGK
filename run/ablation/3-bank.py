"""Grouping ablation (appendix): bank (n=200), eta=2. Number of VGGs g in [2, 4, 15] (linear/quadratic, exponential (Eq. 2),
all generators) and projection width w in [0, 1, 2] (narrow, medium, wide)."""
from config import *
from run.train import train
from run.plot import LOGS
from run.experiments import STEPS, run_all
from metrics.styles import *

data = BANK(200)
shade = {0: dark_blue, 1: light_blue, 2: blue}
registry = {f'QGK (g={g}, w={w})': (QGK(2, STEPS, groups=g, w=w), train, {}, (shade[w], True, False))
            for g in [2, 4, 15] for w in [0, 1, 2]}

if __name__ == '__main__': run_all(data, registry, path=f"{LOGS}/ablation")
