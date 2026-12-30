"""Grouping ablation (appendix): MNIST (n=1000), eta=4. Number of VGGs g in [16, 51, 255] (linear/quadratic, exponential (Eq. 2),
all generators) and projection width w in [0, 1, 4] (narrow, medium, wide)."""
from config import *
from run.train import train
from run.plot import LOGS
from run.experiments import STEPS, run_all
from metrics.styles import *

data = MNIST10(1000)
shade = {0: dark_blue, 1: light_blue, 4: blue}
registry = {f'QGK (g={g}, w={w})': (QGK(4, STEPS, groups=g, w=w), train, {}, (shade[w], True, False))
            for g in [16, 51, 255] for w in [0, 1, 4]}

if __name__ == '__main__': run_all(data, registry, path=f"{LOGS}/ablation")
