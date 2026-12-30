# Quantum Generator Kernels

[![arXiv](https://img.shields.io/badge/arXiv-2602.00361-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2602.00361)


Reference implementation and experiments for **Quantum Generator Kernels (QGK)**, a quantum kernel family that embeds data through grouped Hermitian generators instead of fixed gate-based feature maps.

![Quantum Generator Kernel Architecture](./QGK.png)

## Core concepts

* **Generators.** The $4^\eta-1$ Pauli strings on $\eta$ qubits span $\mathfrak{su}(2^\eta)$. Every unitary on the register is $\exp(-i\sum_k \theta_k \hat P_k)$ for some coefficients $\theta$.
* **Variational Generator Groups (VGGs).** The generators are partitioned into $g$ groups $\hat H_j=\sum_{k\in G_j}\hat P_k$ (`kernels/vgg.py`). The default number of groups, $g=3\cdot2^\eta-6(\eta \bmod 2)+3$ (15, 51, 93 for $\eta=2,4,5$), gives a dense coverage of the algebra with few coefficients. The projection width $w$ sets how the generators are distributed over the groups (stride rule; $w=\eta$ by default).
* **Embedding.** A sample $x$ is mapped to group coefficients by one affine layer, $\phi(x)=Wx+b$, and embedded as $|\psi(x)\rangle=\exp(-i\sum_j \phi_j(x)\hat H_j)\,H^{\otimes\eta}|0\rangle$. All nonlinearity comes from the quantum feature map.
* **Kernel and training.** The fidelity kernel $k(x,x')=|\langle\psi(x')|\psi(x)\rangle|^2$ is evaluated exactly with batched tensor simulation (torchquantum). $W$ and $b$ are trained by maximising kernel-target alignment (KTA, `metrics/__init__.py`), which selects a task-aligned kernel from the generator-induced family. An SVM is then fit on the kernel matrix.
* **Hardware path.** Kernel circuits $U(x')^\dagger U(x)$ are transpiled to an IBM Heron r2 device model (`FakeFez`, optimisation level 3) and executed on its noise model (`kernels/base.py: simulate_kernel`). For the 4-qubit benchmarks, *state compilation* replaces the dense unitaries by preparation circuits $S(x')^\dagger S(x)$ of the embedded states (same kernel value, 30 instead of ~400 two-qubit gates for $\eta=4$).

## Key results

Test accuracy in % (mean over 8 seeds, 95% Student-t interval). Logs: `logs/<dataset>/`.

| Dataset ($d$, $\eta$, $n$) | QGK | RBF KTA | Linear KTA | MLP | best other quantum kernel |
|---|---|---|---|---|---|
| moons (2, 2, 200) | **96.2 ± 3.7** | 85.6 ± 5.2 | 86.2 ± 4.9 | 81.2 ± 8.6 | QEK 90.6 ± 5.2 |
| circles (2, 2, 200) | **99.4 ± 1.5** | 55.6 ± 12.5 | 36.9 ± 9.7 | 45.0 ± 12.6 | HEE 96.9 ± 2.2 |
| bank (16, 2, 2k) | **82.6 ± 1.5** | 77.6 ± 2.1 | 81.6 ± 2.9 | 67.1 ± 2.0 | HEE Linear 74.4 ± 2.4 |
| MNIST (784, 4, 10k) | **94.6 ± 0.4** | 88.1 ± 0.7 | 90.3 ± 0.4 | 89.3 ± 0.7 | HEE Linear 84.4 ± 1.2 |
| CIFAR-10, DINOv2-B features (768, 4, 10k) | **98.4 ± 0.3** | 96.5 ± 0.6 | 97.8 ± 0.4 | 97.7 ± 0.3 | HEE Linear 97.2 ± 0.6 |

RBF KTA and Linear KTA apply the same KTA-trained affine projection as QGK to a classical kernel. Static RBF and linear kernels, QGK Static, HEE-D, QEK-N and PQK are in the logs and in the appendix of the paper.

Noisy simulation on `FakeFez` ($n=200$, 8192 shots; SVM fit on the noise-free training kernel, evaluated on the noisy test kernel). Logs: `logs/simulation/<dataset>/`.

| Dataset | QGK | QEK-N | NQE | HEE | PQK |
|---|---|---|---|---|---|
| moons | **96.2** | 86.2 | 85.6 | 89.4 | 82.5 |
| circles | **98.1** | 73.1 | 58.7 | 96.2 | 78.1 |
| bank | **70.0** | 60.6 | 65.6 | 59.4 | 56.2 |
| MNIST | **78.8** | 15.0 | 51.9 | 30.6 | 9.4 |
| CIFAR-10 | **93.8** | 10.0 | 81.2 | 85.6 | 64.4 |

All fidelity kernels stay within 2.6 points of their noise-free accuracy on the same data; PQK, whose circuits are not state-compiled, loses up to 10 points. Fitting the SVM on the noisy training kernel and global depolarising-noise mitigation (Hubregtsen et al., 2022) are logged as well (`Simulation/AccuracyFull*`, `Simulation/*Mitigated`).

## Installation

The environment is a [uv](https://docs.astral.sh/uv/) project (Python 3.10):

```bash
uv sync                                   # creates .venv and installs this repository in editable mode
uv run python run/all.py --get-bank       # downloads data/bank-full.csv (UCI Bank Marketing)
```

Main dependencies: [torchquantum](https://github.com/mit-han-lab/torchquantum) v0.2.0 (tensor simulation), `qiskit` 1.4, `qiskit-aer`, `qiskit-ibm-runtime` (transpilation and noisy simulation), `scikit-learn`, `torch`. MNIST is downloaded from OpenML on first use. The CIFAR-10 features are cached in `data/cifar_features/`; `run/all.py` extracts missing ones with `tools/extract_features.py` (needs `transformers`, installed on the fly by `uv run --with`; DINOv3 is gated and needs `huggingface-cli login`).

## Repository layout

| Path | Content |
|---|---|
| `kernels/` | QGK (`qgk.py`, `vgg.py`), the shared kernel base with noisy simulation (`base.py`), and the baselines QEK, NQE, HEE, PQK, RBF, Linear, MLP (`baseline.py`) |
| `config/` | Dataset (`data.py`) and method (`kernels.py`) configurations |
| `data/` | Dataset loaders (moons, circles, bank, MNIST, CIFAR-10 features) |
| `run/experiments.py` | Method registry and resumable runner shared by all experiment scripts |
| `run/<k>-<dataset>.py` | Main benchmarks (Table 1, Fig. 3) |
| `run/simulation/` | Noisy simulation of all quantum kernels, with the classical methods as noise-free reference on the same data (Table 1, appendix) |
| `run/ablation/` | Grouping ablation (moons, bank, MNIST) and CIFAR-10 feature-extractor sweep (appendix) |
| `run/all.py` | Runs everything, or selected steps |
| `run/plot.py` | Training curves and LaTeX tables from the logs |
| `metrics/` | Kernel analyses (scaling, entanglement, expressibility, complexity, compiled depth, grouping, data plots) and KTA |
| `tools/extract_features.py` | Frozen image features for CIFAR-10 (DINOv2-S/B, SigLIP2-B, DINOv3-S) |

## Reproducing the results

```bash
uv run python run/all.py --list                       # steps with approximate runtimes (Apple M5 Pro)
uv run python run/all.py                              # everything, ~30 h
uv run python run/all.py --only main                  # selected steps (substring match)
uv run python run/all.py --only simulation --methods PQK
```

Each script can also be run directly, for all or selected methods (`--list` shows the labels):

```bash
uv run python run/3-bank.py                           # all methods, 8 seeds
uv run python run/3-bank.py "QGK (ours)" "RBF KTA"
uv run python run/simulation/3-bank.py --full         # also simulate the training kernel
```

Runs resume: results are written after every seed to `logs/<dataset>/<method>.json`, together with the trained kernel of each seed (`checkpoints/<method>/seed<k>.pt`); noisy simulations additionally store the noisy and ideal kernel matrices (`noisy_kernels/<method>/seed<k>.npz`), so other protocols or mitigation schemes can be evaluated without re-simulating. Finished seeds are skipped, so an interrupted command can simply be started again.

| Result | Command | Logs |
|---|---|---|
| Table 1 (noise-free), Fig. 3 | `run/all.py --only main` | `logs/{moons,circles,bank,mnist10,cifar_features10}/` |
| Table 1 (noisy), appendix simulation table | `run/all.py --only simulation` | `logs/simulation/<dataset>/` |
| Appendix: grouping ablation | `run/all.py --only grouping` | `logs/ablation/<dataset>/` |
| Appendix: CIFAR-10 extractor sweep | `run/all.py --only cifar-features` | `logs/ablation/cifar_features/<extractor>/` |

Figures and tables from the logs:

```bash
for ds in moons circles bank cifar_features10 mnist10; do uv run python run/plot.py $ds; done   # plots/training/*-p.pdf, Legend.pdf
uv run python run/plot.py bank simulation                 # noisy-simulation table
uv run python run/plot.py bank ablation                   # grouping-ablation table
```

Kernel analyses (Fig. 2 and appendix):

```bash
uv run python metrics/1-scaling.py
uv run python metrics/2-entanglement.py
uv run python metrics/3-expressibility.py
uv run python metrics/4-complexity.py                     # also prints the operation-count table
uv run python metrics/5-depth.py                          # compiled depth / two-qubit gates on FakeFez
uv run python metrics/6-grouping.py entanglement          # also: expressibility, depth
uv run python metrics/7-groupsize.py
uv run python metrics/0-projection.py                     # generator / VGG heatmaps
uv run python metrics/8-data.py                           # synthetic data at different noise levels
uv run python metrics/G-kernel_surface.py                 # learned kernel surfaces
```

## Settings

* 90/10 train/test split, eight seeds (data split, sampling and initialisation), 100 full-batch Adam epochs with learning rate $10^{-(\eta-1)}$ for KTA, 95% Student-t intervals.
* Inputs are min-max scaled to $[0,1]$. MNIST uses raw pixels; CIFAR-10 uses frozen DINOv2 ViT-B/14 CLS features (class-balanced subsets).
* KTA target $T=yy^\top$ with $y\in\{0,1\}$ for binary tasks, the same-class indicator for 10 classes.
* RBF kernels use $\gamma=1/d$ of the raw input. The MLP has one hidden layer of width $g$ (none on CIFAR-10).
* HEE and HEE-D use PCA to $\eta$ features (HEE Linear replaces the PCA by the affine projection); PQK uses $\eta+1$ qubits on $\eta$ PCA features; NQE learns its embedding with an MLP of width $g$.
