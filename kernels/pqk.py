from typing import Optional
import torch as th
import numpy as np

from torch.optim import Adam, SGD

import torchquantum as tq
import torchquantum.functional as tqf
from kernels.base import BQK

from torchquantum.plugin.qiskit import op_history2qiskit
from qiskit import transpile

from qiskit_ibm_runtime.fake_provider import FakeAlgiers, FakeOslo, FakeQuitoV2, FakeLondonV2, FakeFez

from qiskit.quantum_info import SparsePauliOp
from qiskit_ibm_runtime import EstimatorV2 as Estimator  # Runtime primitive


def _single_qubit_pauli_op(n_qubits: int, qubit: int, pauli: str) -> SparsePauliOp:
    """
    Build an n-qubit Pauli operator with `pauli` acting on `qubit` and I elsewhere.
    Qiskit Pauli label ordering is q_{n-1} ... q_0, so index is (n-1-qubit).
    """
    label = ["I"] * n_qubits
    label[n_qubits - 1 - qubit] = pauli
    return SparsePauliOp("".join(label))


I = np.array([[1, 0], [0, 1]], dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)

# Bloch-vector features to One-Reduced-Density-Matrix
def ONE_RDM(bloch_vector: np.ndarray) -> np.ndarray:
    """xyz shape: (n_qubits, 3) -> rho shape: (n_qubits, 2, 2), complex."""
    return np.stack([0.5 * (I + x * X + y * Y + z * Z) for x, y, z in bloch_vector], axis=0)




def one_qubit_paulis(states, eta):
  """Exact single-qubit expectation values (<X_j>, <Y_j>, <Z_j>) for every qubit j from batched statevectors
  (torchquantum order, wire j = axis j), shape (batch, eta, 3), from the reduced density matrices rho_j."""
  psi = states.reshape(states.shape[0], *[2] * eta)
  out = []
  for j in range(eta):
    a = psi.movedim(j + 1, 1).reshape(states.shape[0], 2, -1)
    rho = a @ a.conj().transpose(1, 2)
    out.append(th.stack([2 * rho[:, 0, 1].real, 2 * rho[:, 1, 0].imag, (rho[:, 0, 0] - rho[:, 1, 1]).real], dim=-1))
  return th.stack(out, dim=1)


class PQK(BQK):

  def __init__(self, eta:int, inputs:int, n_trotter:int=10, mode='fidelity', 
               verbose:bool=False) -> None:
    """ Projected Quantum Kernel (https://www.tensorflow.org/quantum/tutorials/quantum_data)
        eta (int): number of qubits
        inputs (int): input dimension (sigma), defaults to 1/2 of the available groups
        n_trotter (int): Number of trotter steps (defaults to 10), comparable to reuploading layers
        mode (str): projector | fidelity | simulation (mode of kernel computation)
          fidelity: RBF kernel on the one-qubit reduced density matrices (batched, einsum)
          projector is executed using bmm and might be slower for batched inputs
        verbose (bool): print training progress, defaults to True"""
    if eta < 2: eta = 2; print("PQK requires at least 2 qubits")
    super().__init__(eta, inputs, mode=mode, verbose=verbose); self.n_trotter = n_trotter
    random_rots = 4 * th.rand(self.eta, 3) - 2
    self.register_buffer("random_rots", random_rots)


  def simulate(self, device, dry_run):
    circ = op_history2qiskit(self.eta, device.op_history)

    transpiled_circ = transpile(circ, backend=self.backend, optimization_level=self.optimization_level)
    self.depths.append(transpiled_circ.depth())
    if hasattr(self, 'twoq'): self.twoq.append(sum(1 for ins in transpiled_circ.data if ins.operation.num_qubits == 2))

    if dry_run: return th.zeros((1,3,self.eta,))

    # 1) Build observables: X_j, Y_j, Z_j for each qubit j
    observables = []
    for j in range(self.eta):
        observables.append(_single_qubit_pauli_op(self.eta, j, "X"))
        observables.append(_single_qubit_pauli_op(self.eta, j, "Y"))
        observables.append(_single_qubit_pauli_op(self.eta, j, "Z"))

    # 2) Ensure observable layout matches transpiled circuit (important when transpilation assigns a layout)
    # apply_layout is recommended in IBM docs/examples for ISA circuits. (https://quantum.cloud.ibm.com/docs/api/qiskit-ibm-runtime/estimator-v2)
    if getattr(transpiled_circ, "layout", None) is not None:
        observables = [obs.apply_layout(transpiled_circ.layout) for obs in observables]

    # Batched mode (see kernel): collect the pubs and run all samples in one Estimator call
    if getattr(self, '_collect', None) is not None:
      self._collect.append([(transpiled_circ, obs) for obs in observables]); return th.zeros((self.eta, 3))

    # 3) Run Runtime Estimator on the *transpiled* circuit
    estimator = Estimator(mode=self.backend, options={"default_shots": int(self.shots)})
    pubs = [(transpiled_circ, obs) for obs in observables]
    job = estimator.run(pubs)
    res = job.result()

    # Each pub_result has .data.evs (expectation values)
    evs = np.array([res[k].data.evs for k in range(len(pubs))], dtype=float)  # shape (3*eta,)
    xyz = evs.reshape(self.eta, 3)  # (eta, 3) = (⟨X⟩,⟨Y⟩,⟨Z⟩) per qubit

    return th.from_numpy(xyz)


  def evolve(self, data, get_features=False, dry_run=False):
    """Init device and evolve the data, supporting batched execution in fidelity mode.
    Apply PQK embedding to QuantumDevice qdev. This assumes that x already encodes the 
        (possibly PCA-compressed and rescaled) classical_source, flattened across all trotter steps.
    Args: data: tensor of shape (batch_size, D) where D = 3 * eta * n_trotter
    get_features: return 1-reduced density matrix for all qubits, otherwise return state"""
    data = data if th.is_tensor(data) else th.tensor(data)
    assert data.shape[1] == self.eta - 1, f"PQK expects {self.eta - 1}-dim input, got {data.shape[1]}. (eta={self.eta}, n_trotter={self.n_trotter})"

    qc = tq.QuantumDevice(self.eta, bsz=data.shape[0], record_op=True)

    # 1) Fixed random wall
    [tqf.rx(qc, j, self.random_rots[j, 0]) for j in range(self.eta)]
    [tqf.ry(qc, j, self.random_rots[j, 1]) for j in range(self.eta)]
    [tqf.rz(qc, j, self.random_rots[j, 2]) for j in range(self.eta)]
        
    # 2) Repeat V block n_trotter times with different slices of x
    for t in range(self.n_trotter):
      for k in range(self.eta - 1):
        theta_k = data[:, k] / self.n_trotter
        tqf.rxx(qc, wires=[k, k+1], params= theta_k)
        tqf.ryy(qc, wires=[k, k+1], params= theta_k)
        tqf.rzz(qc, wires=[k, k+1], params= theta_k)
      
    if self.mode == 'simulation': return self.simulate(qc, dry_run)

    if not get_features: return qc.get_states_1d() # defaults to True, just for 
    return one_qubit_paulis(qc.get_states_1d(), self.eta)


  def kernel(self, A:th.tensor, B:th.tensor, gamma=1.0, dry=False, dry_run=False):
    """ Computes K[i,j] = exp( -gamma * ||x_i - x_j||^2 ).
        dry: skip quantum projection 
        dry_run: Only compile circuit (e.g. for depth), skips simulation."""
    if not dry:
      if self.mode == 'simulation':
        # Noisy projected features: one circuit per sample, all samples in one batched Estimator call; features of
        # samples seen before (e.g. the training points of the test and the training kernel) are reused.
        self.depths = []
        if not hasattr(self, '_proj_cache') or dry_run: self._proj_cache = {}
        key = lambda x: x.detach().cpu().numpy().tobytes()
        AB = th.cat([A, B]); todo = {}
        for x in AB:
          if key(x) not in self._proj_cache: todo.setdefault(key(x), x)
        self._collect = []
        try:
          for x in todo.values(): self.evolve(x[None, :], True, dry_run)
          if dry_run: return self.depths
          if todo:
            estimator = Estimator(mode=self.backend, options={"default_shots": int(self.shots)})
            res = estimator.run([pub for pubs in self._collect for pub in pubs]).result()
            evs = np.array([r.data.evs for r in res], dtype=float).reshape(len(todo), self.eta * 3)
            for k, v in zip(todo.keys(), evs): self._proj_cache[k] = th.from_numpy(v).float()
        finally: self._collect = None
        projected = th.stack([self._proj_cache[key(x)] for x in AB])
        A, B = th.split(projected, [A.shape[0], B.shape[0]])

      else: 
        A = self.evolve(A, True).reshape(-1, self.eta * 3).float()
        B = self.evolve(B, True).reshape(-1, self.eta * 3).float()
    gamma = gamma / A.shape[1]
    return th.exp(-gamma * th.cdist(A, B) ** 2).float()


if __name__ == '__main__':
  # Minimal usage example: evaluate the kernel on moons and report the test accuracy.
  from config import *
  from run.train import fit, execute
  metrics, kernel, D, cfg = execute({**MOONS(100), **PQK(3)}, [42], fit)
  acc = metrics['Test/Accuracy']; print(f"Test accuracy: {acc.reshape(len(acc), -1)[:, -1]}")
