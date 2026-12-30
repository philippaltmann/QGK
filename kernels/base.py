import os
from typing import Optional
import warnings
import torch as th
import numpy as np
import torchquantum as tq

from torchquantum.plugin.qiskit import op_history2qiskit
from qiskit import transpile
from tqdm import tqdm
import io,contextlib
from torch.optim import Adam, SGD


class BQK(tq.QuantumModule):

  def __init__(self, eta:int, inputs:int, mode='fidelity', intial_state:float=0.0, verbose:bool=True) -> None:
    """BaseQuantumKernel Class Args:  
      eta (int): number of qubits
      mode (str): projector | fidelity | simulation (mode of kernel computation)
        fidelity supports batched execution and is executed using einsum
        projector is executed using bmm and might be slower for batched inputs
      inputs (int): input dimension (sigma), defaults to 1/2 of the available groups
      initial_state (th.tensor): initial state of the quantum device, defaults to ground state
      verbose (bool): print training progress, defaults to True"""
    super().__init__()
    self.eta = eta
    self.device = tq.QuantumDevice(n_wires=eta)
    self.inital_state = th.tensor([[intial_state]* 2 ** self.eta], dtype=th.complex64)
    self.verbose = verbose
    self.mode = mode
    self.inputs = inputs
    self.calls = 0

    # Noisy simulation (mode='simulation', see run/train.py: simulate_kernel)
    self.backend = None          # fake IBM backend, set by the caller (IBM Heron r2, FakeFez)
    self.shots = 8192            # shots per kernel circuit (shot-noise sd <= 0.006 per kernel entry)
    self.optimization_level = 3  # transpiler level 3 merges U(b)^dagger U(a) into one block and re-synthesises it
    self.compile = 'unitary'     # 'unitary': compile the embedding circuits as defined; 'state': compile the embedded
                                 # states, S_b^dagger S_a with S_x = StatePreparation(psi(x)) (same kernel value, far
                                 # fewer gates for eta >= 3; each S_x depends on its own sample only)
    self.depths = []; self.twoq = []
    self._sim = None


  def process(self, data, inverse=False):
    """Process the supplied data using self.device when using project mode"""
    raise NotImplementedError("Please Implement this method")
  

  def evolve(self, data):
    """Init device and evolve the data, supporting batched execution in fidelity mode"""
    raise NotImplementedError("Please Implement this method")
  

  def project(self, a, b):
    self.device = tq.QuantumDevice(n_wires=self.eta, record_op=True)
    self.process(a); self.process(b, inverse=True)
    state = self.device.get_states_1d().view(-1)
    return th.abs(state[0]**2)
      

  def kernel(self, A:th.tensor, B:th.tensor, dry_run:bool=False):
    """Compute the kernel of batch inputs A and B with dim [batchsize, inputs]"""
    if self.mode == 'projector': 
      return th.tensor([[self.project(a,b) for b in B] for a in A])

    elif self.mode == 'fidelity': 
      return th.abs(th.matmul(
          self.evolve(A), 
          self.evolve(B).conj().transpose(0, 1)
        )) ** 2
    elif self.mode == 'simulation':
      return self.simulate_kernel(A, B, dry_run=dry_run)
    else: assert False, f'{self.mode} not supported'


  def circuit(self, a, b):
    """Qiskit circuit <0| U(b)^dagger U(a) |0> (incl. state preparation) with final measurement of all qubits."""
    self.device = tq.QuantumDevice(n_wires=self.eta, record_op=True)
    self.process(a); self.process(b, inverse=True)
    with contextlib.redirect_stdout(io.StringIO()):
      with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        circ = op_history2qiskit(self.eta, self.device.op_history)
    circ.measure_all()
    return circ


  def state(self, x):
    """Embedded state psi(x) in qiskit (little-endian) qubit order, from the noise-free fidelity-mode evolution."""
    mode = self.mode; self.mode = 'fidelity'
    try: v = self.evolve(x.view(1, -1)).detach().cpu().numpy().reshape(-1).astype(complex)
    finally: self.mode = mode
    v = v.reshape([2] * self.eta).transpose(list(range(self.eta))[::-1]).reshape(-1)
    return v / np.linalg.norm(v)


  def state_circuit(self, sa, sb):
    """Kernel circuit S_b^dagger S_a |0> with S_x = StatePreparation(psi(x)); P(0...0) = |<psi(b)|psi(a)>|^2."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation
    c = QuantumCircuit(self.eta)
    c.append(StatePreparation(sa), range(self.eta)); c.append(StatePreparation(sb).inverse(), range(self.eta))
    c.measure_all()
    return c


  def simulator(self):
    if self._sim is None or getattr(self, '_sim_backend', None) is not self.backend:
      from qiskit_aer import AerSimulator
      self._sim = AerSimulator.from_backend(self.backend); self._sim_backend = self.backend
    return self._sim


  def simulate_kernel(self, A, B, dry_run=False, chunk=2000):
    """Noisy hardware simulation of the kernel matrix (mode='simulation').
    All circuits are transpiled to the backend's native gates and coupling map (so that the backend noise model, which
    attaches errors to native gates, acts on the executed circuit) and run in batches on AerSimulator.from_backend.
    For A is B (training kernel), only the upper triangle incl. the diagonal is simulated and mirrored."""
    assert self.backend is not None, "Simulation mode requires a backend"
    sym = A is B
    pairs = [(i, j) for i in range(A.shape[0]) for j in range(B.shape[0]) if not (sym and j < i)]
    result = th.zeros((A.shape[0], B.shape[0]), dtype=th.float32)
    sim = None if dry_run else self.simulator()
    by_state = self.compile == 'state'
    if by_state:
      with th.no_grad(): SA = [self.state(a) for a in A]; SB = SA if sym else [self.state(b) for b in B]
    for k in tqdm(range(0, len(pairs), chunk), desc=f"Noisy kernel ({len(pairs)} circuits)", disable=dry_run):
      part = pairs[k:k + chunk]
      with th.no_grad():
        circs = [self.state_circuit(SA[i], SB[j]) if by_state else self.circuit(A[i], B[j]) for i, j in part]
      with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        circs = transpile(circs, backend=self.backend, optimization_level=self.optimization_level, seed_transpiler=0)
      for c in circs:
        self.depths.append(c.depth())
        self.twoq.append(sum(1 for ins in c.data if ins.operation.num_qubits == 2))
      if dry_run: continue
      res = sim.run(circs, shots=self.shots).result()
      for n, (i, j) in enumerate(part):
        v = res.get_counts(n).get("0" * self.eta, 0) / self.shots
        result[i, j] = v
        if sym: result[j, i] = v
    if dry_run: return self.depths
    return result


  def forward(self, A:th.tensor, B:Optional[th.tensor]=None): 
    self.calls += 1
    return self.kernel(A, A if B is None else B)
  

  def train(self, X:th.tensor, Y:th.tensor, loss:callable, epochs:int=100, 
            batch_size:Optional[int]=None,  callback:Optional[callable]=None, 
            log_interval:int=20):
    """ Train the kernel using the supplied data and loss function. Args:
      X, Y (th.tensor): input and  data
      loss (callable): loss function
      epochs (int): number of training epochs
      batch_size (int): batch size for training
      callback (callable): callback function for training
      log_interval (int): log interval for training progress"""
    assert self.optimizer, "Optimizer not set"; losses = []
    for ep in range(epochs):
      self.optimizer.zero_grad()
      if batch_size is not None: 
        batch_idx = np.random.choice(list(range(X.size(0))), batch_size)
        X, Y = X[batch_idx], Y[batch_idx]
      losses.append(loss(self, X, Y))
      losses[-1].backward()
      self.optimizer.step()
      if (ep+1)%log_interval==0: 
        if callback is not None: 
          callback(self, losses[-1], ep+1)
        if self.verbose: print(f"KTA {-losses[-1]:.3f} @Step {ep+1}")
    return losses


class BCK(th.nn.Module):
    """A torch-based kernel base class with optional trainable preprocessing."""
    
    def __init__(self, inputs: int, hidden_dims: list[int] = [], compression: float = 1.0,
                 lr=0.01, optimizer: Optional[str] = None, verbose: bool = True, **kwargs):
        """Kernel Args:
        inputs (int): input dimension
        hidden_dims (list): hidden dimensions for preprocessing network, defaults to []
        compression (float): compression factor for feature extractor, defaults to 1.0
        optimizer (str): optimizer for training [Adam, SGD, None], defaults to None
        verbose (bool): print training progress, defaults to True
        """
        super().__init__(**kwargs)
        self.inputs = inputs
        self.compression = compression
        self.optimizer = optimizer
        self.verbose = verbose
        self.calls = 0

        
        # Create preprocessing network
        if self.optimizer == None: self.feature_extractor = th.nn.Identity()
        else: 
            fe_dims = [self.inputs, *hidden_dims, int(round(self.inputs / self.compression))]
            self.feature_extractor = th.nn.Sequential(*[
                layer for i, o in zip(fe_dims[:-1], fe_dims[1:]) 
                for layer in [th.nn.Linear(i, o, dtype=th.float64), th.nn.Tanh()]
            ][:-1])  # Remove last activation
            assert self.optimizer is not None, "Optimizer required for feature extractor"
            self.optimizer = eval(optimizer)(self.feature_extractor.parameters(), lr=lr) 
        self.F = lambda x: x if self.optimizer == None else self.feature_extractor(x)

    def kernel(self, A: th.tensor, B: th.tensor):
       raise NotImplementedError("Please Implement this method")
        

    def forward(self, A: th.tensor, B: Optional[th.tensor] = None):
        """Forward pass through the kernel."""
        self.calls += 1
        if not th.is_tensor(A): A = th.tensor(A)
        if not th.is_tensor(B) and B is not None: B = th.tensor(B)
        A = self.F(A); B = self.F(B) if B is not None else A
        return self.kernel(A,B)
    
    def train(self, X: th.tensor, Y: th.tensor, loss: callable, epochs: int = 100,
                    batch_size: Optional[int] = None, callback: Optional[callable] = None,
                    log_interval: int = 20):
        """Train the kernel using the supplied data and loss function."""
        assert self.optimizer is not None, "Optimizer not set"
        losses = []
        for ep in tqdm(range(epochs)):
            self.optimizer.zero_grad()
            
            if batch_size is not None:
                batch_idx = np.random.choice(list(range(X.size(0))), batch_size)
                X_batch, Y_batch = X[batch_idx], Y[batch_idx]
            else: X_batch, Y_batch = X, Y
            
            loss_val = loss(self, X_batch, Y_batch)
            losses.append(loss_val)
            loss_val.backward()
            self.optimizer.step()
            
            if (ep + 1) % log_interval == 0:
                if callback is not None: callback(self, loss_val, ep + 1)
                if self.verbose: print(f"Loss {loss_val:.6f} @Step {ep + 1}")   
        return losses

