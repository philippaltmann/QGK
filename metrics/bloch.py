import torch as th
import numpy as np
import matplotlib.pyplot as plt
from metrics.styles import *

def paulis(n):
  """Generate X, Y, Z Pauli matrices for n qubits."""
  # Define single-qubit Pauli matrices
  X = np.array([[0, 1], [1, 0]], dtype=complex)
  Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
  Z = np.array([[1, 0], [0, -1]], dtype=complex)
  I = 3*(np.eye(2, dtype=complex),); P = [X,Y,Z]
  call = lambda M,i,k: M if k==n else call([np.kron(m,p) for m,p in zip(M,P if i==k else I)],i,k+1)
  return np.array([call([1,1,1],i,0) for i in range(n)])[::-1]


def make_3d(fig, i, eta, frame_width=1, frame_color="gray"):
  ax = fig.add_subplot(1, eta, i + 1, projection="3d")
  span = np.linspace(-1.0, 1.0, 2)
  ax.plot(span, 0 * span, zs=0, zdir="z", label="X", lw=frame_width, color=frame_color)
  ax.plot(0 * span, span, zs=0, zdir="z", label="Y", lw=frame_width, color=frame_color)
  ax.plot(0 * span, span, zs=0, zdir="y", label="Z", lw=frame_width, color=frame_color)
  ax.set_axis_off()
  ax.set_xlim3d(-0.7, 0.7)
  ax.set_ylim3d(-0.7, 0.7)
  ax.set_zlim3d(-0.7, 0.7)
  ax.set_box_aspect((1, 1, 1))
  ax.grid(False)
  return ax


def plot_sphere(ax, part, sphere_color="#FFDDDD", sphere_alpha=0.2, frame_width=1, frame_color="gray", frame_alpha=0.2):
  u_angle = np.linspace(0, np.pi, 25) if part=='back' else np.linspace(-np.pi, 0, 25)
  v_angle = np.linspace(0, np.pi, 25)
  x_dir = np.outer(np.cos(u_angle), np.sin(v_angle))
  y_dir = np.outer(np.sin(u_angle), np.sin(v_angle))
  z_dir = np.outer(np.ones(u_angle.shape[0]), np.cos(v_angle))
  ax.plot_surface(x_dir, y_dir, z_dir, rstride=2, cstride=2, color=sphere_color, linewidth=0, alpha=sphere_alpha)
  # wireframe
  ax.plot_wireframe(x_dir, y_dir, z_dir, rstride=5, cstride=5, color=frame_color, alpha=frame_alpha)
  # equator
  ax.plot(1.0 * np.cos(u_angle), 1.0 * np.sin(u_angle), zs=0, zdir="z", lw=frame_width, color=frame_color)
  ax.plot(1.0 * np.cos(u_angle), 1.0 * np.sin(u_angle), zs=0, zdir="x", lw=frame_width, color=frame_color)


def add_labels(ax, title, font_size):
  opts = { "fontsize": font_size, "color": 'black', "horizontalalignment": "center", "verticalalignment": "center"}
  ax.text(0, -1.2, 0, "$x$", **opts); ax.text(0, 1.2, 0, "", **opts)
  ax.text(1.2, 0, 0, "$y$", **opts); ax.text(-1.2, 0, 0, "", **opts)
  ax.text(0, 0, 1.2, r"$\left|0\right>$", **opts)
  ax.text(0, 0, -1.2, r"$\left|1\right>$", **opts)
  ax.set_title(title, fontsize=font_size, y=1.08)



  

import numpy as np

import numpy as np


def bloch_coords(objects, pauli=None, mode='auto', normalize_generators=False):
  """
  Convert quantum states or Hermitian operators to Bloch coordinates.

  Parameters
  ----------
  objects : torch.Tensor or np.ndarray
      Supported shapes:
      - states:     [N, d]
      - generators: [N, d, d]
      Also accepts a single object:
      - state:      [d]
      - generator:  [d, d]

  pauli : np.ndarray, optional
      Shape [3, d, d], e.g. paulis(...)[qubit]

  mode : str
      One of:
      - 'auto'       : infer from array shape
      - 'states'     : treat input as state vectors
      - 'generators' : treat input as Hermitian operators

  normalize_generators : bool
      If True, generator vectors are normalized to unit length before plotting.

  Returns
  -------
  coords : np.ndarray
      Shape [N, 3], using the same axis convention as plot_bloch:
      x_plot = data[1], y_plot = -data[0], z_plot = data[2]
  """
  if pauli is None:
    pauli = paulis(0)[0]

  if hasattr(objects, "detach"):
    objects = objects.detach().cpu().numpy()
  else:
    objects = np.asarray(objects)

  objects = np.asarray(objects, dtype=complex)

  # Accept single state [d] or single operator [d,d]
  if objects.ndim == 1:
    objects = objects[None, :]
  elif objects.ndim == 2 and objects.shape[0] == objects.shape[1] and mode in ['auto', 'generators']:
    if mode == 'auto':
      objects = objects[None, :, :]
  elif objects.ndim not in [2, 3]:
    raise ValueError(f"Unsupported input shape {objects.shape}")

  # Infer mode
  if mode == 'auto':
    if objects.ndim == 2:
      mode = 'states'
    elif objects.ndim == 3:
      mode = 'generators'
    else:
      raise ValueError(f"Could not infer mode from shape {objects.shape}")

  coords = []

  if mode == 'states':
    for state in objects:
      state = np.asarray(state, dtype=complex)
      rho = np.outer(state, np.conj(state))
      data = np.real([np.trace(P @ rho) for P in pauli])
      coords.append([np.real(data[1]), -np.real(data[0]), np.real(data[2])])

  elif mode == 'generators':
    for H in objects:
      H = np.asarray(H, dtype=complex)
      # Pauli coefficients of the Hermitian operator
      data = np.real([0.5 * np.trace(H @ P) for P in pauli])
      coord = np.asarray([np.real(data[1]), -np.real(data[0]), np.real(data[2])], dtype=float)

      if normalize_generators:
        norm = np.linalg.norm(coord)
        if norm > 1e-12:
          coord = coord / norm

      coords.append(coord)

  else:
    raise ValueError(f"Unknown mode '{mode}'. Use 'auto', 'states', or 'generators'.")

  return np.asarray(coords, dtype=float)


def plot_bloch(
  ax,
  objects,
  labels=None,
  pauli=None,
  font_size=16,
  point_size=16,
  title='',
  style='points',
  line_length=0.12,
  line_width=1.5,
  arrow_length_ratio=0.12,
  alpha=1.0,
  mode='auto',
  normalize_generators=False,
  colors=None,
):
  """
  Plot Bloch states or generators with different marker styles.

  Parameters
  ----------
  objects : array-like
      states [N,d] or generators [N,d,d]

  mode : str
      'auto', 'states', or 'generators'

  style : str
      One of:
      - 'points'
      - 'arrows'
      - 'points+lines'

  normalize_generators : bool
      Normalize generator Bloch vectors to unit length before plotting.

  colors : list-like, optional
      Explicit colors for each object. Overrides label coloring.
  """
  plot_sphere(ax, 'back')
  if pauli is None:
    pauli = paulis(0)[0]

  coords = bloch_coords(
    objects,
    pauli=pauli,
    mode=mode,
    normalize_generators=normalize_generators,
  )

  if labels is not None and hasattr(labels, "detach"):
    labels = labels.detach().cpu().numpy()

  for i, (x, y, z) in enumerate(coords):
    if colors is not None:
      color = colors[i]
    else:
      color = 'b' if labels is None else (green if labels[i] == 1 else blue)

    if style == 'points':
      ax.scatter(
        x, y, z,
        s=point_size,
        alpha=alpha,
        edgecolor=None,
        zdir="z",
        color=color,
        marker='.'
      )

    elif style == 'arrows':
      ax.quiver(
        0.0, 0.0, 0.0,
        x, y, z,
        color=color,
        linewidth=line_width,
        alpha=alpha,
        arrow_length_ratio=arrow_length_ratio,
        normalize=False,
      )

    elif style == 'points+lines':
      norm = np.sqrt(x*x + y*y + z*z)
      if norm > 1e-12:
        ux, uy, uz = x / norm, y / norm, z / norm
        x0, y0, z0 = x - line_length * ux, y - line_length * uy, z - line_length * uz
      else:
        x0, y0, z0 = x, y, z

      ax.plot(
        [x0, x], [y0, y], [z0, z],
        color=color,
        linewidth=line_width,
        alpha=alpha,
      )
      ax.scatter(
        x, y, z,
        s=point_size,
        alpha=alpha,
        edgecolor=None,
        zdir="z",
        color=color,
        marker='.'
      )

    else:
      raise ValueError(f"Unknown style '{style}'. Use 'points', 'arrows', or 'points+lines'.")

  plot_sphere(ax, 'front')
  add_labels(ax, title, font_size)

def plot_states(states, labels=None, figsize=None, **kwargs):
  eta = int(np.log(states.size(-1)) / np.log(2))
  if figsize is not None: width, height = figsize; width *= eta
  else: width, height = plt.figaspect(1 / eta)
  fig = plt.figure(figsize=(width, height))
  [plot_bloch(make_3d(fig, i, eta), states, labels, pauli, title=f'qubit {i}', **kwargs) for i, pauli in enumerate(paulis(eta))]
  return fig


def plot_kernel(kernel, X, y=None, **kwargs):
  with th.no_grad(): states = kernel.evolve(X)
  if y is not None: kwargs['point_size']=50
  return plot_states(states, y, **kwargs)


if __name__ == '__main__':
    from kernels import QGK
    eta = 1
    for groups in [1,2,3]:
      geqk = QGK(eta, groups)
      n_shots = 1000
      X = 2*th.rand(n_shots, groups)-1
      states = geqk.evolve(X)
      fig = plot_states(states)
      fig.savefig(f'{f"plots/analysis/GeQK-{eta}-{groups}"}.pdf')



import numpy as np
import torch as th
import matplotlib.pyplot as plt




def plot_bloch_with_boundary(
    ax,
    train_states,
    boundary_states,
    labels=None,
    pauli=None,
    title='',
    point_size=40,
    boundary_point_size=8,
    font_size=16,
):
    plot_sphere(ax, 'back')
    if pauli is None:
        pauli = paulis(1)[0]

    # training points
    pts = bloch_coords(train_states, pauli)
    if labels is None:
        colors = ['b'] * len(pts)
    else:
        labels_np = labels.detach().cpu().numpy() if th.is_tensor(labels) else np.asarray(labels)
        colors = [green if y == 1 else blue for y in labels_np]

    ax.scatter(
        pts[:, 0], pts[:, 1], pts[:, 2],
        s=point_size, alpha=1.0, color=colors, marker='.'
    )

    # boundary points
    if boundary_states is not None and len(boundary_states) > 0:
        bpts = bloch_coords(boundary_states, pauli)
        ax.scatter(
            bpts[:, 0], bpts[:, 1], bpts[:, 2],
            s=boundary_point_size, alpha=0.9, color='black', marker='.'
        )

    plot_sphere(ax, 'front')
    add_labels(ax, title, font_size)


def plot_svc_decision_boundary_on_bloch(
    model,
    kernel,
    X_train,
    y_train=None,
    grid_size=250,
    padding=0.25,
    boundary_eps=0.03,
    max_boundary_points=5000,
    figsize=(8, 4),
):
    """
    Plot the SVC decision boundary in Bloch space.

    Assumes X_train is 2D input data, i.e. shape [N, 2].
    The boundary is approximated by a dense input-space grid and selecting
    points with |decision_function| <= boundary_eps.
    """
    X_np = X_train.detach().cpu().numpy() if th.is_tensor(X_train) else np.asarray(X_train)
    assert X_np.shape[1] == 2, "This helper currently assumes 2D input features."

    # grid in original input space
    x_min, x_max = X_np[:, 0].min(), X_np[:, 0].max()
    y_min, y_max = X_np[:, 1].min(), X_np[:, 1].max()
    dx = x_max - x_min
    dy = y_max - y_min

    xx, yy = np.meshgrid(
        np.linspace(x_min - padding * dx, x_max + padding * dx, grid_size),
        np.linspace(y_min - padding * dy, y_max + padding * dy, grid_size),
    )
    grid_np = np.c_[xx.ravel(), yy.ravel()]

    # decision values on the grid
    decision = model.decision_function(grid_np).reshape(xx.shape)

    # near-boundary points in input space
    mask = np.abs(decision) <= boundary_eps
    boundary_np = np.c_[xx[mask], yy[mask]]

    if len(boundary_np) > max_boundary_points:
        idx = np.random.choice(len(boundary_np), max_boundary_points, replace=False)
        boundary_np = boundary_np[idx]

    # evolve training points and boundary points
    X_tensor = X_train if th.is_tensor(X_train) else th.tensor(X_train, dtype=th.float64)
    boundary_tensor = th.tensor(boundary_np, dtype=X_tensor.dtype)

    with th.no_grad():
        train_states = kernel.evolve(X_tensor)
        boundary_states = kernel.evolve(boundary_tensor)

    eta = int(np.log2(train_states.shape[-1]))
    fig = plt.figure(figsize=figsize)

    for i, pauli in enumerate(paulis(eta)):
        ax = make_3d(fig, i, eta)
        plot_bloch_with_boundary(
            ax=ax,
            train_states=train_states,
            boundary_states=boundary_states,
            labels=y_train,
            pauli=pauli,
            title=f'qubit {i}',
            point_size=50,
            boundary_point_size=8,
        )

    return fig