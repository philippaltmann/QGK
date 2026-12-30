import numpy as np
from bloch import paulis, plot_sphere, add_labels, green, blue, red, make_3d

def _as_numpy(x):
  if hasattr(x, "detach"):
    return x.detach().cpu().numpy()
  return np.asarray(x)


def _normalize(v, eps=1e-12):
  v = np.asarray(v, dtype=float)
  n = np.linalg.norm(v)
  if n < eps:
    return v
  return v / n


def _slerp(u, v, t, eps=1e-12):
  """
  Spherical linear interpolation between two 3D vectors on/inside the Bloch ball.
  Uses normalized directions and linearly interpolates radii.
  """
  u = np.asarray(u, dtype=float)
  v = np.asarray(v, dtype=float)

  ru = np.linalg.norm(u)
  rv = np.linalg.norm(v)

  if ru < eps and rv < eps:
    return np.zeros(3)

  # direction interpolation
  if ru < eps:
    du = _normalize(v)
  else:
    du = u / ru

  if rv < eps:
    dv = _normalize(u)
  else:
    dv = v / rv

  dot = np.clip(np.dot(du, dv), -1.0, 1.0)

  if abs(dot - 1.0) < 1e-8:
    d = _normalize((1 - t) * du + t * dv)
  elif abs(dot + 1.0) < 1e-8:
    # antipodal fallback
    ortho = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(du, ortho)) > 0.9:
      ortho = np.array([0.0, 1.0, 0.0])
    w = _normalize(np.cross(du, ortho))
    angle = np.pi * t
    d = np.cos(angle) * du + np.sin(angle) * w
  else:
    theta = np.arccos(dot)
    s1 = np.sin((1 - t) * theta) / np.sin(theta)
    s2 = np.sin(t * theta) / np.sin(theta)
    d = s1 * du + s2 * dv

  # interpolate radius separately
  r = (1 - t) * ru + t * rv
  return r * d


def _sphere_path(points, samples_per_segment=24):
  """
  Piecewise spherical interpolation through 3D Bloch vectors.
  Returns a dense path of shape [M, 3].
  """
  points = np.asarray(points, dtype=float)
  if len(points) <= 1:
    return points.copy()

  path = []
  for i in range(len(points) - 1):
    u, v = points[i], points[i + 1]
    ts = np.linspace(0.0, 1.0, samples_per_segment, endpoint=False)
    for t in ts:
      path.append(_slerp(u, v, t))
  path.append(points[-1])
  return np.asarray(path, dtype=float)


def _single_bloch_coords_from_state(state, pauli):
  state = np.asarray(state, dtype=complex)
  rho = np.outer(state, np.conj(state))
  data = np.real([np.trace(P @ rho) for P in pauli])
  return np.asarray([data[1], -data[0], data[2]], dtype=float)


def _single_bloch_coords_from_generator(H, pauli, normalize_generators=False):
  H = np.asarray(H, dtype=complex)
  data = np.real([0.5 * np.trace(H @ P) for P in pauli])
  coord = np.asarray([data[1], -data[0], data[2]], dtype=float)
  if normalize_generators:
    coord = _normalize(coord)
  return coord


def bloch_coords(objects, pauli=None, mode='auto', normalize_generators=False):
  """
  Convert states or generators to Bloch coordinates.

  Supported input:
    - states:     [N, d] or [d]
    - generators: [N, d, d] or [d, d]

  Returns:
    coords: [N, 3]
  """
  if pauli is None:
    pauli = paulis(0)[0]

  objects = _as_numpy(objects).astype(complex)

  if objects.ndim == 1:
    objects = objects[None, :]
  elif objects.ndim == 2 and objects.shape[0] == objects.shape[1] and mode in ['auto', 'generators']:
    if mode == 'auto':
      objects = objects[None, :, :]
  elif objects.ndim not in [2, 3]:
    raise ValueError(f"Unsupported input shape {objects.shape}")

  if mode == 'auto':
    mode = 'states' if objects.ndim == 2 else 'generators'

  coords = []
  if mode == 'states':
    for state in objects:
      coords.append(_single_bloch_coords_from_state(state, pauli))
  elif mode == 'generators':
    for H in objects:
      coords.append(_single_bloch_coords_from_generator(H, pauli, normalize_generators))
  else:
    raise ValueError(f"Unknown mode '{mode}'")

  return np.asarray(coords, dtype=float)


#   """
#   Compute local Bloch coordinates for all qubits of each sample.

#   Parameters
#   ----------

#   Returns
#   -------





def _default_color(i, labels=None):
  if labels is None: return 'b'
  return green if labels[i] == 1 else blue






def _draw_bloch_object(ax, x, y, z, color, style, point_size, line_length, line_width, arrow_length_ratio, alpha):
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
    # full radial line to show projection length
    ax.plot(
      [0.0, x], [0.0, y], [0.0, z],
      color=color,
      linewidth=max(0.5, 0.65 * line_width),
      alpha=alpha * 0.8,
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
  Single-sphere plot for states or generators.
  """
  plot_sphere(ax, 'back')
  if pauli is None:
    pauli = paulis(0)[0]

  coords = bloch_coords(objects, pauli=pauli, mode=mode, normalize_generators=normalize_generators)

  if labels is not None and hasattr(labels, "detach"):
    labels = labels.detach().cpu().numpy()

  for i, (x, y, z) in enumerate(coords):
    color = colors[i] if colors is not None else _default_color(i, labels)
    _draw_bloch_object(ax, x, y, z, color, style, point_size, line_length, line_width, arrow_length_ratio, alpha)

  plot_sphere(ax, 'front')
  add_labels(ax, title, font_size)



#   Parameters
#   ----------
#   states : [N, d]
#       Multi-qubit state vectors.
#   paulis_per_qubit :
#       Output of paulis(eta)
#   connect_qubits : bool
#       Draw a curve through qubit-local Bloch vectors for each sample.
#   connect_style : str
#       'surface' -> piecewise spherical interpolation
#       'straight' -> ordinary 3D polyline
#   label_qubits : bool
#       Add q0, q1, ... labels near each qubit point
#   """



#   n_samples, n_qubits, _ = coords.shape









import numpy as np


def _single_bloch_coords_from_state(state, pauli):
  state = np.asarray(state, dtype=complex)
  rho = np.outer(state, np.conj(state))
  data = np.real([np.trace(P @ rho) for P in pauli])
  return np.asarray([data[1], -data[0], data[2]], dtype=float)


def _single_bloch_coords_from_generator(H, pauli, normalize_generators=False):
  H = np.asarray(H, dtype=complex)
  data = np.real([0.5 * np.trace(H @ P) for P in pauli])
  coord = np.asarray([data[1], -data[0], data[2]], dtype=float)

  if normalize_generators:
    norm = np.linalg.norm(coord)
    if norm > 1e-12:
      coord = coord / norm

  return coord


def multi_bloch_coords(objects, paulis_per_qubit=None, mode='auto', normalize_generators=False):
  """
  Compute Bloch coordinates for all qubits of each sample / generator.

  Parameters
  ----------
  objects :
      Supported shapes:
      - states:     [N, d] or [d]
      - generators: [N, d, d] or [d, d]

  paulis_per_qubit :
      Iterable of length n_qubits, each entry shape [3, d, d]

  mode : str
      'auto', 'states', or 'generators'

  normalize_generators : bool
      Normalize each generator-derived local Bloch vector to unit length.

  Returns
  -------
  coords : np.ndarray
      Shape [N, n_qubits, 3]
  """
  objects = _as_numpy(objects).astype(complex)

  # accept single state [d] or single generator [d,d]
  if objects.ndim == 1:
    objects = objects[None, :]
  elif objects.ndim == 2 and objects.shape[0] == objects.shape[1] and mode in ['auto', 'generators']:
    if mode == 'auto':
      objects = objects[None, :, :]
  elif objects.ndim not in [2, 3]:
    raise ValueError(f"Unsupported input shape {objects.shape}")

  if mode == 'auto':
    mode = 'states' if objects.ndim == 2 else 'generators'

  if paulis_per_qubit is None:
    dim = objects.shape[-1] if mode == 'states' else objects.shape[-1]
    eta = int(np.log2(dim))
    paulis_per_qubit = paulis(eta)

  coords = []
  for obj in objects:
    per_qubit = []
    for pauli in paulis_per_qubit:
      if mode == 'states':
        per_qubit.append(_single_bloch_coords_from_state(obj, pauli))
      elif mode == 'generators':
        per_qubit.append(_single_bloch_coords_from_generator(obj, pauli, normalize_generators))
      else:
        raise ValueError(f"Unknown mode '{mode}'")
    coords.append(per_qubit)

  return np.asarray(coords, dtype=float)


def plot_bloch_multi(
  ax,
  objects,
  labels=None,
  paulis_per_qubit=None,
  font_size=16,
  point_size=22,
  title='',
  qubit_style='points',
  connect_qubits=True,
  connect_style='surface',
  connect_line_width=1.4,
  connect_alpha=0.6,
  samples_per_segment=24,
  label_qubits=False,
  qubit_colors=None,
  sample_alpha=0.9,
  mode='auto',
  normalize_generators=False,
):
  """
  Plot all qubits of each state or generator on a single Bloch sphere.

  Parameters
  ----------
  objects :
      - states:     [N, d] or [d]
      - generators: [N, d, d] or [d, d]

  mode : str
      'auto', 'states', or 'generators'

  normalize_generators : bool
      Normalize each per-qubit generator Bloch vector before plotting.
  """
  plot_sphere(ax, 'back')

  coords = multi_bloch_coords(
    objects,
    paulis_per_qubit=paulis_per_qubit,
    mode=mode,
    normalize_generators=normalize_generators,
  )

  if labels is not None and hasattr(labels, "detach"):
    labels = labels.detach().cpu().numpy()

  n_samples, n_qubits, _ = coords.shape

  if qubit_colors is None:
    qubit_colors = [None] * n_qubits

  for i in range(n_samples):
    sample_color = _default_color(i, labels)
    pts = coords[i]  # [n_qubits, 3]

    # connect qubit-local vectors
    if connect_qubits and n_qubits > 1:
      if connect_style == 'surface':
        path = _sphere_path(pts, samples_per_segment=samples_per_segment)
      elif connect_style == 'straight':
        path = pts
      else:
        raise ValueError("connect_style must be 'surface' or 'straight'")

      ax.plot(
        path[:, 0], path[:, 1], path[:, 2],
        color=sample_color,
        linewidth=connect_line_width,
        alpha=connect_alpha,
      )

    # draw qubit-local vectors / points
    for q, (x, y, z) in enumerate(pts):
      color = qubit_colors[q] if qubit_colors[q] is not None else sample_color

      _draw_bloch_object(
        ax, x, y, z, color,
        qubit_style,
        point_size,
        line_length=0.10,
        line_width=3,
        arrow_length_ratio=0.10,
        alpha=sample_alpha,
      )

      if label_qubits:
        r = np.linalg.norm([x, y, z])
        if r > 1e-12:
          dx, dy, dz = 0.05 * np.array([x, y, z]) / r
        else:
          dx, dy, dz = 0.03, 0.03, 0.03
        ax.text(
          x + dx, y + dy, z + dz,
          f"q{q}",
          fontsize=max(8, font_size - 4),
          color=color
        )

  plot_sphere(ax, 'front')
  add_labels(ax, title, font_size)