import numpy as np
import torch as th
import matplotlib.pyplot as plt
from matplotlib import cm, animation, colormaps
from matplotlib.colors import TwoSlopeNorm, Normalize


def to_numpy(x):
    if th.is_tensor(x): return x.detach().cpu().numpy()
    return np.asarray(x)


def to_tensor(x, like=None):
    if th.is_tensor(x):
        return x
    if like is not None and th.is_tensor(like):
        return th.tensor(x, dtype=like.dtype, device=like.device)
    return th.tensor(x, dtype=th.float32)


def y01(y):
    y = to_numpy(y).reshape(-1)
    vals = np.unique(y)
    if set(vals.tolist()) == {-1, 1}:
        return ((y + 1) // 2).astype(int)
    return y.astype(int)


def prepare_grid(X, grid_size=120, pad=0.40):
    Xn = to_numpy(X)
    x1_min, x1_max = Xn[:, 0].min(), Xn[:, 0].max()
    x2_min, x2_max = Xn[:, 1].min(), Xn[:, 1].max()
    dx = x1_max - x1_min; dy = x2_max - x2_min
    xlim = (x1_min - pad * dx, x1_max + pad * dx)
    ylim = (x2_min - pad * dy, x2_max + pad * dy)
    xs = np.linspace(xlim[0], xlim[1], grid_size)
    ys = np.linspace(ylim[0], ylim[1], grid_size)
    XX, YY = np.meshgrid(xs, ys)
    grid = np.c_[XX.ravel(), YY.ravel()]
    return XX, YY, grid


def _build_norm(ZZ, center_zero=True):
    if center_zero:
        z_abs = max(abs(float(np.min(ZZ))), abs(float(np.max(ZZ))))
        if z_abs == 0: z_abs = 1.0
        norm = TwoSlopeNorm(vmin=-z_abs, vcenter=0.0, vmax=z_abs)
        return norm, -z_abs
    else:
        z_min, z_max = float(np.min(ZZ)), float(np.max(ZZ))
        if z_max - z_min < 1e-12: z_max = z_min + 1.0
        norm = Normalize(vmin=z_min, vmax=z_max)
        return norm, z_min

    
def _plot_3d_surface(ax, XX, YY, ZZ, norm, z_floor, cmap='viridis', contour_levels=12):
    ax.plot_surface(XX, YY, ZZ, facecolors=colormaps[cmap](norm(ZZ)), rstride=1, cstride=1, 
                    linewidth=0, antialiased=True, shade=False, alpha=0.75)
    ax.contour(XX, YY, ZZ, zdir="z", offset=z_floor, levels=contour_levels, cmap=cmap, linewidths=0.8)
    ax.contour(XX, YY, ZZ, levels=[0.0], offset=z_floor, colors="black", linewidths=2.0)
    

def plot_dataset_on_plane(ax, X, y, z_offset=None, size=18):
    Xn = to_numpy(X); yn = y01(y)
    xyz_0 = (Xn[yn == 0, 0], Xn[yn == 0, 1])
    xyz_1 = (Xn[yn == 1, 0], Xn[yn == 1, 1])
    if z_offset is not None: 
      xyz_0 = (*xyz_0, np.full((yn == 0).sum(), z_offset))
      xyz_1 = (*xyz_1, np.full((yn == 1).sum(), z_offset))
    ax.scatter(*xyz_0, s=size, alpha=0.5, color='red')
    ax.scatter(*xyz_1, s=size, alpha=0.5, color='blue')


def _style_3d_surface(ax, ZZ, z_floor, title='', zlabel='', center_zero=True, elev=28, azim=-60):
    ax.set_title(title, fontsize=12, y=0.98, pad=2)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_zlabel(zlabel)
    ax.view_init(elev=elev, azim=azim)

    if center_zero: ax.set_zlim(z_floor, max(abs(float(np.min(ZZ))), abs(float(np.max(ZZ)))))
    else: z_max = float(np.max(ZZ)); ax.set_zlim(z_floor, z_max + 0.05 * (z_max - z_floor + 1e-8))


def plot_surface(ax, XX, YY, ZZ, X, y, norm, z_floor, title="decision surface", cmap='viridis'):
    _plot_3d_surface(ax, XX, YY, ZZ, norm, z_floor, cmap)
    plot_dataset_on_plane(ax, X, y, z_offset=z_floor, size=18)
    _style_3d_surface(ax, ZZ, z_floor, title=title, zlabel=r"$f(x)$")


def plot_decision_heatmap(ax, XX, YY, ZZ, X, y, norm, title="decision heatmap", cmap='viridis', ):  
    z_abs = max(abs(float(np.min(ZZ))), abs(float(np.max(ZZ))))
    if z_abs == 0: z_abs = 1.0
    im = ax.contourf(XX, YY, ZZ, levels=40, cmap=cmap, norm=norm)
    ax.contour(XX, YY, ZZ, levels=[0.0], colors="black", linewidths=2.0)
    plot_dataset_on_plane(ax, X, y)

    ax.set_title(title, fontsize=12)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")

    return im


def _add_color_bar(fig, ax, ZZ, norm, cmap='viridis',):
    mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array(ZZ)
    cbar = fig.colorbar(mappable, ax=ax, shrink=0.86, pad=0.03)
    cbar.set_label(label=r"$f(x)$")


def plot_kernel_surface(XX, YY, ZZ, D, cmap='viridis', name='', outpath=None):
    X_train, X_test, y_train, y_test = D
    
    fig = plt.figure(figsize=(10.5, 4.3))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2)

    norm, z_floor = _build_norm(ZZ)
    
    plot_surface(ax1, XX, YY, ZZ, X_train, y_train, norm, z_floor, title=f"{name}: decision surface")
    plot_decision_heatmap(ax2, XX, YY, ZZ, X_train, y_train, norm, title=f"{name}: decision heatmap")
    _add_color_bar(fig, [ax1, ax2], ZZ, norm)

    fig.tight_layout()
    if outpath: fig.savefig(outpath)
    return fig


def animate_surface_from_metrics(XX, YY, ZZ, D, cmap="viridis", name='', flat=False,
                                 log_interval=1, fps=5, dpi=120, outpath=None):
    """ Generate a GIF from metrics["surface_animation"]. """
    
    # Setup
    X_train, X_test, y_train, y_test = D
    fig = plt.figure(figsize=(9.5, 4.2))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    if flat: ax2 = fig.add_subplot(1, 2, 2)
    norm, z_floor = _build_norm(ZZ)
    all_z = np.stack(ZZ, axis=0)

    def draw_frame(i):
        ax1.clear(); ZZ = all_z[i]
        plot_surface(ax1, XX, YY, ZZ, X_train, y_train, norm, z_floor, cmap=cmap, title=f"{name} decision surface (epoch {log_interval*i})")
        if flat: ax2.clear(); plot_decision_heatmap(ax2, XX, YY, ZZ, X_train, y_train, norm=norm, cmap=cmap, title=f"{name} decision heatmap (epoch {log_interval*i})")


    ani = animation.FuncAnimation(fig, draw_frame, frames=len(ZZ)) #, frames=len(ZZ, interval=1000 / fps, blit=False
    writer = animation.PillowWriter(fps=fps)
    ani.save(outpath, writer=writer, dpi=dpi)
    plt.close(fig)
    return outpath


def kernel_surface_callback(kernel, D, config, model, metrics):
  if 'kernel_surface' not in metrics:
      X_train, X_test, y_train, y_test = D
      XX, YY, X_grid = prepare_grid(X_train)
      metrics['kernel_surface'] = { 'XX': XX, 'YY': YY, 'X_grid': X_grid, 'ZZ':[]}
  else: 
      XX, X_grid = metrics['kernel_surface']['XX'], metrics['kernel_surface']['X_grid']
  
  with th.no_grad():       
      K_grid = kernel(X_grid, X_train)
      ZZ = -np.asarray(model.decision_function(K_grid)).reshape(-1).reshape(XX.shape)
      metrics['kernel_surface']['ZZ'].append(ZZ)

  return metrics