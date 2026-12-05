from ast import Dict
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import FuncFormatter, LinearLocator, MaxNLocator

import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401, needed for 3D
import os

def _format_tick_zero_not_point_zero(x, pos):
    """Show middle tick as ``0`` instead of ``0.0`` (e.g. ±0.3 scales)."""
    xf = float(x)
    if abs(xf) < 1e-14:
        return "0"
    return f"{xf:g}"


def _expand_axis_limits_nice(lo: float, hi: float) -> tuple[float, float]:
    """Widen ``[lo, hi]`` outward onto a 1–2–5 grid so tick endpoints align (e.g. −10, 8)."""
    lo = float(lo)
    hi = float(hi)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return lo, hi
    if lo > hi:
        lo, hi = hi, lo
    if lo == hi:
        return lo - 1.0, hi + 1.0
    span = hi - lo
    exp = int(np.floor(np.log10(span)))
    base = 10.0**exp
    scale = max(abs(hi), abs(lo), 1.0)
    eps = scale * 1e-9
    for mult in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000):
        step = mult * base
        if step <= 0 or not np.isfinite(step):
            continue
        nlo = np.floor(lo / step) * step
        nhi = np.ceil(hi / step) * step
        if nhi <= nlo:
            continue
        if nlo <= lo + eps and nhi >= hi - eps:
            return float(nlo), float(nhi)
    return float(lo), float(hi)


def set_figure_position(x=100, y=100, width=800, height=600):
    """Set the position and size of the current figure window (only if supported)."""
    try:
        manager = plt.get_current_fig_manager()
        if manager is not None and hasattr(manager, 'window'):
            manager.window.setGeometry(x, y, width, height)  # type: ignore
    except Exception as e:
        print(f"Figure positioning skipped: {e}")

def plot_stats(TT_MC, mean_MC, cov_MC, M3_MC, Ene_MC, Ene_dyn, save_path=None):
    # Set publication style
    mpl.rcParams.update({
        "font.family": "serif",
        "font.size": 12,
        "axes.labelsize": 12,
        "legend.fontsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.dpi": 100,
    })

    # Color definitions
    line_colors = {
        'u1': '#2171B5',
        'u2': '#D94801',
        'u3': '#238B45',
        'total': '#000000',
        'extra1': '#CC79A7',
        'extra2': '#E69F00',
        'extra3': '#56B4E9',
        'gray': '#888888'
    }

    fig, axs = plt.subplots(3, 2, figsize=(13, 11))
    set_figure_position(x=100, y=100, width=1300, height=1100)  # Set figure position
    axs = axs.flatten()

    std_MC = np.sqrt(np.clip(np.diagonal(cov_MC, axis1=0, axis2=1).T, a_min=0, a_max=None))

    # Mean
    for i, key in enumerate(['u1', 'u2', 'u3']):
        mask = mean_MC[i] != 0
        axs[0].scatter(TT_MC[mask], mean_MC[i][mask], s=9, color=line_colors[key], label=fr'$\langle u_{i+1} \rangle$')
    axs[0].set_xlabel('Time')
    axs[0].set_ylabel('Mean')
    axs[0].legend(loc='upper right', frameon=False)

    # Variance
    for i, key in enumerate(['u1', 'u2', 'u3']):
        mask = cov_MC[i, i] != 0
        axs[1].scatter(TT_MC[mask], cov_MC[i, i][mask], s=9, color=line_colors[key], label=fr'$\mathrm{{Var}}(u_{i+1})$')
    total_var = np.sum(std_MC**2, axis=0)
    mask_total = total_var != 0
    axs[1].scatter(TT_MC[mask_total], total_var[mask_total], s=9, color=line_colors['total'], label='Total Var')
    axs[1].set_xlabel('Time')
    axs[1].set_ylabel('Variance')
    axs[1].legend(loc='upper left', frameon=False)

    # Cross-Covariance
    mask_01 = cov_MC[0, 1] != 0
    mask_02 = cov_MC[0, 2] != 0
    mask_12 = cov_MC[1, 2] != 0
    axs[2].scatter(TT_MC[mask_01], cov_MC[0, 1][mask_01], s=9, color=line_colors['extra1'], label=r'$\mathrm{Cov}(u_1, u_2)$')
    axs[2].scatter(TT_MC[mask_02], cov_MC[0, 2][mask_02], s=9, color=line_colors['extra2'], label=r'$\mathrm{Cov}(u_1, u_3)$')
    axs[2].scatter(TT_MC[mask_12], cov_MC[1, 2][mask_12], s=9, color=line_colors['extra3'], label=r'$\mathrm{Cov}(u_2, u_3)$')
    axs[2].set_xlabel('Time')
    axs[2].set_ylabel('Cross-Covariance')
    axs[2].legend(loc='lower left', frameon=False)

    # 3rd-Order Moments
    mask_012 = M3_MC[0, 1, 2] != 0
    mask_011 = M3_MC[0, 1, 1] != 0
    mask_022 = M3_MC[0, 2, 2] != 0
    mask_112 = M3_MC[1, 1, 2] != 0
    axs[3].scatter(TT_MC[mask_012], M3_MC[0, 1, 2][mask_012], s=9, color=line_colors['total'], label=r'$\langle M_{123} \rangle$')
    axs[3].scatter(TT_MC[mask_011], M3_MC[0, 1, 1][mask_011], s=9, color=line_colors['u1'], label=r'$\langle M_{122} \rangle$')
    axs[3].scatter(TT_MC[mask_022], M3_MC[0, 2, 2][mask_022], s=9, color=line_colors['u2'], label=r'$\langle M_{133} \rangle$')
    axs[3].scatter(TT_MC[mask_112], M3_MC[1, 1, 2][mask_112], s=9, color=line_colors['u3'], label=r'$\langle M_{223} \rangle$')
    axs[3].set_xlabel('Time')
    axs[3].set_ylabel('3rd Moment')
    axs[3].legend(loc='upper right', frameon=False)

    # Energy (Truth)
    for i, key in enumerate(['total', 'u1', 'u2', 'u3']):
        mask = Ene_MC[i] != 0
        axs[4].scatter(TT_MC[mask], Ene_MC[i][mask], s=9, color=line_colors[key], label=['Total', 'Mode 1', 'Mode 2', 'Mode 3'][i])
    axs[4].set_xlabel('Time')
    axs[4].set_ylabel('Energy (Truth)')
    axs[4].legend(loc='upper left', frameon=False)

    # Energy (Dynamics)
    ene_dyn_labels = ['Truth', 'Full Eqn.', 'Lower Bound', 'Upper Bound', 'Mean']
    ene_dyn_keys = ['total', 'extra1', 'extra2', 'extra3', 'gray']

    for i in range(Ene_dyn.shape[0]):
        key = ene_dyn_keys[i]
        label = ene_dyn_labels[i]
        mask = Ene_dyn[i] != 0
        axs[5].scatter(TT_MC[mask], Ene_dyn[i][mask], s=9, color=line_colors[key], label=label)
    axs[5].set_xlabel('Time')
    axs[5].set_ylabel('Energy (Dynamics)')
    axs[5].legend(loc='lower right', frameon=False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    # plt.show()

def plot_third_order_moments(TT_MC, M3_MC, save_path = None):
    T = len(TT_MC)
    M112 = M3_MC[0,0,1,:].reshape(T)
    M113 = M3_MC[0,0,2,:].reshape(T)
    M233 = M3_MC[1,2,2,:].reshape(T)
    M111 = M3_MC[0,0,0,:].reshape(T)

    plt.figure(figsize=(8, 5))
    set_figure_position(x=100, y=100, width=800, height=500)  # Set figure position
    mask_112 = M112 != 0
    mask_113 = M113 != 0
    mask_233 = M233 != 0
    mask_111 = M111 != 0
    plt.scatter(TT_MC[mask_112], M112[mask_112],s=9, label=r'$\langle M_{112} \rangle$')
    plt.scatter(TT_MC[mask_113], M113[mask_113],s=9, label=r'$\langle M_{113} \rangle$')
    plt.scatter(TT_MC[mask_233], M233[mask_233], s=9,label=r'$\langle M_{233} \rangle$')
    plt.scatter(TT_MC[mask_111], M111[mask_111], s=9,label=r'$\langle M_{111} \rangle$')

    plt.xlabel('Time', fontsize=14)
    plt.ylabel('3rd Order Central Moments', fontsize=14)

    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    # Legend
    plt.legend(fontsize=12, loc='upper right')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    

def plot_deviation_subplots(TT_MC, cov_MC, M3_MC_norm,save_path=None):
    cov_total = cov_MC[0, 0, :] + cov_MC[1, 1, :] + cov_MC[2, 2, :]
    trace_dev = (cov_total - cov_total[-1]) / cov_total[-1]

    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    set_figure_position(x=100, y=100, width=1800, height=500)  # Set figure position

    tol = 1e-8  # Tolerance for detecting constant lines

    # --- Subplot 1: Deviation in variance ---
    for i, color in zip(range(3), ['C0', 'C1', 'C2']):
        dev = (cov_MC[i, i, :] - cov_MC[i, i, -1]) / cov_MC[i, i, -1]
        mask = dev != -1
        axs[0].scatter(TT_MC[mask], dev[mask], s=9, color=color, label=fr'$u_{i+1}$')
    mask = trace_dev != -1
    axs[0].scatter(TT_MC[mask], trace_dev[mask], s=9, color='k', label='trace(R)')
    axs[0].set_xlabel('time')
    axs[0].set_title('deviation in variance')
    axs[0].legend()

    # --- Subplot 2: Deviation in cross-covariance ---
    pairs = [(0, 1), (0, 2), (1, 2)]
    labels = [r'$(u_1,u_2)$', r'$(u_1,u_3)$', r'$(u_2,u_3)$']
    colors = ['C0', 'C1', 'C2']
    for (i, j), label, color in zip(pairs, labels, colors):
        num = cov_MC[i, j, :] - cov_MC[i, j, -1]
        denom = np.sqrt(cov_MC[i, i, :] * cov_MC[j, j, :])
        with np.errstate(divide='ignore', invalid='ignore'):
            dev = np.where(denom != 0, num / denom, 0.0)
            mask = dev != 0
            axs[1].scatter(TT_MC[mask], dev[mask], s=9, color=color, label=label)
    mask = trace_dev != -1
    axs[1].scatter(TT_MC[mask], trace_dev[mask], s=9,color='k',label='trace(R)')  # also plot
    axs[1].set_xlabel('time')
    axs[1].set_title('deviation in cross-covariance')
    axs[1].legend()

    # --- Subplot 3: Deviation in 3rd order central moments ---
    moments = [(0, 1, 2), (0, 1, 1), (0, 2, 2), (1, 1, 2)]
    labels = [r'$\langle M_{123} \rangle$', r'$\langle M_{122} \rangle$',
              r'$\langle M_{133} \rangle$', r'$\langle M_{223} \rangle$']
    colors = ['C0', 'C1', 'C2', 'C3']
    for (i, j, k), label, color in zip(moments, labels, colors):
        dev = M3_MC_norm[i, j, k, :] - M3_MC_norm[i, j, k, -1]
        # unique_vals = np.unique(np.round(dev, 8))  # round for numerical stability
        # print(f"{label}: unique y-values = {unique_vals}")
        axs[2].scatter(TT_MC, dev, s=9, color=color, label=label)
    axs[2].set_xlabel('time')
    axs[2].set_title('deviation in 3rd order central moments')
    axs[2].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')


def plot_residual_covariance_comparison(residual_cov_pred, residual_cov_truth, selected_times, save_dir=None):
    """
    Plot comparison between predicted and ground truth residual covariance.
    
    Args:
        residual_cov_pred (np.ndarray): Predicted residual covariance
        residual_cov_truth (np.ndarray): Ground truth residual covariance
        selected_times (np.ndarray): Time points used for prediction
        save_dir (str): Directory to save the plot
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    dimensions = ['x1', 'x2', 'x3']
    colors = ['blue', 'red', 'green']
    
    for dim in range(3):
        ax = axes[dim]
        
        # Plot ground truth (if available)
        if residual_cov_truth is not None:
            # Interpolate ground truth to selected time points
            total_time_steps = residual_cov_truth.shape[0]
            dt = selected_times[1] - selected_times[0] if len(selected_times) > 1 else 0.01
            truth_times = np.arange(total_time_steps) * dt
            
            # Find indices for selected times in ground truth
            truth_indices = np.round(selected_times / dt).astype(int)
            truth_indices = np.clip(truth_indices, 0, total_time_steps - 1)
            
            ax.plot(truth_times[truth_indices], residual_cov_truth[truth_indices, dim], 
                   'o-', color='red', alpha=0.7, label='Ground Truth', linewidth=2)
        
        # Plot predictions
        ax.plot(selected_times, residual_cov_pred[:, dim], 
               's-', color='blue', alpha=0.8, label='Predicted', linewidth=2)
        
        ax.set_xlabel('Time (s)')
        ax.set_ylabel(f'Residual Covariance - {dimensions[dim]}')
        ax.set_title(f'Dimension {dim+1} ({dimensions[dim]})')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'residual_covariance_comparison.pdf'), 
                   dpi=300, bbox_inches='tight')
        print(f"Plot saved to {os.path.join(save_dir, 'residual_covariance_comparison.pdf')}")
    
    plt.show()

def plot_time_selection_info(total_time_steps, selected_indices, selected_times, dt, save_dir=None):
    """
    Plot information about time point selection.
    
    Args:
        total_time_steps (int): Total number of time steps
        selected_indices (np.ndarray): Selected time indices
        selected_times (np.ndarray): Selected time points
        dt (float): Time step size
        save_dir (str): Directory to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Plot 1: Time point distribution
    all_times = np.arange(total_time_steps) * dt
    ax1.plot(all_times, np.ones_like(all_times), 'k-', alpha=0.3, label='All time points')
    ax1.plot(selected_times, np.ones_like(selected_times), 'ro', markersize=8, label='Selected time points')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Selection')
    ax1.set_title(f'Time Point Selection: {len(selected_indices)}/{total_time_steps} points')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Time intervals
    intervals = np.diff(selected_times)
    ax2.plot(selected_times[1:], intervals, 'bo-')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Time Interval (s)')
    ax2.set_title('Time Intervals Between Selected Points')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'time_selection_info.png'), 
                   dpi=300, bbox_inches='tight')
        print(f"Plot saved to {os.path.join(save_dir, 'time_selection_info.png')}")
    
    plt.show()

def load_and_plot_results(save_dir):
    """
    Load saved results and create plots.
    
    Args:
        save_dir (str): Directory containing saved results
    """
    # Load results
    results_path = os.path.join(save_dir, 'residual_cov_pred.npy')
    if os.path.exists(results_path):
        results = np.load(results_path, allow_pickle=True).item()
        residual_cov_pred = results['residual_cov_pred']
        selected_times = results['selected_times']
        selected_indices = results['selected_indices']
        
        print(f"Loaded results: {len(selected_indices)} time points")
        print(f"Time range: {selected_times[0]:.2f}s to {selected_times[-1]:.2f}s")
        
        # Load ground truth if available
        residual_cov_truth = None
        truth_path = os.path.join(save_dir, 'residual_cov_truth.npy')
        if os.path.exists(truth_path):
            residual_cov_truth = np.load(truth_path)
            print("Ground truth loaded")
        
        # Create plots
        plot_residual_covariance_comparison(residual_cov_pred, residual_cov_truth, selected_times, save_dir)
        
        # Plot log10 error if ground truth is available
        if residual_cov_truth is not None:
            plot_log10_error(residual_cov_pred, residual_cov_truth, selected_times, save_dir)
        
        # Calculate time step info
        dt = selected_times[1] - selected_times[0] if len(selected_times) > 1 else 0.01
        total_time_steps = int(selected_times[-1] / dt) + 1
        
        plot_time_selection_info(total_time_steps, selected_indices, selected_times, dt, save_dir)
        
    else:
        print(f"Results file not found: {results_path}")

def plot_log10_error(residual_cov_pred, residual_cov_truth, selected_times, save_dir=None):
    """
    Plot log10 of absolute error between predicted and ground truth residual covariance for each dimension.
    
    Args:
        residual_cov_pred (np.ndarray): Predicted residual covariance
        residual_cov_truth (np.ndarray): Ground truth residual covariance
        selected_times (np.ndarray): Time points used for prediction
        save_dir (str): Directory to save the plot
    """
    if residual_cov_truth is None:
        print("Warning: Ground truth not available, cannot compute error")
        return
    
    # Calculate absolute error
    error = np.abs(residual_cov_pred - residual_cov_truth)
    
    # Calculate log10 of error (handle zeros by adding small epsilon)
    epsilon = 1e-12  # Small value to avoid log(0)
    log10_error = np.log10(error + epsilon)
    
    # Create subplots for each dimension
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    dimensions = ['x1', 'x2', 'x3']
    colors = ['blue', 'red', 'green']
    
    for dim in range(3):
        ax = axes[dim]
        
        # Plot log10 error for this dimension
        ax.plot(selected_times, log10_error[:, dim], 
               'o-', color=colors[dim], alpha=0.8, linewidth=2, markersize=4)
        
        ax.set_xlabel('Time (s)')
        ax.set_ylabel(f'log10(|Error|) - {dimensions[dim]}')
        ax.set_title(f'Dimension {dim+1} ({dimensions[dim]}) - Log10 Error')
        ax.grid(True, alpha=0.3)
        
        # Add statistics
        mean_error = np.mean(log10_error[:, dim])
        std_error = np.std(log10_error[:, dim])
        min_error = np.min(log10_error[:, dim])
        max_error = np.max(log10_error[:, dim])
        
        stats_text = f'Mean: {mean_error:.3f}\nStd: {std_error:.3f}\nMin: {min_error:.3f}\nMax: {max_error:.3f}'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'log10_error_comparison.pdf'), 
                   dpi=300, bbox_inches='tight')
        print(f"Log10 error plot saved to {os.path.join(save_dir, 'log10_error_comparison.pdf')}")
    
    plt.show()
    
    # Print summary statistics
    print("\n=== Log10 Error Summary ===")
    for dim in range(3):
        mean_error = np.mean(log10_error[:, dim])
        std_error = np.std(log10_error[:, dim])
        print(f"Dimension {dim+1} ({dimensions[dim]}): Mean={mean_error:.3f}, Std={std_error:.3f}")

def plot_multiple_residual_covariance(data_list, selected_times_list, save_dir=None, labels=None):
    """
    Plot multiple residual covariance predictions and ground truth values in a 3×1 subplot layout.
    
    Args:
        data_list (list): List of dictionaries, each containing:
            - 'residual_cov_pred': Predicted residual covariance
            - 'residual_cov_truth': Ground truth residual covariance (optional)
            - 'selected_times': Time points for this dataset
        selected_times_list (list): List of time arrays for each dataset
        save_dir (str): Directory to save the plot
        labels (list): Labels for each dataset (optional)
    """
    if labels is None:
        labels = [f'Dataset {i+1}' for i in range(len(data_list))]
    
    # Create 3×1 subplots
    fig, axes = plt.subplots(3, 1, figsize=(12, 15))
    dimensions = ['x1', 'x2', 'x3']
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
    
    for dim in range(3):
        ax = axes[dim]
        
        for i, (data, selected_times, label) in enumerate(zip(data_list, selected_times_list, labels)):
            color = colors[i % len(colors)]
            
            # Plot predictions
            if 'residual_cov_pred' in data and data['residual_cov_pred'] is not None:
                ax.plot(selected_times, data['residual_cov_pred'][:, dim], 
                       'o-', color=color, alpha=0.8, linewidth=2, markersize=4, 
                       label=f'{label} (Pred)')
            
            # Plot ground truth (if available)
            if 'residual_cov_truth' in data and data['residual_cov_truth'] is not None:
                truth_data = data['residual_cov_truth']
                N_truth = truth_data.shape[0]
                truth_times = np.linspace(selected_times[0], selected_times[-1], N_truth)
                indices = np.searchsorted(np.round(truth_times, 8), np.round(selected_times, 8))
                truth_selected = truth_data[indices, dim]
                # Use dashed line for ground truth
                ax.plot(selected_times, truth_selected, 
                       's--', color=color, alpha=0.6, linewidth=2, markersize=4, 
                       label=f'{label} (Truth)')
        
        ax.set_xlabel('Time (s)')
        ax.set_ylabel(f'Residual Covariance - {dimensions[dim]}')
        ax.set_title(f'Dimension {dim+1} ({dimensions[dim]}) - Multiple Datasets')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'multiple_residual_covariance.pdf'), 
                   dpi=300, bbox_inches='tight')
        print(f"Multiple residual covariance plot saved to {os.path.join(save_dir, 'multiple_residual_covariance.pdf')}")
    
    plt.show()

def plot_multiple_log10_error(data_list, selected_times_list, save_dir=None, labels=None):
    """
    Plot log10 of absolute error for multiple datasets in a 3×1 subplot layout.
    
    Args:
        data_list (list): List of dictionaries, each containing:
            - 'residual_cov_pred': Predicted residual covariance
            - 'residual_cov_truth': Ground truth residual covariance
            - 'selected_times': Time points for this dataset
        selected_times_list (list): List of time arrays for each dataset
        save_dir (str): Directory to save the plot
        labels (list): Labels for each dataset (optional)
    """
    if labels is None:
        labels = [f'Dataset {i+1}' for i in range(len(data_list))]
    
    # Create 3×1 subplots
    fig, axes = plt.subplots(3, 1, figsize=(12, 15))
    dimensions = ['x1', 'x2', 'x3']
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
    
    for dim in range(3):
        ax = axes[dim]
        
        for i, (data, selected_times, label) in enumerate(zip(data_list, selected_times_list, labels)):
            # Check if both pred and truth are available
            if ('residual_cov_pred' in data and data['residual_cov_pred'] is not None and
                'residual_cov_truth' in data and data['residual_cov_truth'] is not None):
                
                truth_data = data['residual_cov_truth']
                N_truth = truth_data.shape[0]
                truth_times = np.linspace(selected_times[0], selected_times[-1], N_truth)
                indices = np.searchsorted(np.round(truth_times, 8), np.round(selected_times, 8))
                truth_selected = truth_data[indices, dim]
                
                # Calculate absolute error
                error = np.abs(data['residual_cov_pred'][:, dim] - truth_selected)
                
                # Calculate log10 of error (handle zeros by adding small epsilon)
                epsilon = 1e-12
                log10_error = np.log10(error + epsilon)
                color = colors[i % len(colors)]
                ax.plot(selected_times, log10_error, 
                       'o-', color=color, alpha=0.8, linewidth=2, markersize=4, 
                       label=f'{label}')
        
        ax.set_xlabel('Time (s)')
        ax.set_ylabel(f'log10(|Error|) - {dimensions[dim]}')
        ax.set_title(f'Dimension {dim+1} ({dimensions[dim]}) - Log10 Error')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'multiple_log10_error.pdf'), 
                   dpi=300, bbox_inches='tight')
        print(f"Multiple log10 error plot saved to {os.path.join(save_dir, 'multiple_log10_error.pdf')}")
    
    plt.show()


def plot_NOISE_LEVEL_EFFECT(coeff: dict, noise_levels: list = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6], save_dir: str = ""):
    """
    Plot the effect of noise level on coefficients across dimensions.
    
    Args:
        coeff (dict): Dictionary containing coefficients for each dimension
        noise_levels (list): List of noise levels corresponding to the data
        save_dir (str): Directory to save the plot
    """
    # Define the terms to plot for each dimension
    terms_config = {
        'dim_1': ['x1', 'x2', 'x3', 'x2x3'],
        'dim_2': ['x1', 'x2', 'x3', 'x1x3'], 
        'dim_3': ['x1', 'x2', 'x3', 'x1x2']
    }
    
    # Ground truth coefficients for each dimension
    ground_truth_coeffs = {
        'dim_1': {'x1': -0.2, 'x2': 1.0, 'x3': 2.0, 'x2x3': 1.0},
        'dim_2': {'x1': 1.0, 'x2': 0.1, 'x3': 3.0, 'x1x3': -0.6},
        'dim_3': {'x1': 2.0, 'x2': 3.0, 'x3': 0.1, 'x1x2': -0.4},
    }
    # Define row labels for the 4 rows
    row_labels = ['x1', 'x2', 'x3', 'Cross-term']
    
    # Create figure with 3 columns (dimensions) and 4 rows (terms), make it tall
    fig, axes = plt.subplots(4, 3, figsize=(20, 10), constrained_layout=True)
    fig.suptitle("Log10(Error) vs Noise Level for Each Dimension", fontsize=20)
    set_figure_position(x=100, y=100, width=1500, height=1600)
    
    # Color palette for different terms
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    # Plot each dimension in columns
    for col, (dim_key, terms) in enumerate(terms_config.items()):
        dim_data = coeff[dim_key]
        # Plot each term in rows
        for row, term in enumerate(terms):
            ax = axes[row, col]
            # Get the cross-term name for this dimension
            cross_term_name = {
                'dim_1': 'x2x3',
                'dim_2': 'x1x3', 
                'dim_3': 'x1x2'
            }[dim_key]
            # Check if we have data for this term
            has_data = term in dim_data and dim_data[term] and len(dim_data[term]) > 0
            if has_data:
                coeff_values = dim_data[term]
                plot_noise_levels = noise_levels[:len(coeff_values)]
                
                # Calculate errors and convert to log10
                ground_truth = ground_truth_coeffs[dim_key][term]
                errors = [abs(learned - ground_truth) for learned in coeff_values]
                log_errors = [np.log10(max(error, 1e-16)) for error in errors]  # Avoid log(0)
                
                ax.plot(plot_noise_levels, log_errors, 'o-', 
                        color=colors[row], linewidth=2, markersize=6, 
                        label=f'{term}')
                #ax.grid(True, alpha=0.3)
                ax.set_xlabel('Noise Level')
                ax.set_ylabel('Log10(Error)')
                # Use only the term as the subplot title
                if row < 3:
                    ax.set_title(f'{term}')
                else:
                    ax.set_title(f'{cross_term_name}')
                for i, (x, y) in enumerate(zip(plot_noise_levels, log_errors)):
                    ax.annotate(f'{y:.3f}', (x, y), textcoords="offset points", 
                                xytext=(0,10), ha='center', fontsize=8)
            else:
                ax.text(0.5, 0.5, f'No data for {term}', 
                        ha='center', va='center', transform=ax.transAxes)
                if row < 3:
                    ax.set_title(f'{term}')
                else:
                    ax.set_title(f'{cross_term_name}')
    # Remove tight_layout (constrained_layout handles it)
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'noise_level_effect.pdf'), 
                    dpi=300, bbox_inches='tight')
        print(f"Noise level effect plot saved to {os.path.join(save_dir, 'noise_level_effect.pdf')}")
    plt.show()
    
    

def plot_cross_term_vs_noise(coeff,
                             noise_levels: list = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0],
                             save_dir: str = "",
                             filename: str = "cross_terms_vs_noise.pdf",
                             panel_labels: list = None,
                             ground_truths_list: list = None):
    """
    Plot log10-error of cross-term coefficients vs noise in a 1x3 layout.
    Left: equipart, center: cascade, right: dual_cascade (when coeff is a list of 3).
    If coeff is a single dict, the same data is drawn in all three panels (backward compat).

    Args:
        coeff: Single dict or list of 3 dicts [equipart, cascade, dual_cascade].
        noise_levels: Noise levels for x-axis.
        save_dir: Directory to save the plot.
        filename: Output PDF filename.
        panel_labels: Optional list of 3 strings for subplot titles.
        ground_truths_list: Optional list of 3 tuples (B1, B2, B3) per panel.
    """
    if isinstance(coeff, dict):
        coeff_list = [coeff, coeff, coeff]
        ground_truths_list = ground_truths_list or [(1.0, -0.6, -0.4)] * 3
    else:
        coeff_list = list(coeff)
        if len(coeff_list) != 3:
            raise ValueError("coeff must be a dict or a list of 3 coefficient dicts")
        ground_truths_list = ground_truths_list or [
            (1.0, -0.6, -0.4),   # equipart
            (2.0, -1.0, -1.0),  # cascade
            (2.0, -1.0, -1.0),  # dual_cascade
        ]
    if panel_labels is None:
        panel_labels = ['equipart', 'cascade', 'dual cascade']

    term_names = {'dim_1': 'x2x3', 'dim_2': 'x1x3', 'dim_3': 'x1x2'}
    styles = {
        'dim_1': {'color': '#1f77b4', 'marker': 'o'},
        'dim_2': {'color': '#ff7f0e', 'marker': 's'},
        'dim_3': {'color': '#2ca02c', 'marker': 'D'},
    }
    legend_labels = [
        r'$\log_{10}(|\hat{B}_1-B_1|)$',
        r'$\log_{10}(|\hat{B}_2-B_2|)$',
        r'$\log_{10}(|\hat{B}_3-B_3|)$',
        r'$\log_{10}(|\hat{B}_1+\hat{B}_2+\hat{B}_3-0|)$',
    ]

    # Font sizes tuned to avoid header overlap in the saved PDF.
    label_fs = 14
    title_fs = 14
    tick_fs = 12
    legend_fs = 12

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    set_figure_position(x=100, y=100, width=1400, height=600)
    legend_handles = []

    for idx, ax in enumerate(axes):
        c = coeff_list[idx]
        gt_B1, gt_B2, gt_B3 = ground_truths_list[idx]
        gts = {'dim_1': gt_B1, 'dim_2': gt_B2, 'dim_3': gt_B3}

        for dim_key in ['dim_1', 'dim_2', 'dim_3']:
            term_name = term_names[dim_key]
            if dim_key not in c or term_name not in c[dim_key] or not c[dim_key][term_name]:
                continue
            values = c[dim_key][term_name]
            x = noise_levels[:len(values)]
            err = np.abs(np.array(values) - gts[dim_key])
            err = np.maximum(err, 1e-16)
            y = np.log10(err)
            style = styles[dim_key]
            h = ax.plot(x, y, linestyle='-', marker=style['marker'], color=style['color'],
                        linewidth=2, markersize=5)
            if idx == 0:
                legend_handles.append(h[0])

        x2x3 = c.get('dim_1', {}).get('x2x3', [])
        x1x3 = c.get('dim_2', {}).get('x1x3', [])
        x1x2 = c.get('dim_3', {}).get('x1x2', [])
        n_pts = min(len(x2x3), len(x1x3), len(x1x2))
        if n_pts > 0:
            summed = np.array(x2x3[:n_pts]) + np.array(x1x3[:n_pts]) + np.array(x1x2[:n_pts])
            err_sum = np.maximum(np.abs(summed - 0.0), 1e-16)
            y_sum = np.log10(err_sum)
            h_sum = ax.plot(noise_levels[:n_pts], y_sum, linestyle='-', marker='^', color='#d62728',
                            linewidth=2, markersize=5)
            if idx == 0:
                legend_handles.append(h_sum[0])

        if idx == 0:
            ax.set_ylabel(r'semi-log scale error', fontsize=label_fs)
        ax.set_xlabel('Noise Level', fontsize=label_fs)
        ax.set_title(panel_labels[idx], fontsize=title_fs)
        ax.grid(True, which='both', alpha=0.3)
        ax.tick_params(axis='both', labelsize=tick_fs)

    # Overall layout first (leave a bit more headroom)
    # Keep extra top margin so the shared legend never overlaps panel titles,
    # but don't float the legend too high above the panels.
    # Enlarge the subplot area while reserving space for the header legend.
    # (Bigger top value => less reserved header => larger panels.)
    fig.tight_layout(rect=[0, 0, 1, 0.85])

    # Shared legend as a single row just above the axes area, with a bigger box
    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc='upper center',
            # Keep legend close to the panels, but above titles.
            bbox_to_anchor=(0.5, 1.01),
            ncol=len(legend_handles),
            frameon=True,
            fancybox=True,
            borderaxespad=0.35,
            title=None,
            fontsize=legend_fs,
            handlelength=2.0,
            handletextpad=0.6,
            columnspacing=1.2,
        )

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Cross-term vs noise plot saved to {save_path}")

    plt.show()


def plot_cross_term_vs_noise_before_after(before,
                                          after,
                                          noise_levels,
                                          save_path,
                                          panel_labels=None,
                                          ground_truths_list=None,
                                          row_labels=None):
    """Discussion 3 comparison: row 1 is the Stage-I expression, row 2 the refitted coefficients.

    ``before`` and ``after`` are each a list of three coefficient dicts
    (equipartition, forward cascade, dual cascade), in the layout used by
    ``plot_cross_term_vs_noise``.
    """
    if panel_labels is None:
        panel_labels = ['Equipartition', 'Forward Cascade', 'Dual Cascade']
    if row_labels is None:
        row_labels = ['Before feedback', 'After feedback']
    if ground_truths_list is None:
        ground_truths_list = [
            (1.0, -0.6, -0.4),
            (2.0, -1.0, -1.0),
            (2.0, -1.0, -1.0),
        ]
    rows = [list(before), list(after)]
    if any(len(row) != 3 for row in rows):
        raise ValueError('before and after must each contain 3 coefficient dicts')

    term_names = {'dim_1': 'x2x3', 'dim_2': 'x1x3', 'dim_3': 'x1x2'}
    styles = {
        'dim_1': {'color': '#1f77b4', 'marker': 'o'},
        'dim_2': {'color': '#ff7f0e', 'marker': 's'},
        'dim_3': {'color': '#2ca02c', 'marker': 'D'},
    }
    legend_labels = [
        r'$\log_{10}(|\hat{B}_1-B_1|)$',
        r'$\log_{10}(|\hat{B}_2-B_2|)$',
        r'$\log_{10}(|\hat{B}_3-B_3|)$',
        r'$\log_{10}(|\hat{B}_1+\hat{B}_2+\hat{B}_3|)$',
    ]
    label_fs, title_fs, tick_fs, legend_fs = 14, 14, 12, 12
    # Separate row scales: the refit drives some errors to roundoff, which would
    # otherwise flatten the Stage-I row. Displayed values stop at 1e-8.
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), sharex=True, sharey='row')
    legend_handles = []
    row_logs = [[], []]
    display_floor = -8.0

    def _series(coeff, dim_key, truth):
        term = term_names[dim_key]
        values = np.asarray(coeff.get(dim_key, {}).get(term, []), float)
        if values.size == 0:
            return None, None
        x = np.asarray(noise_levels[:len(values)], float)
        err = np.abs(values - truth)
        keep = np.isfinite(values) & np.isfinite(err)
        if not np.any(keep):
            return None, None
        return x[keep], np.log10(np.maximum(err[keep], 1e-16))

    for r, coeff_list in enumerate(rows):
        for c, ax in enumerate(axes[r]):
            coeff = coeff_list[c]
            gt = dict(zip(['dim_1', 'dim_2', 'dim_3'], ground_truths_list[c]))
            for dim_key in ['dim_1', 'dim_2', 'dim_3']:
                x, y = _series(coeff, dim_key, gt[dim_key])
                if x is None:
                    continue
                row_logs[r].append(y)
                y = np.maximum(y, display_floor)
                style = styles[dim_key]
                handle = ax.plot(x, y, linestyle='-', marker=style['marker'], color=style['color'],
                                 linewidth=2, markersize=5)[0]
                if r == 0 and c == 0:
                    legend_handles.append(handle)
            x2x3 = coeff.get('dim_1', {}).get('x2x3', [])
            x1x3 = coeff.get('dim_2', {}).get('x1x3', [])
            x1x2 = coeff.get('dim_3', {}).get('x1x2', [])
            n_pts = min(len(x2x3), len(x1x3), len(x1x2))
            if n_pts:
                summed = np.asarray(x2x3[:n_pts], float) + np.asarray(x1x3[:n_pts], float) + np.asarray(x1x2[:n_pts], float)
                keep = np.isfinite(summed)
                if np.any(keep):
                    y_sum = np.log10(np.maximum(np.abs(summed[keep]), 1e-16))
                    row_logs[r].append(y_sum)
                    y_sum = np.maximum(y_sum, display_floor)
                    handle = ax.plot(np.asarray(noise_levels[:n_pts], float)[keep], y_sum, linestyle='-', marker='^', color='#d62728',
                                     linewidth=2, markersize=5)[0]
                    if r == 0 and c == 0:
                        legend_handles.append(handle)
            if r == 0:
                ax.set_title(panel_labels[c], fontsize=title_fs)
            if r == 1:
                ax.set_xlabel('Noise Level', fontsize=label_fs)
            if c == 0:
                ax.set_ylabel(row_labels[r] + '\n' + r'semi-log scale error', fontsize=label_fs)
            ax.grid(True, which='both', alpha=0.3)
            ax.tick_params(axis='both', labelsize=tick_fs)

    for r, logs in enumerate(row_logs):
        if not logs:
            continue
        stacked = np.concatenate(logs)
        shown = np.maximum(stacked, display_floor)
        lo = max(display_floor - 0.35, float(np.min(shown)) - 0.45)
        hi = float(np.max(shown)) + 0.45
        if hi <= lo:
            hi = lo + 1.0
        axes[r, 0].set_ylim(lo, hi)

    fig.tight_layout(rect=[0, 0, 1, 0.90])
    if legend_handles:
        fig.legend(legend_handles, legend_labels[:len(legend_handles)], loc='upper center',
                   bbox_to_anchor=(0.5, 1.0), ncol=len(legend_handles), frameon=True, fancybox=True,
                   fontsize=legend_fs, handlelength=2.0, handletextpad=0.6, columnspacing=1.2)
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Discussion 3 before/after noise figure saved to {save_path}")
    plt.close(fig)
    return fig


def plot_cross_term_vs_sample(coeff,
                              sample_sizes: list = None,
                              save_dir: str = "",
                              filename: str = "cross_terms_vs_sample.pdf",
                              panel_labels: list = None,
                              ground_truths_list: list = None):
    """
    Plot log10-error of cross-term coefficients vs sample size in a 1x3 layout.
    Same style as plot_cross_term_vs_noise but x-axis is sample size (from FINAK_EXPR_SAMPLE.txt).
    Left: equipart, center: cascade, right: dual_cascade (when coeff is a list of 3).

    Args:
        coeff: Single dict or list of 3 dicts [equipart, cascade, dual_cascade].
        sample_sizes: List of sample sizes for x-axis (e.g. [1000, 2000, ..., 10000]).
        save_dir: Directory to save the plot.
        filename: Output PDF filename.
        panel_labels: Optional list of 3 strings for subplot titles.
        ground_truths_list: Optional list of 3 tuples (B1, B2, B3) per panel.
    """
    if isinstance(coeff, dict):
        coeff_list = [coeff, coeff, coeff]
        ground_truths_list = ground_truths_list or [(1.0, -0.6, -0.4)] * 3
    else:
        coeff_list = list(coeff)
        if len(coeff_list) != 3:
            raise ValueError("coeff must be a dict or a list of 3 coefficient dicts")
        ground_truths_list = ground_truths_list or [
            (1.0, -0.6, -0.4),   # equipart
            (2.0, -1.0, -1.0),   # cascade
            (2.0, -1.0, -1.0),   # dual_cascade
        ]
    if panel_labels is None:
        panel_labels = ['Equipartition', 'Forward Cascade', 'Dual Cascade']
    if sample_sizes is None:
        sample_sizes = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]

    term_names = {'dim_1': 'x2x3', 'dim_2': 'x1x3', 'dim_3': 'x1x2'}
    styles = {
        'dim_1': {'color': '#1f77b4', 'marker': 'o'},
        'dim_2': {'color': '#ff7f0e', 'marker': 's'},
        'dim_3': {'color': '#2ca02c', 'marker': 'D'},
    }
    legend_labels = [
        r'$\log_{10}(|\hat{B}_1-B_1|)$',
        r'$\log_{10}(|\hat{B}_2-B_2|)$',
        r'$\log_{10}(|\hat{B}_3-B_3|)$',
        r'$\log_{10}(|\hat{B}_1+\hat{B}_2+\hat{B}_3-0|)$',
    ]

    # Match Discussion 2 layout: prevent legend/title overlap and fill vertical space.
    label_fs = 14
    title_fs = 14
    tick_fs = 12
    legend_fs = 12

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    set_figure_position(x=100, y=100, width=1400, height=600)
    legend_handles = []

    for idx, ax in enumerate(axes):
        c = coeff_list[idx]
        gt_B1, gt_B2, gt_B3 = ground_truths_list[idx]
        gts = {'dim_1': gt_B1, 'dim_2': gt_B2, 'dim_3': gt_B3}

        for dim_key in ['dim_1', 'dim_2', 'dim_3']:
            term_name = term_names[dim_key]
            if dim_key not in c or term_name not in c[dim_key] or not c[dim_key][term_name]:
                continue
            values = c[dim_key][term_name]
            n_vals = len(values)
            x = sample_sizes[:n_vals]
            err = np.abs(np.array(values) - gts[dim_key])
            err = np.maximum(err, 1e-16)
            y = np.log10(err)
            style = styles[dim_key]
            h = ax.plot(x, y, linestyle='-', marker=style['marker'], color=style['color'],
                        linewidth=2, markersize=5)
            if idx == 0:
                legend_handles.append(h[0])

        x2x3 = c.get('dim_1', {}).get('x2x3', [])
        x1x3 = c.get('dim_2', {}).get('x1x3', [])
        x1x2 = c.get('dim_3', {}).get('x1x2', [])
        n_pts = min(len(x2x3), len(x1x3), len(x1x2))
        if n_pts > 0:
            summed = np.array(x2x3[:n_pts]) + np.array(x1x3[:n_pts]) + np.array(x1x2[:n_pts])
            err_sum = np.maximum(np.abs(summed - 0.0), 1e-16)
            y_sum = np.log10(err_sum)
            h_sum = ax.plot(sample_sizes[:n_pts], y_sum, linestyle='-', marker='^', color='#d62728',
                           linewidth=2, markersize=5)
            if idx == 0:
                legend_handles.append(h_sum[0])

        if idx == 0:
            ax.set_ylabel(r'semi-log scale error', fontsize=label_fs)
        ax.set_xlabel('Sample size', fontsize=label_fs)
        ax.set_title(panel_labels[idx], fontsize=title_fs)
        ax.grid(True, which='both', alpha=0.3)
        ax.tick_params(axis='both', labelsize=tick_fs)

    fig.tight_layout(rect=[0, 0, 1, 0.85])
    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc='upper center',
            bbox_to_anchor=(0.5, 1.01),
            ncol=len(legend_handles),
            frameon=True,
            fancybox=True,
            borderaxespad=0.35,
            fontsize=legend_fs,
            handlelength=2.0,
            handletextpad=0.6,
            columnspacing=1.2,
        )

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Cross-term vs sample plot saved to {save_path}")
    plt.show()


def to_latex(expr):
    expr = str(expr)
    expr = expr.replace('**', '^')
    expr = expr.replace('*', r'\cdot ')
    return expr

def plot_training_progress_grid(loss_history, coeff_history, final_expr, noise_level,
                                 save_dir=None):
    """
    Plots a 3x5 grid: 3 rows (dimensions), 5 columns (loss, x1, x2, x3, cross-term).
    Each subplot: y=quantity, x=epoch. Title includes noise_level.
    Final expression is printed as LaTeX on the leftmost plot of each row.
    Uses a color palette for each term.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    dims = [1, 2, 3]
    terms = {
        1: ['loss', 'x1', 'x2', 'x3', 'x2x3'],
        2: ['loss', 'x1', 'x2', 'x3', 'x1x3'],
        3: ['loss', 'x1', 'x2', 'x3', 'x1x2'],
    }
    ground_truth_coeffs = {
        1: {'x1': -0.2, 'x2': 1.0, 'x3': 2.0, 'x2x3': 1.0},
        2: {'x1': 1.0, 'x2': 0.1, 'x3': 3.0, 'x1x3': -0.6},
        3: {'x1': 2.0, 'x2': 3.0, 'x3': 0.1, 'x1x2': -0.4},
    }
    colors = ['C0', 'C1', 'C2', 'C3', 'C4']  # You can change these to any matplotlib color names
    fig, axes = plt.subplots(3, 5, figsize=(22, 12), constrained_layout=True)
    print_interval = 50
    epochs = np.arange(len(next(iter(loss_history.values())))) * print_interval
    for i, dim in enumerate(dims):
        for j, term in enumerate(terms[dim]):
            ax = axes[i, j]
            color = colors[j % len(colors)]
            if term == 'loss':
                ax.plot(epochs, loss_history[dim], label='Loss', color=color)
                ax.set_ylabel(f'Dim {dim}')
                ax.set_title(f'Loss (Noise={noise_level})')
            else:
                # Calculate log10 of absolute error from ground truth
                epsilon = 1e-12  # Small value to avoid log(0)
                coeff_values = np.array(coeff_history[dim][term])
                ground_truth_value = ground_truth_coeffs[dim][term]
                error = np.abs(coeff_values - ground_truth_value)
                log10_error = np.log10(error + epsilon)
                ax.plot(epochs, log10_error, label=f'log10(|{term}-gt|)', color=color)
                ax.set_title(f'log10(|{term}-gt|) (Noise={noise_level})')
            ax.set_xlabel('Epoch')
            ax.grid(True, alpha=0.3)
        # Print final expression as LaTeX on the leftmost plot of each row
        expr = final_expr[dim]
        if not isinstance(expr, str):
            expr = str(expr)
        axes[i, 0].text(0.05, 0.95, f'${to_latex(expr)}$', transform=axes[i, 0].transAxes,
                        fontsize=10, va='top', ha='left', color='purple', bbox=dict(facecolor='white', alpha=0.7))
    plt.suptitle(f'Training Progress (Noise Level: {noise_level})', fontsize=18)
    if save_dir:
        plt.savefig(os.path.join(save_dir, f'training_progress_grid_noise_{noise_level}.pdf'), 
                    dpi=300, bbox_inches='tight')
        print(f"Training progress grid plot saved to {os.path.join(save_dir, f'training_progress_grid_noise_{noise_level}.pdf')}")
    plt.show()
    
    

def plot_trajectory_comparison(mean_state_record, mean_state_pred, Time_record, save_path, 
                              method_name="FEX-framework", component_names=None):
    """
    Create comprehensive trajectory comparison plots.
    
    Args:
        mean_state_record (np.ndarray): Ground truth mean states (3, time_steps)
        mean_state_pred (np.ndarray): Predicted mean states (3, time_steps)
        Time_record (np.ndarray): Time points
        save_path (str): Path to save the plot
        method_name (str): Name of the prediction method (e.g., "Single Model", "Ensemble")
        component_names (list): Names for the components (default: ['u1', 'u2', 'u3'])
    """
    if component_names is None:
        component_names = ['u1', 'u2', 'u3']
    
    # Color & Style Setup
    colors = {'Ground-Truth': 'black', 'Prediction': 'orange'}
    linestyles = {'Ground-Truth': ':', 'Prediction': '-'}
    markers = {'Prediction': 'o'}
    
    # Create subplots
    fig, axs = plt.subplots(3, 1, figsize=(12, 15), sharex=True)
    
    for i in range(3):
        # True values
        mask_true = mean_state_record[i] != 0
        axs[i].plot(Time_record[mask_true], mean_state_record[i][mask_true], 
                    linestyle=linestyles['Ground-Truth'], color=colors['Ground-Truth'], 
                    linewidth=3, label=fr'Ground Truth $\langle u_{i+1} \rangle$')
        
        # Predicted values
        mask_pred = mean_state_pred[i] != 0
        axs[i].plot(Time_record[mask_pred], mean_state_pred[i][mask_pred], 
                   linestyle=linestyles['Prediction'], color=colors['Prediction'], 
                   linewidth=3, marker=markers['Prediction'], markersize=5, alpha=0.7,
                   label=fr'{method_name} $\langle u_{i+1} \rangle$')
        
        axs[i].set_ylabel(fr'Mean $u_{i+1}$', fontsize=15)
        axs[i].set_title(f'Component {i+1}', fontsize=18)
        axs[i].legend(loc='upper right', frameon=False, fontsize=12)
        axs[i].tick_params(axis='both', labelsize=12)
    
    axs[2].set_xlabel('Time', fontsize=15)
    plt.tight_layout()
    plt.suptitle(f'Mean Values of Components Over Time - {method_name}', fontsize=20, y=1.02)
    plt.subplots_adjust(top=0.9)
    
    # Save and show
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig

def plot_covariance_comparison(cov_state_record, cov_state_pred, Time_record, save_path=None, 
                              title_suffix="FEX-framework"):
    """
    Plot covariance comparison between ground truth and prediction.
    
    Args:
        cov_state_record (np.ndarray): Ground truth covariance (3, 3, time_steps)
        cov_state_pred (np.ndarray): Predicted covariance (3, 3, time_steps)
        Time_record (np.ndarray): Time points
        save_path (str): Path to save the plot
        title_suffix (str): Suffix for the title
    """
    fig, axs = plt.subplots(3, 3, figsize=(15, 15))
    
    colors = {'Ground-Truth': 'black', 'Prediction': 'orange'}
    linestyles = {'Ground-Truth': ':', 'Prediction': '-'}
    markers = {'Prediction': 'o'}
    
    for i in range(3):
        for j in range(3):
            # Ground truth
            #mask_true = cov_state_record[i, j] != 0
            #axs[i, j].plot(Time_record[mask_true], cov_state_record[i, j][mask_true], 
            axs[i, j].plot(Time_record, cov_state_record[i, j],
                          linestyle=linestyles['Ground-Truth'], color=colors['Ground-Truth'], 
                          linewidth=2, label='Ground Truth')
            
            # # Prediction
            #mask_pred = cov_state_pred[i, j] != 0
            #axs[i, j].plot(Time_record[mask_pred], cov_state_pred[i, j][mask_pred],
            axs[i, j].plot(Time_record, cov_state_pred[i, j],
                         linestyle=linestyles['Prediction'], color=colors['Prediction'], 
                         linewidth=2, marker=markers['Prediction'], markersize=4, alpha=0.7,
                         label=f'Prediction {title_suffix}')
            
            axs[i, j].set_title(f'Cov(u{i+1}, u{j+1})', fontsize=12)
            axs[i, j].set_xlabel('Time', fontsize=10)
            axs[i, j].set_ylabel('Covariance', fontsize=10)
            axs[i, j].legend(frameon=False, fontsize=8)
            axs[i, j].tick_params(axis='both', labelsize=8)
    
    plt.tight_layout()
    plt.suptitle(f'Covariance Comparison {title_suffix}', fontsize=16, y=1.02)
    plt.subplots_adjust(top=0.9)
    if save_path:
        plt.savefig(os.path.join(save_path, 'covariance_comparison.pdf'), dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig


def plot_mean_covariance_grid_ind_dep(Time_ind,
                                       mean_gt_ind,
                                       cov_gt_ind,
                                       mean_pred_ind,
                                       cov_pred_ind,
                                       Time_dep,
                                       mean_pred_dep,
                                       cov_pred_dep,
                                       t_ind_max: float = 20.0,
                                       t_dep_max: float = 10.0,
                                       save_path: str = None,
                                       legend_title: str = None,
                                       independent_label: str = "FEX-TFDM-independent",
                                       dependent_label: str = "FEX-TFDM-dependent",
                                       ground_truth_label: str = "Ground Truth",
                                       show_legend: bool = True,
                                       font_size: int = 18):
    """
    Plot a 3x4 grid:
      rows: u1, u2, u3
      col0: mean(u_i)
      col1..3: cov(u_i, u_j) with j = 1..3

    Shows:
      - ground truth (black) on independent time grid (Time_ind)
      - independent prediction (orange dashed) on Time_ind
      - dependent prediction (blue dash-dot) on Time_dep, plotted only up to t_dep_max
    """
    title_fs = label_fs = legend_fs = font_size

    mask_ind = Time_ind <= (t_ind_max + 1e-9)
    mask_dep = Time_dep <= (t_dep_max + 1e-9)
    Time_ind_plot = Time_ind[mask_ind]
    Time_dep_plot = Time_dep[mask_dep]

    fig, axs = plt.subplots(3, 4, figsize=(22, 12), sharex=True)

    row_names = ["u1", "u2", "u3"]
    col_titles = ["Mean", "Cov(·, u1)", "Cov(·, u2)", "Cov(·, u3)"]
    for c in range(4):
        axs[0, c].set_title(col_titles[c], fontsize=title_fs)

    colors = {"gt": "black", "ind": "#ff7f0e", "dep": "#1f77b4"}
    # Use a solid line for the independent prediction (dashed rendering can look
    # like "gaps" even when all points exist). Add markers every few points.
    linestyles = {"ind": "-", "dep": "-."}
    ind_marker = "o"
    # Roughly ~10-15 markers across the time axis (avoid heavy clutter).
    ind_markevery = max(1, len(Time_ind_plot) // 12)

    handles = []
    labels = []

    for i in range(3):
        # Mean
        ax = axs[i, 0]
        h_gt = ax.plot(Time_ind_plot, mean_gt_ind[i, mask_ind], color=colors["gt"], lw=2.0, label=ground_truth_label)[0]
        h_ind = ax.plot(
            Time_ind_plot,
            mean_pred_ind[i, mask_ind],
            color=colors["ind"],
            lw=2.0,
            ls=linestyles["ind"],
            marker=ind_marker,
            markersize=3.5,
            markevery=ind_markevery,
            label=independent_label,
        )[0]
        h_dep = ax.plot(
            Time_dep_plot,
            mean_pred_dep[i, mask_dep],
            color=colors["dep"],
            lw=2.0,
            ls=linestyles["dep"],
            label=dependent_label,
        )[0]
        ax.set_ylabel(row_names[i], fontsize=label_fs)
        ax.grid(True, alpha=0.25)
        if i == 0:
            handles = [h_gt, h_ind, h_dep]
            labels = [ground_truth_label, independent_label, dependent_label]

        # Covariance matrix elements
        for j in range(3):
            k = j  # cov(u_i, u_{k+1})
            ax = axs[i, j + 1]
            ax.plot(Time_ind_plot, cov_gt_ind[i, k, mask_ind], color=colors["gt"], lw=1.8, label=None)
            ax.plot(
                Time_ind_plot,
                cov_pred_ind[i, k, mask_ind],
                color=colors["ind"],
                lw=1.8,
                ls=linestyles["ind"],
                marker=ind_marker,
                markersize=2.8,
                markevery=ind_markevery,
                label=None,
            )
            ax.plot(Time_dep_plot, cov_pred_dep[i, k, mask_dep], color=colors["dep"], lw=1.8, ls=linestyles["dep"], label=None)
            ax.grid(True, alpha=0.25)

    for ax in axs.flatten():
        ax.tick_params(axis="both", labelsize=font_size)

    axs[2, 0].set_xlabel("Time (s)", fontsize=label_fs)
    for c in range(1, 4):
        axs[2, c].set_xlabel("Time (s)", fontsize=label_fs)

    # Leave a bit of headroom for a shared legend at the top (optional).
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    if show_legend and handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.97),
            ncol=len(handles),
            frameon=False,
            fancybox=True,
            title=legend_title,
            title_fontsize=legend_fs,
            fontsize=legend_fs,
            handlelength=2.2,
            columnspacing=1.4,
        )
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[INFO] Saved figure to: {save_path}")
    plt.show()
    return fig


def plot_log10_error_mean_covariance_grid_ind_dep(
    Time_ind,
    mean_gt_ind,
    cov_gt_ind,
    mean_pred_ind,
    cov_pred_ind,
    Time_dep,
    mean_pred_dep,
    cov_pred_dep,
    t_ind_max: float = 20.0,
    t_dep_max: float = 10.0,
    save_path: str = None,
    independent_label: str = "FEX-TFDM-independent (error)",
    dependent_label: str = "FEX-TFDM-dependent (error)",
    legend_title: str = None,
    eps: float = 1e-16,
):
    """
    Plot a 3x4 grid of log10 absolute errors:
      rows: u1, u2, u3
      col0: |mean_pred - mean_gt|
      col1..3: |cov_pred - cov_gt|

    Only two curves are shown: independent (orange) and dependent (blue).
    """
    # Discussion figures: force a single fixed fontsize everywhere.
    font_size = 18
    title_fs = 18
    label_fs = 18
    legend_fs = 18

    mask_ind = Time_ind <= (t_ind_max + 1e-9)
    mask_dep = Time_dep <= (t_dep_max + 1e-9)
    # Drop the first point (t=0) for nicer visualization (often large transients)
    Time_ind_masked = Time_ind[mask_ind]
    Time_dep_masked = Time_dep[mask_dep]
    Time_ind_plot = Time_ind_masked[1:]
    Time_dep_plot = Time_dep_masked[1:]
    n_dep_plot = len(Time_dep_plot)  # equals (Nt_dep + 1) - 1

    fig, axs = plt.subplots(3, 4, figsize=(22, 12), sharex=True)

    row_names = ["u1", "u2", "u3"]
    col_titles = ["log10|mean error|", "log10|cov(·, u1) error|", "log10|cov(·, u2) error|", "log10|cov(·, u3) error|"]
    for c in range(4):
        axs[0, c].set_title(col_titles[c], fontsize=title_fs)

    colors = {"ind": "#ff7f0e", "dep": "#1f77b4"}
    linestyles = {"ind": "-", "dep": "-."}
    ind_marker = "o"
    ind_markevery = max(1, len(Time_ind_plot) // 12)

    handles = []
    labels = []

    # Dependent ground truth slice should match `mean_pred_dep[..., mask_dep]` BEFORE dropping t=0.
    dep_len = np.sum(mask_dep)
    mean_gt_dep = mean_gt_ind[:, :dep_len]  # includes t=0
    cov_gt_dep = cov_gt_ind[:, :, :dep_len]  # includes t=0

    for i in range(3):
        ax = axs[i, 0]

        err_ind = np.abs(mean_pred_ind[i, mask_ind][1:] - mean_gt_ind[i, mask_ind][1:])
        y_ind = np.log10(np.maximum(err_ind, eps))
        h_ind = ax.plot(
            Time_ind_plot,
            y_ind,
            color=colors["ind"],
            lw=2.0,
            ls=linestyles["ind"],
            marker=ind_marker,
            markersize=3.5,
            markevery=ind_markevery,
            label=independent_label,
        )[0]

        err_dep = np.abs(mean_pred_dep[i, mask_dep][1:] - mean_gt_dep[i, 1:])
        y_dep = np.log10(np.maximum(err_dep, eps))
        h_dep = ax.plot(
            Time_dep_plot,
            y_dep,
            color=colors["dep"],
            lw=2.0,
            ls=linestyles["dep"],
            label=dependent_label,
        )[0]

        ax.set_ylabel(row_names[i], fontsize=label_fs)
        ax.grid(True, alpha=0.25)

        if i == 0:
            handles = [h_ind, h_dep]
            labels = [independent_label, dependent_label]

        # Covariance elements errors
        for j in range(3):
            k = j
            ax = axs[i, j + 1]

            err_ind_cov = np.abs(
                cov_pred_ind[i, k, mask_ind][1:] - cov_gt_ind[i, k, mask_ind][1:]
            )
            y_ind_cov = np.log10(np.maximum(err_ind_cov, eps))
            ax.plot(
                Time_ind_plot,
                y_ind_cov,
                color=colors["ind"],
                lw=1.8,
                ls=linestyles["ind"],
                marker=ind_marker,
                markersize=2.8,
                markevery=ind_markevery,
                label=None,
            )

            err_dep_cov = np.abs(cov_pred_dep[i, k, mask_dep][1:] - cov_gt_dep[i, k, 1:])
            y_dep_cov = np.log10(np.maximum(err_dep_cov, eps))
            ax.plot(
                Time_dep_plot,
                y_dep_cov,
                color=colors["dep"],
                lw=1.8,
                ls=linestyles["dep"],
                label=None,
            )
            ax.grid(True, alpha=0.25)

    for ax in axs.flatten():
        ax.tick_params(axis="both", labelsize=font_size)

    axs[2, 0].set_xlabel("Time (s)", fontsize=label_fs)
    for c in range(1, 4):
        axs[2, c].set_xlabel("Time (s)", fontsize=label_fs)

    fig.tight_layout(rect=[0, 0, 1, 0.9])
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.97),
            ncol=len(handles),
            frameon=False,
            fancybox=True,
            title=legend_title,
            title_fontsize=18,
            fontsize=legend_fs,
            handlelength=2.2,
            columnspacing=1.4,
        )

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[INFO] Saved figure to: {save_path}")
    plt.show()
    return fig
    
def plot_mean_comparison(mean_state_record, mean_state_pred, Time_record, save_path=None, 
                              title_suffix="FEX-framework"):
    """
    Plot mean comparison between ground truth and prediction.
    
    Args:
        mean_state_record (np.ndarray): Ground truth mean (3, time_steps)
        mean_state_pred (np.ndarray): Predicted mean (3, time_steps)
        Time_record (np.ndarray): Time points
        save_path (str): Path to save the plot
        title_suffix (str): Suffix for the title
    """
    
    # Plot each component separately
    component_names = ['u1', 'u2', 'u3']
    fig, axs = plt.subplots(3, 1, figsize=(12, 15), sharex=True)

    # Color & Style Setup
    colors = {'Ground-Truth': 'black', 'Prediction': 'orange'}
    linestyles = {'Ground-Truth': ':', 'Prediction': '-'}
    markers = {'Prediction': 'o'}

    for i in range(3):
        # True values
        mask_true = mean_state_record[i] != 0
        axs[i].plot(Time_record[mask_true], mean_state_record[i][mask_true], 
                linestyle=linestyles['Ground-Truth'], color=colors['Ground-Truth'], linewidth=3,
                label=fr'Ground Truth $\langle u_{i+1} \rangle$')
    
        # Predicted values
        mask_pred = mean_state_pred[i] != 0
        axs[i].plot(Time_record[mask_pred], mean_state_pred[i][mask_pred], 
               linestyle=linestyles['Prediction'], color=colors['Prediction'], 
               linewidth=3, marker=markers['Prediction'], markersize=5, alpha=0.7,
               label=fr'Prediction {title_suffix} $\langle u_{i+1} \rangle$')
    
        axs[i].set_ylabel(fr'Mean $u_{i+1}$', fontsize=15)
        axs[i].set_title(f'Component {i+1}', fontsize=18)
        axs[i].legend(loc='upper right', frameon=False, fontsize=12)
        axs[i].tick_params(axis='both', labelsize=12)

    axs[2].set_xlabel('Time', fontsize=15)
    plt.tight_layout()
    plt.suptitle(f'Mean Values of Components Over Time {title_suffix}', fontsize=20, y=1.02)
    plt.subplots_adjust(top=0.9)  # Adjust top to make room for the title
    if save_path:
        plt.savefig(os.path.join(save_path, 'mean_components_over_time.pdf'), dpi=300, bbox_inches='tight')
    plt.show()
    return fig
    

def plot_mean_comparison_ensemble(mean_state_record, mean_state_pred_single, mean_state_pred_ensemble, Time_record, save_path=None, 
                              title_suffix="FEX-framework"):
    """
    Plot mean comparison between ground truth, single NN, and ensemble NN predictions together.
    
    Args:
        mean_state_record (np.ndarray): Ground truth mean (3, time_steps)
        mean_state_pred_single (np.ndarray): Single NN predicted mean (3, time_steps)
        mean_state_pred_ensemble (np.ndarray): Ensemble NN predicted mean (3, time_steps)
        Time_record (np.ndarray): Time points
        save_path (str): Path to save the plot
        title_suffix (str): Suffix for the title
    """
    
    # Plot each component separately
    component_names = ['u1', 'u2', 'u3']
    fig, axs = plt.subplots(3, 1, figsize=(12, 15), sharex=True)

    # Color & Style Setup - using the requested color scheme
    colors = {'Ground-Truth': 'black', 'Single Neural Network': 'orange', 'Ensemble Neural Network': 'blue'}
    linestyles = {'Ground-Truth': ':', 'Single Neural Network': '-', 'Ensemble Neural Network': '-'}
    markers = {'Single Neural Network': 'o', 'Ensemble Neural Network': 's'}

    for i in range(3):
        # True values
        mask_true = mean_state_record[i] != 0
        axs[i].plot(Time_record[mask_true], mean_state_record[i][mask_true], 
                linestyle=linestyles['Ground-Truth'], color=colors['Ground-Truth'], linewidth=3,
                label=fr'Ground Truth $\langle u_{i+1} \rangle$')
    
        # Single NN predicted values
        mask_pred_single = mean_state_pred_single[i] != 0
        axs[i].plot(Time_record[mask_pred_single], mean_state_pred_single[i][mask_pred_single], 
               linestyle=linestyles['Single Neural Network'], color=colors['Single Neural Network'], 
               linewidth=2, marker=markers['Single Neural Network'], markersize=4, alpha=0.7,
               label=fr'Single NN $\langle u_{i+1} \rangle$')
        
        # Ensemble NN predicted values
        mask_pred_ensemble = mean_state_pred_ensemble[i] != 0
        axs[i].plot(Time_record[mask_pred_ensemble], mean_state_pred_ensemble[i][mask_pred_ensemble], 
               linestyle=linestyles['Ensemble Neural Network'], color=colors['Ensemble Neural Network'], 
               linewidth=2, marker=markers['Ensemble Neural Network'], markersize=4, alpha=0.7,
               label=fr'Ensemble NN $\langle u_{i+1} \rangle$')
    
        axs[i].set_ylabel(fr'Mean $u_{i+1}$', fontsize=15)
        axs[i].set_title(f'Component {i+1}', fontsize=18)
        axs[i].legend(loc='upper right', frameon=False, fontsize=12)
        axs[i].tick_params(axis='both', labelsize=12)

    axs[2].set_xlabel('Time', fontsize=15)
    plt.tight_layout()
    plt.suptitle(f'Mean Values Comparison {title_suffix}', fontsize=20, y=1.02)
    plt.subplots_adjust(top=0.9)  # Adjust top to make room for the title
    if save_path:
        plt.savefig(os.path.join(save_path, 'mean_components_comparison.pdf'), dpi=300, bbox_inches='tight')
    plt.show()
    return fig


def plot_covariance_comparison_ensemble(cov_state_record, cov_state_pred_single, cov_state_pred_ensemble, Time_record, save_path=None, 
                              title_suffix="FEX-framework"):
    """
    Plot covariance comparison between ground truth, single NN, and ensemble NN predictions together.
    
    Args:
        cov_state_record (np.ndarray): Ground truth covariance (3, 3, time_steps)
        cov_state_pred_single (np.ndarray): Single NN predicted covariance (3, 3, time_steps)
        cov_state_pred_ensemble (np.ndarray): Ensemble NN predicted covariance (3, 3, time_steps)
        Time_record (np.ndarray): Time points
        save_path (str): Path to save the plot
        title_suffix (str): Suffix for the title
    """
    fig, axs = plt.subplots(3, 3, figsize=(15, 15))
    
    colors = {'Ground-Truth': 'black', 'Single Neural Network': 'orange', 'Ensemble Neural Network': 'blue'}
    linestyles = {'Ground-Truth': ':', 'Single Neural Network': '-', 'Ensemble Neural Network': '-'}
    markers = {'Single Neural Network': 'o', 'Ensemble Neural Network': 's'}
    
    for i in range(3):
        for j in range(3):
            # Ground truth
            mask_true = cov_state_record[i, j] != 0
            axs[i, j].plot(Time_record[mask_true], cov_state_record[i, j][mask_true], 
                          linestyle=linestyles['Ground-Truth'], color=colors['Ground-Truth'], 
                          linewidth=2, label='Ground Truth')
            
            # Single NN prediction
            mask_pred_single = cov_state_pred_single[i, j] != 0
            axs[i, j].plot(Time_record[mask_pred_single], cov_state_pred_single[i, j][mask_pred_single], 
                         linestyle=linestyles['Single Neural Network'], color=colors['Single Neural Network'], 
                         linewidth=2, marker=markers['Single Neural Network'], markersize=3, alpha=0.7,
                         label='Single NN')
            
            # Ensemble NN prediction
            mask_pred_ensemble = cov_state_pred_ensemble[i, j] != 0
            axs[i, j].plot(Time_record[mask_pred_ensemble], cov_state_pred_ensemble[i, j][mask_pred_ensemble], 
                         linestyle=linestyles['Ensemble Neural Network'], color=colors['Ensemble Neural Network'], 
                         linewidth=2, marker=markers['Ensemble Neural Network'], markersize=3, alpha=0.7,
                         label='Ensemble NN')
            
            axs[i, j].set_title(f'Cov(u{i+1}, u{j+1})', fontsize=12)
            axs[i, j].set_xlabel('Time', fontsize=10)
            axs[i, j].set_ylabel('Covariance', fontsize=10)
            axs[i, j].legend(frameon=False, fontsize=8)
            axs[i, j].tick_params(axis='both', labelsize=8)
    
    plt.tight_layout()
    plt.suptitle(f'Covariance Comparison {title_suffix}', fontsize=16, y=1.02)
    plt.subplots_adjust(top=0.9)
    
    if save_path:
        plt.savefig(os.path.join(save_path, 'covariance_comparison.pdf'), dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig
    
    
def plot_energy_comparison(Energy_MC_all, Energy_MC_pred, Time_record, save_path=None, title_suffix="FEX-framework"):
    """
    Plot energy comparison between ground truth and prediction.
    
    Args:
        Energy_MC_all (np.ndarray): Ground truth energy (4, time_steps)
        Energy_MC_pred (np.ndarray): Predicted energy (4, time_steps)
        Time_record (np.ndarray): Time points
        save_path (str): Path to save the plot
        title_suffix (str): Suffix for the title
    """
    fig, axs = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    energy_labels = ['Total', 'Mode 1', 'Mode 2', 'Mode 3']
    energy_keys = ['total', 'u1', 'u2', 'u3']
    colors = {'Ground-Truth': 'black', 'Prediction': 'orange'}

    for idx, (label, key) in enumerate(zip(energy_labels, energy_keys)):
        ax = axs[idx // 2, idx % 2]
        mask_truth = Energy_MC_all[idx] != 0
        mask_pred = Energy_MC_pred[idx] != 0
        ax.plot(Time_record[mask_truth], Energy_MC_all[idx][mask_truth], 
                color=colors['Ground-Truth'], label=f'{label} (Truth)', linewidth=2)
        ax.plot(Time_record[mask_pred], Energy_MC_pred[idx][mask_pred], 
                color=colors['Prediction'], label=f'{label} (Prediction)', 
                linestyle='--', linewidth=2)
        ax.set_title(label)
        ax.set_xlabel('Time')
        ax.set_ylabel('Energy')
        ax.legend(frameon=False)
    
    plt.tight_layout()
    plt.suptitle(f'Energy Comparison {title_suffix}', fontsize=16, y=1.02)
    plt.subplots_adjust(top=0.9)
    
    if save_path:
        plt.savefig(os.path.join(save_path, 'energy_comparison.pdf'), dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig


def plot_third_order_moments(moment3_state_record, moment3_state_pred, Time_record, save_path=None, title_suffix="FEX-framework"):
    """
    Plot third-order moments comparison between ground truth and prediction.
    
    Args:
        moment3_state_record (np.ndarray): Ground truth 3rd moments (3, 3, 3, time_steps)
        moment3_state_pred (np.ndarray): Predicted 3rd moments (3, 3, 3, time_steps)
        Time_record (np.ndarray): Time points
        save_path (str): Path to save the plot
        title_suffix (str): Suffix for the title
    """
    fig, axs = plt.subplots(4, 1, figsize=(12, 20), sharex=True)
    moment_indices = [(0, 1, 2), (0, 1, 1), (0, 2, 2), (1, 1, 2)]
    moment_labels = [r'$\langle M_{123} \rangle$', r'$\langle M_{122} \rangle$', 
                    r'$\langle M_{133} \rangle$', r'$\langle M_{223} \rangle$']

    # Color & Style Setup
    colors = {'Ground-Truth': 'black', 'Prediction': 'orange'}
    linestyles = {'Ground-Truth': ':', 'Prediction': '-'}
    markers = {'Prediction': 'o'}

    for idx, (i, j, k) in enumerate(moment_indices):
        # True 3rd-order moment values
        mask_true = moment3_state_record[i, j, k, :] != 0
        axs[idx].plot(Time_record[mask_true], moment3_state_record[i, j, k, mask_true], 
                     linestyle=linestyles['Ground-Truth'], color=colors['Ground-Truth'], linewidth=3,
                     label=f'Ground Truth {moment_labels[idx]}')
        
        # Predicted 3rd-order moment values
        mask_pred = moment3_state_pred[i, j, k, :] != 0
        axs[idx].plot(Time_record[mask_pred], moment3_state_pred[i, j, k, mask_pred], 
                     linestyle=linestyles['Prediction'], color=colors['Prediction'], 
                     linewidth=3, marker=markers['Prediction'], markersize=5, alpha=0.7,
                     label=f'{title_suffix} {moment_labels[idx]}')
        
        axs[idx].set_ylabel(f'3rd Moment', fontsize=15)
        axs[idx].set_title(f'{moment_labels[idx]}', fontsize=18)
        axs[idx].legend(loc='upper right', frameon=False, fontsize=12)
        axs[idx].tick_params(axis='both', labelsize=12)

    axs[3].set_xlabel('Time', fontsize=15)
    plt.tight_layout()
    plt.suptitle(f'Third-Order Moments Over Time {title_suffix}', fontsize=20, y=1.02)
    plt.subplots_adjust(top=0.95)
    
    if save_path:
        plt.savefig(os.path.join(save_path, 'third_order_moments_over_time.pdf'), dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig


def plot_third_order_moments_2x2(
    moment3_state_record,
    moment3_state_pred,
    Time_record,
    save_path=None,
    title_suffix="FEX-framework",
):
    """
    Plot selected 3rd-order moments in a 2x2 grid.
    Uses the same moment indices as `plot_third_order_moments`.
    """
    # Discussion figures: force a single fixed fontsize everywhere.
    font_size = 18
    label_fs = 18
    title_fs = 18
    legend_fs = 18

    fig, axs = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    axs = axs.flatten()

    moment_indices = [(0, 1, 2), (0, 1, 1), (0, 2, 2), (1, 1, 2)]
    moment_labels = [
        r'$\langle M_{123} \rangle$',
        r'$\langle M_{122} \rangle$',
        r'$\langle M_{133} \rangle$',
        r'$\langle M_{223} \rangle$',
    ]

    colors = {"Ground-Truth": "black", "Prediction": "orange"}
    linestyles = {"Ground-Truth": ":", "Prediction": "-"}
    markers = {"Prediction": "o"}

    for idx_plot, (i, j, k) in enumerate(moment_indices):
        ax = axs[idx_plot]

        mask_true = moment3_state_record[i, j, k, :] != 0
        ax.plot(
            Time_record[mask_true],
            moment3_state_record[i, j, k, mask_true],
            linestyle=linestyles["Ground-Truth"],
            color=colors["Ground-Truth"],
            linewidth=2.5,
            label=f"Ground Truth {moment_labels[idx_plot]}",
        )

        mask_pred = moment3_state_pred[i, j, k, :] != 0
        ax.plot(
            Time_record[mask_pred],
            moment3_state_pred[i, j, k, mask_pred],
            linestyle=linestyles["Prediction"],
            color=colors["Prediction"],
            linewidth=2.5,
            marker=markers["Prediction"],
            markersize=4.5,
            alpha=0.8,
            label=f"{title_suffix} {moment_labels[idx_plot]}",
        )

        ax.set_title(moment_labels[idx_plot], fontsize=title_fs)
        ax.set_ylabel("3rd Moment", fontsize=label_fs)
        ax.grid(True, alpha=0.25)
        ax.tick_params(axis="both", labelsize=font_size)
        ax.legend(frameon=False, fontsize=font_size, loc="best")

    axs[2].set_xlabel("Time", fontsize=label_fs)
    axs[3].set_xlabel("Time", fontsize=label_fs)

    plt.tight_layout()
    plt.suptitle(
        f"Third-Order Moments Over Time (2x2) {title_suffix}",
        fontsize=font_size,
        y=1.02,
    )
    plt.subplots_adjust(top=0.88)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[INFO] Saved figure to: {save_path}")
    plt.show()
    return fig


def plot_third_order_moments_ind_dep_2x2(
    moment3_state_record_ind,
    moment3_state_pred_ind,
    moment3_state_pred_dep,
    Time_ind,
    Time_dep,
    save_path=None,
    title_suffix="FEX-framework",
    legend_title=None,
    ground_truth_label="Ground Truth",
    independent_label="Independent",
    dependent_label="Dependent (t<=10)",
    show_legend: bool = True,
):
    """
    2x2 grid of selected third-order moments, showing:
      - ground truth (black) on Time_ind
      - independent prediction (orange) on Time_ind
      - dependent prediction (blue dash-dot) on Time_dep
    """
    # Discussion figures: force a single fixed fontsize everywhere.
    font_size = 18
    label_fs = 18
    title_fs = 18
    legend_fs = 18

    fig, axs = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    axs = axs.flatten()
    for ax in axs:
        ax.tick_params(axis="both", labelsize=font_size)

    moment_indices = [(0, 1, 2), (0, 1, 1), (0, 2, 2), (1, 1, 2)]
    moment_labels = [
        r'$\langle M_{123} \rangle$',
        r'$\langle M_{122} \rangle$',
        r'$\langle M_{133} \rangle$',
        r'$\langle M_{223} \rangle$',
    ]

    colors = {"gt": "black", "ind": "#ff7f0e", "dep": "#1f77b4"}
    # Make ground-truth a solid straight line (matches user expectation).
    linestyles = {"gt": "-", "ind": "-", "dep": "-."}
    marker_ind = "o"
    markevery = max(1, len(Time_ind) // 12)

    handles = []
    labels = []

    for idx_plot, (i, j, k) in enumerate(moment_indices):
        ax = axs[idx_plot]

        # Ground truth
        mask_gt = moment3_state_record_ind[i, j, k, :] != 0
        h_gt = ax.plot(
            Time_ind[mask_gt],
            moment3_state_record_ind[i, j, k, mask_gt],
            linestyle=linestyles["gt"],
            color=colors["gt"],
            linewidth=2.5,
        )[0]

        # Independent prediction
        mask_ind = moment3_state_pred_ind[i, j, k, :] != 0
        h_ind = ax.plot(
            Time_ind[mask_ind],
            moment3_state_pred_ind[i, j, k, mask_ind],
            linestyle=linestyles["ind"],
            color=colors["ind"],
            linewidth=2.5,
            marker=marker_ind,
            markersize=3.5,
            markevery=markevery,
        )[0]

        # Dependent prediction (only first Nt_dep+1 samples)
        mask_dep = moment3_state_pred_dep[i, j, k, :] != 0
        h_dep = ax.plot(
            Time_dep[mask_dep],
            moment3_state_pred_dep[i, j, k, mask_dep],
            linestyle=linestyles["dep"],
            color=colors["dep"],
            linewidth=2.5,
        )[0]

        ax.set_title(moment_labels[idx_plot], fontsize=title_fs)
        ax.set_ylabel("3rd Moment", fontsize=label_fs)
        ax.grid(True, alpha=0.25)

        if idx_plot == 0:
            handles = [h_gt, h_ind, h_dep]
            labels = [ground_truth_label, independent_label, dependent_label]

    axs[2].set_xlabel("Time (s)", fontsize=label_fs)
    axs[3].set_xlabel("Time (s)", fontsize=label_fs)

    fig.tight_layout(rect=[0, 0, 1, 0.9])
    if show_legend and handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.97),
            ncol=len(handles),
            frameon=False,
            fancybox=True,
            title=legend_title,
            fontsize=font_size,
            title_fontsize=font_size if legend_title else None,
            handlelength=2.2,
            columnspacing=1.4,
        )

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[INFO] Saved figure to: {save_path}")
    plt.show()
    return fig


def plot_discussion_choice3_composite(
    save_path: str,
    u_all: np.ndarray,
    u_pred_all: np.ndarray,
    u_pred_dependent: np.ndarray | None,
    dt: float,
    Time_record: np.ndarray,
    Time_dep: np.ndarray,
    mean_state_record_independent: np.ndarray,
    cov_state_record_independent: np.ndarray,
    mean_state_pred_independent: np.ndarray,
    cov_state_pred_independent: np.ndarray,
    mean_state_pred_dependent: np.ndarray,
    cov_state_pred_dependent: np.ndarray,
    moment3_state_record: np.ndarray,
    moment3_state_pred: np.ndarray,
    moment3_state_pred_dependent: np.ndarray,
    TIME_AMOUNT: float = 20.0,
    TIME_DEP_AMOUNT: float = 10.0,
    params_name: str = "Equipart",
    font_size: int = 20,
):
    """
    Build one composite figure from the four panels (order: t0_20, t0_10_dep, mean_cov, third_order).
    Layout: left column = dep (1x3) top, t0_20 (2x3) bottom; right column = mean_cov top, third_order 2x2 bottom.
    Orange box + 'independent' on t0_20; blue box + 'dependent' on t0_10_dep.
    Legend centered in header; 'Equipart' (or params_name) centered in footer. All font 20.
    """
    import tempfile
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt_comp
    import matplotlib.image as mpimg
    from matplotlib.gridspec import GridSpec

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        dep_png = os.path.join(tmpdir, "t0_10_dep.png")
        ind_png = os.path.join(tmpdir, "t0_20.png")
        mean_cov_png = os.path.join(tmpdir, "mean_cov.png")
        third_png = os.path.join(tmpdir, "third.png")

        # 1) Dependent 1x3 (t=0,4,8)
        plot_triad_3d_time_grid_matplotlib_cloud_3x3_times(
            u_gt=u_all,
            u_ind=u_pred_all,
            u_dep=u_pred_dependent,
            dt=dt,
            time_points=[0, 4, 8],
            save_path=dep_png,
            grid_rows=1,
            grid_cols=3,
            elev=20,
            azim=-60,
            sample_size=15000,
            point_size=6.0,
            opacity=0.55,
            cmap="turbo",
        )
        # 2) Independent 2x3 (t=0,4,8,12,16,20)
        plot_triad_3d_time_grid_matplotlib_cloud_3x3_times(
            u_gt=u_all,
            u_ind=u_pred_all,
            u_dep=u_pred_dependent,
            dt=dt,
            time_points=[0, 4, 8, 12, 16, 20],
            save_path=ind_png,
            grid_rows=2,
            grid_cols=3,
            elev=20,
            azim=-60,
            sample_size=15000,
            point_size=6.0,
            opacity=0.55,
            cmap="turbo",
        )
        plt.close("all")

        # 3) Mean/covariance 3x4 (no internal legend; composite has one in header)
        # Use larger font so labels stay readable when embedded in the composite.
        plot_mean_covariance_grid_ind_dep(
            Time_ind=Time_record,
            mean_gt_ind=mean_state_record_independent,
            cov_gt_ind=cov_state_record_independent,
            mean_pred_ind=mean_state_pred_independent,
            cov_pred_ind=cov_state_pred_independent,
            Time_dep=Time_dep,
            mean_pred_dep=mean_state_pred_dependent,
            cov_pred_dep=cov_state_pred_dependent,
            t_ind_max=TIME_AMOUNT,
            t_dep_max=TIME_DEP_AMOUNT,
            save_path=mean_cov_png,
            legend_title=None,
            ground_truth_label="Ground Truth",
            independent_label="FEX-TFDM-independent",
            dependent_label="FEX-TFDM-dependent",
            show_legend=False,
            font_size=26,
        )
        plt.close("all")

        # 4) Third-order 2x2 (no internal legend)
        plot_third_order_moments_ind_dep_2x2(
            moment3_state_record_ind=moment3_state_record,
            moment3_state_pred_ind=moment3_state_pred,
            moment3_state_pred_dep=moment3_state_pred_dependent,
            Time_ind=Time_record,
            Time_dep=Time_dep,
            save_path=third_png,
            title_suffix=params_name,
            legend_title=None,
            ground_truth_label="Ground Truth",
            independent_label="FEX-TFDM-independent",
            dependent_label="FEX-TFDM-dependent",
            show_legend=False,
        )
        plt.close("all")

        # Load images
        img_dep = mpimg.imread(dep_png)
        img_ind = mpimg.imread(ind_png)
        img_mean_cov = mpimg.imread(mean_cov_png)
        img_third = mpimg.imread(third_png)

    # Composite figure: header legend + 2x2 content + footer (Equipart)
    fig = plt_comp.figure(figsize=(20, 14))
    gs = GridSpec(4, 2, figure=fig, height_ratios=[0.12, 1, 1, 0.08], hspace=0.25, wspace=0.12)

    ax_legend = fig.add_subplot(gs[0, :])
    ax_legend.axis("off")
    # Centered legend in header.
    from matplotlib.lines import Line2D
    leg_handles = [
        Line2D([0], [0], color="black", lw=3, label="Ground Truth"),
        Line2D([0], [0], color="#ff7f0e", lw=3, label="FEX-TFDM-independent"),
        Line2D([0], [0], color="#1f77b4", lw=3, label="FEX-TFDM-dependent"),
    ]
    ax_legend.legend(
        handles=leg_handles,
        loc="center",
        ncol=3,
        fontsize=font_size,
        frameon=False,
        handlelength=2.0,
        columnspacing=1.4,
    )

    ax_dep = fig.add_subplot(gs[1, 0])
    ax_dep.imshow(img_dep)
    ax_dep.axis("off")
    # Blue box around dependent panel
    for spine in ax_dep.spines.values():
        spine.set_visible(True)
    ax_dep.spines["top"].set_color("blue")
    ax_dep.spines["top"].set_linewidth(4)
    ax_dep.spines["bottom"].set_color("blue")
    ax_dep.spines["bottom"].set_linewidth(4)
    ax_dep.spines["left"].set_color("blue")
    ax_dep.spines["left"].set_linewidth(4)
    ax_dep.spines["right"].set_color("blue")
    ax_dep.spines["right"].set_linewidth(4)
    ax_dep.text(0.5, 1.08, "dependent", transform=ax_dep.transAxes, ha="center", fontsize=font_size, color="blue")

    ax_ind = fig.add_subplot(gs[2, 0])
    ax_ind.imshow(img_ind)
    ax_ind.axis("off")
    # Orange box around independent panel
    for spine in ax_ind.spines.values():
        spine.set_visible(True)
    ax_ind.spines["top"].set_color("#ff7f0e")
    ax_ind.spines["top"].set_linewidth(4)
    ax_ind.spines["bottom"].set_color("#ff7f0e")
    ax_ind.spines["bottom"].set_linewidth(4)
    ax_ind.spines["left"].set_color("#ff7f0e")
    ax_ind.spines["left"].set_linewidth(4)
    ax_ind.spines["right"].set_color("#ff7f0e")
    ax_ind.spines["right"].set_linewidth(4)
    ax_ind.text(0.5, 1.08, "independent", transform=ax_ind.transAxes, ha="center", fontsize=font_size, color="#ff7f0e")

    ax_mc = fig.add_subplot(gs[1, 1])
    ax_mc.imshow(img_mean_cov)
    ax_mc.axis("off")
    ax_mc.set_title("Mean & Covariance", fontsize=font_size)

    ax_third = fig.add_subplot(gs[2, 1])
    ax_third.imshow(img_third)
    ax_third.axis("off")
    ax_third.set_title("Third-order moments", fontsize=font_size)

    ax_footer = fig.add_subplot(gs[3, :])
    ax_footer.axis("off")
    ax_footer.text(0.5, 0.5, params_name, transform=ax_footer.transAxes, ha="center", va="center", fontsize=font_size)

    plt_comp.savefig(save_path, dpi=300, bbox_inches="tight")
    if save_path.lower().endswith(".pdf"):
        png_path = save_path[:-4] + ".png"
        plt_comp.savefig(png_path, dpi=300, bbox_inches="tight")
        print(f"[INFO] Saved composite to: {png_path}")
    print(f"[INFO] Saved composite to: {save_path}")
    plt_comp.close(fig)
    return None


def _shade_training_domain(ax, end=10.0):
    """Grey band over the timestamp-Gaussian training interval."""
    ax.axvspan(0.0, float(end), facecolor='0.75', alpha=0.38, zorder=0, linewidth=0)


def _training_domain_handle():
    from matplotlib.patches import Patch
    return Patch(facecolor='0.75', edgecolor='none', alpha=0.38, label='Training domain')


def _matched_gaussian(rollout):
    """OLS Gaussian that belongs on this stage: plain fit, or the feedback refit."""
    if rollout.get('feedback'):
        return rollout.get('gaussian_feedback'), 'OLS + Gaussian + feedback', '#882255', ':'
    return rollout.get('gaussian_ols'), 'OLS + Gaussian', '#0072B2', '--'


def plot_discussion_cov_moments_grid(
    packs,
    save_path,
    row_labels,
    fs=28,
    log_label="discussion cov/moments grid",
):
    """
    N×8 panels: rows = regimes; column 0 = ‖⟨u⟩‖₂; columns 1–3 = cov(u_i,u_i);
    columns 4–7 = selected third moments.
    Curves: ground truth (black), FEX-TFDM (orange), FEX-SRAN (pink), FEX-VAE (green).

    ``packs`` are dicts from ``discussion_choice5_rollout(..., plot_composite=False)``.
    """
    from matplotlib.lines import Line2D

    feedback_stage = bool(packs and packs[0].get('feedback', False))
    method_prefix = 'Feedback-FEX-' if feedback_stage else 'FEX-'
    labels = {m: method_prefix + m for m in ('TFDM', 'SRAN', 'VAE')}
    gauss_specs = ((('OLS + Gaussian + feedback', '#882255', ':', 'gaussian_feedback'),)
                   if feedback_stage else
                   (('OLS + Gaussian', '#0072B2', '--', 'gaussian_ols'),))
    available = packs[0].get('feedback_methods')
    available = set(available) if available is not None else {'TFDM', 'SRAN', 'VAE'}
    nrows = len(packs)
    assert nrows == len(row_labels)
    moment_idx = [(0, 1, 2), (0, 1, 1), (0, 2, 2), (1, 1, 2)]
    moment_latex = [
        r"$\langle M_{123} \rangle$",
        r"$\langle M_{122} \rangle$",
        r"$\langle M_{133} \rangle$",
        r"$\langle M_{223} \rangle$",
    ]
    col_labels = [
        r"$\|\langle\mathbf{u}\rangle\|_2$",
        r"$\mathrm{cov}(u_1,u_1)$",
        r"$\mathrm{cov}(u_2,u_2)$",
        r"$\mathrm{cov}(u_3,u_3)$",
    ] + moment_latex

    ncols = 8
    fig_h = max(6.5, 10.0 * nrows / 3.0)
    fig_w = 28.0 * ncols / 7.0
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), sharex=False)
    if nrows == 1:
        axes = np.asarray([axes])

    # Row names (Equipartition, …) are long: slightly smaller than titles; ticks a bit below fs.
    fs_row_label = max(12, int(fs) - 8)
    tick_fs = max(13, int(fs) - 5)
    title_fs = fs

    gt_color = "black"
    tfdm_color = "#ff7f0e"
    sran_color = "#e377c2"
    vae_color = "#2ca02c"

    last_row = nrows - 1
    for row, (axrow, pack, rlabel) in enumerate(zip(axes, packs, row_labels)):
        Time_ind = np.asarray(pack["Time_ind"], dtype=float).ravel()
        mean_gt = pack["mean_gt"]
        mean_tfdm = pack["mean_pred_tfdm"]
        mean_sran = pack.get("mean_pred_sran", mean_tfdm)
        mean_vae = pack.get("mean_pred_vae", mean_tfdm)
        cov_gt = pack["cov_gt"]
        cov_tfdm = pack.get("cov_pred_tfdm", pack["cov_pred_ind"])
        cov_sran = pack.get("cov_pred_sran", cov_tfdm)
        cov_vae = pack.get("cov_pred_vae", cov_tfdm)
        m_gt = pack["moment3_gt"]
        m_tfdm = pack.get("moment3_pred_tfdm", pack["moment3_pred_ind"])
        m_sran = pack.get("moment3_pred_sran", m_tfdm)
        m_vae = pack.get("moment3_pred_vae", m_tfdm)

        for col in range(ncols):
            ax = axrow[col]
            if col == 0:
                mg = np.asarray(mean_gt, dtype=float)
                y_gt = np.sqrt(np.sum(mg * mg, axis=0))
                mt = np.asarray(mean_tfdm, dtype=float)
                y_tfdm = np.sqrt(np.sum(mt * mt, axis=0))
                ms = np.asarray(mean_sran, dtype=float)
                y_sran = np.sqrt(np.sum(ms * ms, axis=0))
                mv = np.asarray(mean_vae, dtype=float)
                y_vae = np.sqrt(np.sum(mv * mv, axis=0))
            elif col < 4:
                i = col - 1
                y_gt = cov_gt[i, i, :]
                y_tfdm = cov_tfdm[i, i, :]
                y_sran = cov_sran[i, i, :]
                y_vae = cov_vae[i, i, :]
            else:
                mi, mj, mk = moment_idx[col - 4]
                y_gt = m_gt[mi, mj, mk, :]
                y_tfdm = m_tfdm[mi, mj, mk, :]
                y_sran = m_sran[mi, mj, mk, :]
                y_vae = m_vae[mi, mj, mk, :]

            ax.plot(
                Time_ind,
                y_gt,
                "-",
                color=gt_color,
                linewidth=2.0,
                label="Ground Truth",
            )
            if 'TFDM' in available:
                ax.plot(
                    Time_ind,
                    y_tfdm,
                    "-",
                    color=tfdm_color,
                    linewidth=1.6,
                    label=labels['TFDM'],
                )
            if 'SRAN' in available:
                ax.plot(
                    Time_ind,
                    y_sran,
                    "-",
                    color=sran_color,
                    linewidth=1.6,
                    label=labels['SRAN'],
                )
            if 'VAE' in available:
                ax.plot(
                    Time_ind,
                    y_vae,
                    "-",
                    color=vae_color,
                    linewidth=1.6,
                    label=labels['VAE'],
                    zorder=2,
                )
            drawn_gauss = None
            for gauss_label, gauss_color, gauss_style, gauss_key in gauss_specs:
                gauss = pack.get(gauss_key)
                if gauss is None:
                    continue
                drawn_gauss = gauss
                gx = np.asarray(gauss['Time_ind'], dtype=float).ravel()
                if col == 0:
                    gm = np.asarray(gauss['mean'], dtype=float)
                    gy = np.sqrt(np.sum(gm * gm, axis=0))
                elif col < 4:
                    gy = np.asarray(gauss['cov'][col - 1, col - 1, :], dtype=float)
                else:
                    gi, gj, gk = moment_idx[col - 4]
                    gy = np.asarray(gauss['moment3'][gi, gj, gk, :], dtype=float)
                ax.plot(gx, gy, gauss_style, color=gauss_color, linewidth=1.6,
                        label=gauss_label, zorder=3)
            domain_end = float(np.asarray(drawn_gauss['Time_ind'])[-1]) if drawn_gauss is not None else 10.0
            _shade_training_domain(ax, domain_end)

            if row == 0:
                ax.set_title(col_labels[col], fontsize=title_fs)
            if col == 0:
                ax.set_ylabel(rlabel, fontsize=fs_row_label, labelpad=10)
            if row == last_row:
                ax.set_xlabel("Time", fontsize=fs)
            ax.tick_params(axis="both", labelsize=tick_fs)
            ax.grid(False)

    handles = [
        Line2D([0], [0], color=gt_color, lw=2.5, linestyle="-", label="Ground Truth"),
        Line2D([0], [0], color=tfdm_color, lw=2.5, linestyle="-", label=labels['TFDM']),
        Line2D([0], [0], color=sran_color, lw=2.5, linestyle="-", label=labels['SRAN']),
        Line2D([0], [0], color=vae_color, lw=2.5, linestyle="-", label=labels['VAE']),
    ]
    handles = [h for h in handles if h.get_label() == 'Ground Truth' or
               h.get_label() in {labels[m] for m in available}]
    for gauss_label, gauss_color, gauss_style, gauss_key in gauss_specs:
        if any(pack.get(gauss_key) is not None for pack in packs):
            handles.append(Line2D([0], [0], color=gauss_color, lw=2.5, linestyle=gauss_style, label=gauss_label))
    handles.append(_training_domain_handle())
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        fontsize=fs,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )
    # Extra left margin so regime names do not overlap the first column.
    plt.tight_layout(rect=[0.032, 0.02, 1, 0.92])
    save_path = os.path.abspath(save_path)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    try:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        root, ext = os.path.splitext(save_path)
        png_path = root + ".png"
        if ext.lower() != ".png":
            plt.savefig(png_path, dpi=300, bbox_inches="tight")
            print(f"[INFO] Saved {log_label} PNG to: {png_path}")
    except Exception as e:
        print(f"[ERROR] Failed to save {log_label} to: {save_path}")
        print(f"[ERROR] savefig exception: {e}")
        raise
    plt.close(fig)
    print(f"[INFO] Saved {log_label} to: {save_path}")


def plot_discussion_choice4_triad_grid(
    packs,
    save_path,
    row_labels=("Equipartition", "Forward Cascade", "Dual cascade"),
    fs=28,
):
    """
    3×8 panel figure: rows = regimes; columns = ‖⟨u⟩‖₂, cov(u_i,u_i) for i=1,2,3 and
    ⟨M123⟩, ⟨M122⟩, ⟨M133⟩, ⟨M223⟩. Each panel: ground truth (black), FEX-TFDM
    (orange), FEX-SRAN (pink), FEX-VAE (green), all over t∈[0,20].

    `packs` is a length-3 list of dicts from ``discussion_choice5_rollout(..., plot_composite=False)``:
    Time_ind, mean_gt, mean_pred_tfdm, mean_pred_sran, mean_pred_vae,
    cov_gt, moment3_gt, cov_pred_tfdm, moment3_pred_tfdm,
    cov_pred_sran, moment3_pred_sran, cov_pred_vae, moment3_pred_vae.
    Falls back to ``cov_pred_ind`` / ``moment3_pred_ind`` if *_tfdm keys are absent.
    """
    assert len(packs) == len(row_labels) == 3
    plot_discussion_cov_moments_grid(
        packs,
        save_path,
        row_labels,
        fs=fs,
        log_label="discussion choice 4 grid",
    )


def run_discussion_choice4_triad_grid(
    args,
    base_path: str,
    dir_example: str,
    model_name: str,
    rollout_worker,
    regimes=("equipart", "cascade", "dual_cascade"),
    fs=26,
):
    """
    Run `rollout_worker(plot_composite=False)` per regime (mutates and restores
    ``args.params_name`` and ``args.LOG_SAVE_PATH``), then call
    :func:`plot_discussion_choice4_triad_grid`.

    ``rollout_worker`` must return the pack dict expected by
    :func:`plot_discussion_choice4_triad_grid` (e.g. ``discussion_choice5_rollout``).
    """
    _saved_pn = args.params_name
    _saved_log = args.LOG_SAVE_PATH
    packs = []
    try:
        for regime in regimes:
            args.params_name = regime
            args.LOG_SAVE_PATH = f"{base_path}/{regime}"
            packs.append(rollout_worker(plot_composite=False))
    finally:
        args.params_name = _saved_pn
        args.LOG_SAVE_PATH = _saved_log
    out_dir = os.path.join(dir_example, model_name, "Results")
    os.makedirs(out_dir, exist_ok=True)
    save_pdf = os.path.abspath(
        os.path.join(out_dir, "discussion_choice4_cov_moments_grid.pdf")
    )
    print(f"[INFO] Discussion choice 4 output path: {save_pdf}")
    plot_discussion_choice4_triad_grid(packs, save_path=save_pdf, fs=fs)


def plot_one_row_feed_step_comparison(pack, gaussian, methods, mode, save_path, case_label='Equipartition', stage='feedback'):
    """One row of original Stage II (FEX-*) or feedback Stage II (Feedback-FEX-*)."""
    from pathlib import Path
    from matplotlib.lines import Line2D
    p = pack
    feedback = stage == 'feedback'
    indices = [(0, 1, 2), (0, 1, 1), (0, 2, 2), (1, 1, 2)]

    def traces(mean, cov, moment):
        return np.stack([np.linalg.norm(mean.astype(float), axis=0),
                         *[cov[i, i] for i in range(3)],
                         *[moment[i] for i in indices]])

    time = p['Time_ind']
    gt = traces(p['mean_gt'], p['cov_gt'], p['moment3_gt'])
    series = [('Ground truth', time, gt, 'black', '-')]
    colors = {'TFDM': '#ff7f0e', 'SRAN': '#e377c2', 'VAE': '#2ca02c'}
    prefix = 'Feedback-FEX-' if feedback else 'FEX-'
    for method in methods:
        key = method.lower()
        series.append((f'{prefix}{method}', time,
                       traces(p[f'mean_pred_{key}'], p[f'cov_pred_{key}'], p[f'moment3_pred_{key}']),
                       colors[method], '-'))
    if feedback:
        gauss = gaussian['feedback_'+mode]
        gauss_label, gauss_color, gauss_style = 'OLS + Gaussian + feedback', '#882255', ':'
    else:
        gauss = gaussian['ols_'+mode]
        gauss_label, gauss_color, gauss_style = 'OLS + Gaussian', '#0072B2', '--'
    series.append((gauss_label, gauss['Time_ind'],
                   traces(gauss['mean'], gauss['cov'], gauss['moment3']), gauss_color, gauss_style))
    assert series[-1][1][-1] <= time[-1]
    for _, x, y, _, _ in series:
        assert y.shape == (8, len(x)) and np.isfinite(y).all()
    titles = [r'$\|\langle u\rangle\|_2$', r'$\mathrm{cov}(u_1,u_1)$', r'$\mathrm{cov}(u_2,u_2)$',
              r'$\mathrm{cov}(u_3,u_3)$', r'$\langle M_{123}\rangle$', r'$\langle M_{122}\rangle$',
              r'$\langle M_{133}\rangle$', r'$\langle M_{223}\rangle$']
    fig, axes = plt.subplots(1, 8, figsize=(36, 6.3), sharex=True)
    for j, ax in enumerate(axes):
        for label, x, y, c, ls in series:
            ax.plot(x, y[j], color=c, ls=ls, lw=2 if label == 'Ground truth' else 1.7, zorder=2)
        _shade_training_domain(ax, float(series[-1][1][-1]))
        ax.set_title(titles[j], fontsize=26, pad=12)
        ax.set_xlabel('Time', fontsize=26)
        ax.set_xlim(0, time[-1])
        ax.set_xticks([0, time[-1]/2, time[-1]])
        ax.tick_params(labelsize=20)
        ax.grid(True, alpha=.2)
    fig.legend(handles=[Line2D([], [], color=c, ls=ls, lw=2.5, label=l) for l, _, _, c, ls in series]
               + [_training_domain_handle()],
               loc='upper center', ncol=6, fontsize=22, frameon=False,
               title=case_label, title_fontsize=24)
    fig.tight_layout(rect=[0, 0, 1, .78], w_pad=1.8)
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches='tight', dpi=220)
    fig.savefig(path.with_suffix('.png'), bbox_inches='tight', dpi=220)
    plt.close(fig)
    print(f'[One-row {stage} comparison] Saved: {path}', flush=True)


def plot_equipart_feedback_only(pack, gaussian, methods, mode, save_path):
    """Feedback neural models and empirical Gaussian with ground-truth reference."""
    from pathlib import Path
    from matplotlib.lines import Line2D
    p = pack
    g = {group+'__'+key:value for group,fields in gaussian.items() for key,value in fields.items()}
    indices=[(0,1,2),(0,1,1),(0,2,2),(1,1,2)]
    def traces(mean,cov,moment):return np.stack([np.linalg.norm(mean.astype(float),axis=0),*[cov[i,i] for i in range(3)],*[moment[i] for i in indices]])
    time=p['Time_ind'];gt=traces(p['mean_gt'],p['cov_gt'],p['moment3_gt'])
    series=[('Ground truth',time,gt,'black','-')]
    for m,c,ls in [('tfdm','#e69f00','-'),('sran','#cc79a7','--'),('vae','#009e73','-.')]:
     if m.upper() not in methods:continue
     series.append(('Feedback-FEX-'+m.upper(),time,traces(p['mean_pred_'+m],p['cov_pred_'+m],p['moment3_pred_'+m]),c,ls))
    gt_gauss=traces(g['gt__mean'],g['gt__cov'],g['gt__moment3'])
    np.testing.assert_array_equal(gt[:,:len(g['gt__Time_ind'])],gt_gauss)
    series.append(('Feedback-Gaussian',g['feedback_'+mode+'__Time_ind'],traces(g['feedback_'+mode+'__mean'],g['feedback_'+mode+'__cov'],g['feedback_'+mode+'__moment3']),'#0072b2',':'))
    assert series[-1][1][-1] <= time[-1]
    for _,x,y,_,_ in series:assert y.shape==(8,len(x)) and np.isfinite(y).all()
    titles=[r'$\|\langle u\rangle\|_2$',r'$\mathrm{cov}(u_1,u_1)$',r'$\mathrm{cov}(u_2,u_2)$',r'$\mathrm{cov}(u_3,u_3)$',r'$\langle M_{123}\rangle$',r'$\langle M_{122}\rangle$',r'$\langle M_{133}\rangle$',r'$\langle M_{223}\rangle$']
    fig,axes=plt.subplots(1,8,figsize=(36,6.3),sharex=True)
    for j,ax in enumerate(axes):
     for label,x,y,c,ls in series:ax.plot(x,y[j],color=c,ls=ls,lw=2 if label=='Ground truth' else 1.7,label=label)
     ax.axvline(series[-1][1][-1],color='0.55',ls=':',lw=1)
     ax.set_title(titles[j],fontsize=26,pad=12);ax.set_xlabel('Time',fontsize=26)
     ax.set_xlim(0,time[-1]);ax.set_xticks([0,time[-1]/2,time[-1]]);ax.tick_params(labelsize=20);ax.grid(True,alpha=.2)
    fig.legend(handles=[Line2D([],[],color=c,ls=ls,lw=2.5,label=l) for l,_,_,c,ls in series],loc='upper center',ncol=5,fontsize=23,frameon=False,
     title='Equipartition', title_fontsize=25)
    fig.tight_layout(rect=[0,0,1,.72],w_pad=1.8)
    path=Path(save_path)
    fig.savefig(path,bbox_inches='tight',dpi=220);fig.savefig(path.with_suffix('.png'),bbox_inches='tight',dpi=220)
    # Verify actual plotted lines, including their labels and endpoints.
    for j,ax in enumerate(axes):
     for line,(label,x,y,c,ls) in zip(ax.lines,series):
      assert line.get_label()==label
      np.testing.assert_array_equal(line.get_xdata(),x);np.testing.assert_array_equal(line.get_ydata(),y[j])
    plt.close(fig)
    errors = {}
    common = len(gaussian['gt']['Time_ind'])
    for label,x,y,c,ls in series[1:]:
     delta = y-gt[:,:len(x)]
     def metrics(d):
      return dict(mean_norm_RMSE=float(np.sqrt(np.mean(d[0]**2))), covariance_diagonals_RMSE=float(np.sqrt(np.mean(d[1:4]**2))), third_moments_RMSE=float(np.sqrt(np.mean(d[4:]**2))))
     errors[label] = dict(shared_interval=[0,float(series[-1][1][-1])],shared_interval_errors=metrics(delta[:,:common]))
     if len(x)>common:errors[label]['later_interval_errors']=metrics(delta[:,common:])
    print(f'[Feedback-only figure] Saved: {path}',flush=True)
    return errors


def plot_equipart_reviewer_comparison(packs, gaussian, methods, mode, save_path, case_label='Equipartition'):
    """Eight statistics per neural method, including the two Gaussian controls."""
    from matplotlib.lines import Line2D
    selected = ((0,1,2), (0,1,1), (0,2,2), (1,1,2))

    def traces(mean, cov, moment):
        return np.stack([np.linalg.norm(mean, axis=0), *[cov[i,i] for i in range(3)],
                         *[moment[index] for index in selected]]).astype(float)

    gt = packs['original']
    truth = traces(gt['mean_gt'], gt['cov_gt'], gt['moment3_gt'])
    gaussian_time = gaussian['gt']['Time_ind']
    gaussian_end = float(gaussian_time[-1])
    overlap = len(gaussian_time)
    full_time = gt['Time_ind']
    end_time = float(full_time[-1])
    gauss = {label: traces(gaussian[key]['mean'], gaussian[key]['cov'], gaussian[key]['moment3'])
             for label, key in (('OLS + Gaussian', 'ols_'+mode),
                                ('OLS + Gaussian + feedback', 'feedback_'+mode))}
    curves = dict(gauss)
    for method in methods:
        for role in ('original', 'feedback'):
            p, key = packs[role], method.lower()
            curves[f'{method} {role}'] = traces(p[f'mean_pred_{key}'], p[f'cov_pred_{key}'], p[f'moment3_pred_{key}'])
    errors = {}

    def metrics(delta):
        return dict(mean_norm_RMSE=float(np.sqrt(np.mean(delta[0]**2))),
                    covariance_diagonals_RMSE=float(np.sqrt(np.mean(delta[1:4]**2))),
                    third_moments_RMSE=float(np.sqrt(np.mean(delta[4:]**2))),
                    per_panel_RMSE=np.sqrt(np.mean(delta**2, axis=1)).tolist())

    for label, values in curves.items():
        delta = values-truth[:, :values.shape[1]]
        errors[label] = dict(shared_interval=[0, gaussian_end], shared_interval_errors=metrics(delta[:, :overlap]),
                             prediction_end=float(full_time[values.shape[1]-1]))
        if values.shape[1] > overlap:
            errors[label]['later_interval'] = [gaussian_end, end_time]
            errors[label]['later_interval_errors'] = metrics(delta[:, overlap:])
    titles = [r'$\|\langle u\rangle\|_2$', r'$\mathrm{cov}(u_1,u_1)$',
              r'$\mathrm{cov}(u_2,u_2)$', r'$\mathrm{cov}(u_3,u_3)$',
              r'$\langle M_{123}\rangle$', r'$\langle M_{122}\rangle$',
              r'$\langle M_{133}\rangle$', r'$\langle M_{223}\rangle$']
    styles = [('Ground truth', 'black', '-'), ('FEX', '#0072B2', '--'),
              ('Feedback-FEX', '#D55E00', '-'), ('OLS + Gaussian', '#009E73', '--'),
              ('OLS + Gaussian + feedback', '#CC79A7', ':')]
    fig, axes = plt.subplots(len(methods), 8, figsize=(32, 4.6*len(methods)), sharex=True, squeeze=False)
    for row, method in enumerate(methods):
        series = [truth, curves[f'{method} original'], curves[f'{method} feedback'],
                  gauss['OLS + Gaussian'], gauss['OLS + Gaussian + feedback']]
        for col, ax in enumerate(axes[row]):
            for values, (label, color, linestyle) in zip(series, styles):
                time = gaussian_time if label.startswith('OLS') else full_time
                ax.plot(time, values[col], color=color, ls=linestyle, lw=1.35)
            if gaussian_end < end_time:
                _shade_training_domain(ax, gaussian_end)
            if row == 0:
                ax.set_title(titles[col], fontsize=21)
            if col == 0:
                ax.set_ylabel(method, fontsize=23)
            if row == len(methods)-1:
                ax.set_xlabel('Time', fontsize=19)
            ax.set_xlim(0, end_time)
            ax.set_xticks([0, end_time/2, end_time])
            ax.tick_params(labelsize=15)
            ax.grid(alpha=.15)
    fig.legend(handles=[Line2D([], [], color=c, ls=s, label=label, lw=2) for label, c, s in styles]
               + [_training_domain_handle()],
               loc='upper center', ncol=5, fontsize=20, frameon=False,
               title=case_label,
               title_fontsize=22)
    fig.tight_layout(rect=[0, 0, 1, .87])
    save_path = os.fspath(save_path)
    fig.savefig(save_path, bbox_inches='tight', dpi=220)
    fig.savefig(os.path.splitext(save_path)[0]+'.png', bbox_inches='tight', dpi=220)
    plt.close(fig)
    print(f'[Reviewer comparison] Figure saved: {save_path}', flush=True)
    return errors


def run_discussion_cov_moments_grid(
    args,
    base_path: str,
    dir_example: str,
    model_name: str,
    rollout_worker,
    regimes,
    row_labels,
    save_filename: str,
    fs: int = 28,
    log_label=None,
    save_dir=None,
):
    """
    Run ``rollout_worker`` per regime, then :func:`plot_discussion_cov_moments_grid`.

    ``save_filename`` is written under ``dir_example / model_name / Results``.
    """
    _saved_pn = args.params_name
    _saved_log = args.LOG_SAVE_PATH
    feedback = bool(getattr(args, 'DISCUSSION_FEEDBACK', None))
    if feedback:
        import config
        import hashlib
        from pathlib import Path
        import torch
        out_dir = Path(save_dir) if save_dir is not None else Path(base_path)
        out_dir.mkdir(parents=True, exist_ok=True)
    packs = []
    try:
        for regime in regimes:
            args.params_name = regime
            args.LOG_SAVE_PATH = f"{base_path}/{regime}"
            if feedback:
                args.LOG_SAVE_PATH = f"{base_path}/{regime}"
                case_root = (Path(args.DISCUSSION_FEEDBACK_ROOT)/regime
                             if getattr(args, 'DISCUSSION_FEEDBACK_ROOT', None)
                             else Path(base_path)/regime/f'noise_{args.NOISE_LEVEL}'/'feedback')
                files = sorted(case_root.glob('*/stage2_complete.pt'))
                files += [Path(__file__), Path(__file__).with_name('helper.py'),
                          Path(__file__).parents[1]/'Example/MC_triad/MC_triad.py']
                signature = dict(seed=args.SEED, trajectories=args.DISCUSSION_TRAJECTORIES,
                                 methods=list(getattr(args, 'DISCUSSION_FEEDBACK_METHODS', ('TFDM', 'SRAN', 'VAE'))),
                                 noise_level=args.NOISE_LEVEL, time_end=getattr(args, 'DISCUSSION_END_TIME', 20.0), dt=0.01,
                                 noise_matching=getattr(args, 'DISCUSSION_NOISE_MODE', 'calibrated'),
                                 inputs={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
                cache_tag = (f'{regime}_{args.DISCUSSION_TRAJECTORIES}_t{signature["time_end"]:g}_'
                             f'{signature["noise_matching"]}_' + '_'.join(signature['methods']))
                cache_dir = case_root/'figure_cache'
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache = cache_dir/f'{cache_tag}_moments.npz'
                record_path = cache_dir/f'{cache_tag}_rollout.pt'
                saved = config.load_record_checkpoint(record_path)
                if cache.is_file() and saved is not None and saved.get('signature') == signature and saved.get('sha256') == hashlib.sha256(cache.read_bytes()).hexdigest():
                    with np.load(cache, allow_pickle=False) as data:
                        pack = {key: data[key] for key in data.files}
                    print(f'[INFO] Reusing completed feedback rollout: {cache}')
                else:
                    case_rollout = cache_dir / (
                        f"feedback_{args.DISCUSSION_TRAJECTORIES}_t{signature['time_end']:g}_"
                        f"{signature['noise_matching']}_seed{args.SEED}.npz")
                    if case_rollout.is_file():
                        with np.load(case_rollout, allow_pickle=False) as data:
                            pack = {key: data[key] for key in data.files}
                        pack['feedback'] = True
                        pack['feedback_methods'] = np.asarray(signature['methods'])
                        print(f'[INFO] Reusing case feedback rollout: {case_rollout}')
                    else:
                        np.random.seed(args.SEED)
                        torch.manual_seed(args.SEED)
                        pack = rollout_worker(plot_composite=False)
                        arrays = {key: value for key, value in pack.items() if isinstance(value, np.ndarray)}
                        if not all(np.isfinite(value).all() for value in arrays.values()):
                            raise ValueError(f'{regime}: nonfinite rollout moments; no figure saved')
                        np.savez_compressed(cache, **arrays, feedback=True,
                                            feedback_methods=np.asarray(signature['methods']))
                        config.save_record_checkpoint(record_path, dict(signature=signature,
                                                      sha256=hashlib.sha256(cache.read_bytes()).hexdigest()))
                        config.write_record(cache_dir/f'{cache_tag}_rollout.txt', signature)
                packs.append(pack)
                from .helper import gaussian_baseline_for_case
                ols_gauss, feedback_gauss = gaussian_baseline_for_case(args, f'{base_path}/{regime}')
                pack['gaussian_feedback'] = feedback_gauss
                del ols_gauss
            else:
                packs.append(rollout_worker(plot_composite=False))
    finally:
        args.params_name = _saved_pn
        args.LOG_SAVE_PATH = _saved_log
    if save_dir is not None:
        out_dir = save_dir
    elif not feedback:
        out_dir = os.path.join(dir_example, model_name, "Results")
    os.makedirs(out_dir, exist_ok=True)
    save_pdf = os.path.abspath(os.path.join(out_dir, save_filename))
    tag = log_label if log_label is not None else save_filename
    print(f"[INFO] Discussion cov/moments grid output path: {save_pdf}")
    plot_discussion_cov_moments_grid(
        packs,
        save_path=save_pdf,
        row_labels=row_labels,
        fs=fs,
        log_label=tag,
    )


def _moment_label_u123(order: int, tup: tuple) -> str:
    """Component indices 1,2,3 ≡ :math:`u_1,u_2,u_3` (internal 0,1,2)."""
    sub = "".join(str(i + 1) for i in tup)
    return rf"$\langle M^{{({order})}}\rangle_{{{sub}}}$"


def plot_discussion_choice5_high_order_moments_grid(
    packs,
    save_path,
    row_labels,
    order_specs,
    fs=28,
    fs_xaxis=28,
    fs_yaxis=28,
    log_label="discussion choice 5 high-order moments grid",
):
    """
    N×8 panels: rows = regimes; eight columns from two consecutive orders (four moments each).
    Curves: ground truth (black), FEX-TFDM (orange), FEX-SRAN (pink), FEX-VAE (green).
    No figure suptitle; compact legend above the first row of panels.
    Subplots are **not** forced square: cell width and height (inches) differ slightly so panels
    read as landscape. **Grid** is on inside each subplot (light alpha).

    ``fs`` sizes **column titles** (⟨M⟩ notation) and the **figure legend** (typically 38).
    ``fs_xaxis`` / ``fs_yaxis`` size ``Time``, tick numbers, and left **regime** labels
    (Equipartition, Forward cascade, …) at 28.

    Column titles use :math:`\\langle M^{(n)}\\rangle` with subscripts ``1,2,3`` for :math:`u_1,u_2,u_3`.

    ``packs`` are dicts from ``discussion_choice5_rollout(..., plot_composite=False)`` and must
    include ``Time_ind``, plus either:

    - full trajectories ``u_all_gt``, ``u_pred_sran``, ``u_pred_tfdm``, ``u_pred_vae``, or
    - ``high_order_moment_series`` (precomputed 4th–7th central moments per timestep), when
      rollouts omit trajectory storage for memory reasons.
    """
    from matplotlib.lines import Line2D

    from .helper import compute_nth_order_moment_time_series

    nrows = len(packs)
    assert nrows == len(row_labels)
    ncols = sum(len(t[1]) for t in order_specs)
    if ncols != 8:
        raise ValueError(f"expected 8 columns (two orders × four traces), got {ncols}")

    col_labels = []
    for order, indices in order_specs:
        for tup in indices:
            col_labels.append(_moment_label_u123(order, tup))

    # Wider than tall cells (not square): readable time-series panels.
    cell_w_inches = 5.5
    cell_h_inches = 4.25
    fig_w = float(cell_w_inches) * float(ncols)
    fig_h = float(cell_h_inches) * float(nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), sharex=True)
    if nrows == 1:
        axes = np.asarray([axes])

    title_fs = int(fs)
    legend_fs = int(fs)

    gt_color = "black"
    tfdm_color = "#ff7f0e"
    sran_color = "#e377c2"
    vae_color = "#2ca02c"
    feedback_prefix = "Feedback-" if packs and packs[0].get("feedback") else ""
    label_tfdm = f"{feedback_prefix}FEX-TFDM"
    label_sran = f"{feedback_prefix}FEX-SRAN"
    label_vae = f"{feedback_prefix}FEX-VAE"

    last_row = nrows - 1
    for row, (axrow, pack, rlabel) in enumerate(zip(axes, packs, row_labels)):
        Time_ind = np.asarray(pack["Time_ind"], dtype=float).ravel()
        ho = pack.get("high_order_moment_series")
        if ho is None:
            u_gt = pack["u_all_gt"]
            u_sran = pack["u_pred_sran"]
            u_tfdm = pack["u_pred_tfdm"]
            u_vae = pack["u_pred_vae"]
        else:
            u_gt = u_sran = u_tfdm = u_vae = None

        col = 0
        for order, indices in order_specs:
            if ho is None:
                m_gt = compute_nth_order_moment_time_series(u_gt, indices)
                m_sran = compute_nth_order_moment_time_series(u_sran, indices)
                m_tfdm = compute_nth_order_moment_time_series(u_tfdm, indices)
                m_vae = compute_nth_order_moment_time_series(u_vae, indices)
            else:
                m_gt = ho["gt"][order]
                m_sran = ho["sran"][order]
                m_tfdm = ho["tfdm"][order]
                m_vae = ho["vae"][order]
            for k in range(len(indices)):
                ax = axrow[col]
                y_gt = m_gt[k, :]
                y_sran = m_sran[k, :]
                y_tfdm = m_tfdm[k, :]
                y_vae = m_vae[k, :]
                ax.plot(
                    Time_ind,
                    y_gt,
                    "-",
                    color=gt_color,
                    linewidth=2.0,
                    label="Ground Truth",
                )
                ax.plot(
                    Time_ind,
                    y_tfdm,
                    "-",
                    color=tfdm_color,
                    linewidth=1.6,
                    label=label_tfdm,
                )
                ax.plot(
                    Time_ind,
                    y_sran,
                    "-",
                    color=sran_color,
                    linewidth=1.6,
                    label=label_sran,
                )
                ax.plot(
                    Time_ind,
                    y_vae,
                    "-",
                    color=vae_color,
                    linewidth=1.6,
                    label=label_vae,
                    zorder=2,
                )
                for gauss_label, gauss_color, gauss_style, gauss_key in (
                        (('OLS + Gaussian + feedback', '#882255', ':', 'gaussian_feedback'),)
                        if pack.get('feedback') else
                        (('OLS + Gaussian', '#0072B2', '--', 'gaussian_ols'),)):
                    gauss = pack.get(gauss_key)
                    if gauss is None or f'high{order}' not in gauss:
                        continue
                    ax.plot(np.asarray(gauss['Time_ind'], dtype=float).ravel(),
                            np.asarray(gauss[f'high{order}'][k], dtype=float),
                            gauss_style, color=gauss_color, linewidth=1.6,
                            label=gauss_label, zorder=3)
                domain = pack.get('gaussian_feedback' if pack.get('feedback') else 'gaussian_ols')
                _shade_training_domain(ax, float(np.asarray(domain['Time_ind'])[-1]) if domain is not None else 10.0)
                if row == 0:
                    ax.set_title(col_labels[col], fontsize=title_fs)
                if col == 0:
                    ax.set_ylabel(
                        rlabel,
                        fontsize=fs_yaxis,
                        labelpad=14,
                    )
                if row == last_row:
                    ax.set_xlabel("Time", fontsize=fs_xaxis)
                ax.tick_params(axis="y", labelsize=fs_yaxis)
                ax.tick_params(axis="x", labelsize=fs_xaxis)
                ax.grid(True, alpha=0.25, linestyle="-", linewidth=0.6)
                col += 1

    def _apply_xaxis_fontsize(ax_bottom_row):
        """Re-apply after tight_layout, which can reset shared x tick label sizes."""
        ax_bottom_row.set_xlabel("Time", fontsize=fs_xaxis)
        ax_bottom_row.tick_params(axis="x", which="both", labelsize=fs_xaxis)
        for t in ax_bottom_row.get_xticklabels():
            t.set_fontsize(fs_xaxis)
        ax_bottom_row.xaxis.label.set_fontsize(fs_xaxis)

    def _apply_yaxis_fontsize(ax, has_ylabel: bool):
        """Re-apply after tight_layout (y ticks / regime name on column 0)."""
        ax.tick_params(axis="y", which="both", labelsize=fs_yaxis)
        for t in ax.get_yticklabels():
            t.set_fontsize(fs_yaxis)
        if has_ylabel:
            ax.yaxis.label.set_fontsize(fs_yaxis)

    handles = [
        Line2D([0], [0], color=gt_color, lw=2.5, linestyle="-", label="Ground Truth"),
        Line2D([0], [0], color=tfdm_color, lw=2.5, linestyle="-", label=label_tfdm),
        Line2D([0], [0], color=sran_color, lw=2.5, linestyle="-", label=label_sran),
        Line2D([0], [0], color=vae_color, lw=2.5, linestyle="-", label=label_vae),
        Line2D([0], [0], color='#882255' if feedback_prefix else '#0072B2', lw=2.5,
               linestyle=':' if feedback_prefix else '--',
               label='OLS + Gaussian + feedback' if feedback_prefix else 'OLS + Gaussian'),
        _training_domain_handle(),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=4,
        fontsize=legend_fs,
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
        borderaxespad=0.0,
    )
    # Extra left room for regime names (Equipartition, Forward cascade, …) at fs_yaxis.
    plt.tight_layout(rect=[0.07, 0.02, 1, 0.88])
    for col in range(ncols):
        _apply_xaxis_fontsize(axes[last_row, col])
    for row in range(nrows):
        for col in range(ncols):
            _apply_yaxis_fontsize(axes[row, col], col == 0)
    for col in range(ncols):
        axes[0, col].set_title(col_labels[col], fontsize=title_fs)
    save_path = os.path.abspath(save_path)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    try:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        root, ext = os.path.splitext(save_path)
        png_path = root + ".png"
        if ext.lower() != ".png":
            plt.savefig(png_path, dpi=300, bbox_inches="tight")
            print(f"[INFO] Saved {log_label} PNG to: {png_path}")
    except Exception as e:
        print(f"[ERROR] Failed to save {log_label} to: {save_path}")
        print(f"[ERROR] savefig exception: {e}")
        raise
    plt.close(fig)
    print(f"[INFO] Saved {log_label} to: {save_path}")


def run_discussion_choice5_high_order_moments_grid(
    args,
    base_path: str,
    dir_example: str,
    model_name: str,
    rollout_worker,
    regimes,
    row_labels,
    fs: int = 28,
    fs_xaxis: int = 28,
    fs_yaxis: int = 28,
):
    """
    Run ``rollout_worker`` per regime, then two 5×8 figures: orders 4–5 and 6–7.

    Writes ``discussion_choice5_high_order_moments_order45_5x8_grid.pdf`` and
    ``discussion_choice5_high_order_moments_order67_5x8_grid.pdf`` under
    ``dir_example / model_name / Results``.

    Pass ``fs_xaxis`` / ``fs_yaxis`` smaller than ``fs`` if time / y tick labels should stay
    more compact (e.g. 28 vs 38 for titles and legend).
    """
    from .helper import (
        MOMENT_4_INDICES,
        MOMENT_5_INDICES,
        MOMENT_6_INDICES,
        MOMENT_7_INDICES,
    )

    _saved_pn = args.params_name
    _saved_log = args.LOG_SAVE_PATH
    packs = []
    try:
        for regime in regimes:
            args.params_name = regime
            args.LOG_SAVE_PATH = f"{base_path}/{regime}"
            pack = rollout_worker(plot_composite=False)
            from .helper import gaussian_baseline_for_case
            ols_gauss, feedback_gauss = gaussian_baseline_for_case(args, f"{base_path}/{regime}")
            if pack.get("feedback"):
                pack["gaussian_feedback"] = feedback_gauss
            else:
                pack["gaussian_ols"] = ols_gauss
            packs.append(pack)
    finally:
        args.params_name = _saved_pn
        args.LOG_SAVE_PATH = _saved_log
    out_dir = os.path.join(dir_example, model_name, "Results")
    os.makedirs(out_dir, exist_ok=True)

    origin_stage = not (packs and packs[0].get("feedback"))
    name_tag = "_origin_stage2" if origin_stage else ""
    halves = (
        (
            ((4, MOMENT_4_INDICES), (5, MOMENT_5_INDICES)),
            f"discussion_choice5_high_order_moments_order45{name_tag}_5x8_grid.pdf",
            "discussion choice 5 high-order moments 5×8 orders 4–5",
        ),
        (
            ((6, MOMENT_6_INDICES), (7, MOMENT_7_INDICES)),
            f"discussion_choice5_high_order_moments_order67{name_tag}_5x8_grid.pdf",
            "discussion choice 5 high-order moments 5×8 orders 6–7",
        ),
    )

    saved_paths = []
    for order_specs, fname, log_label in halves:
        save_pdf = os.path.abspath(os.path.join(out_dir, fname))
        print(f"[INFO] Writing PDF: {save_pdf}")
        plot_discussion_choice5_high_order_moments_grid(
            packs,
            save_path=save_pdf,
            row_labels=row_labels,
            order_specs=order_specs,
            fs=fs,
            fs_xaxis=fs_xaxis,
            fs_yaxis=fs_yaxis,
            log_label=log_label,
        )
        saved_paths.append(save_pdf)

    print("[INFO] Finished: saved 2 PDFs (discussion choice 5, high-order moments):")
    for p in saved_paths:
        print(f"       {p}")


def plot_discussion5_fifth_moment_recovery(
    rows,
    save_path,
    fs=30,
    fs_xaxis=26,
    fs_yaxis=28,
    log_label="discussion 5 fourth- and fifth-moment recovery",
):
    """Rows are regimes. Four Stage II columns, then four feedback columns, for two 4th and two 5th moments."""
    from matplotlib.lines import Line2D

    from .helper import MOMENT_4_INDICES, MOMENT_5_INDICES

    moment_specs = (
        [(4, tup) for tup in MOMENT_4_INDICES[:2]]
        + [(5, tup) for tup in MOMENT_5_INDICES[:2]]
    )
    col_labels = [
        stage + "\n" + _moment_label_u123(order, tup)
        for stage in ("Stage II", "Feedback")
        for order, tup in moment_specs
    ]
    # Legend order: Ground Truth, FEX-TFDM, FEX-SRAN, FEX-VAE.
    # Overlap (top → bottom): orange TFDM, pink SRAN, green VAE, then GT.
    series_keys = (
        ("gt", "Ground Truth", "black", "-", 2.0, 2),
        ("tfdm", "FEX-TFDM", "#ff7f0e", "-", 1.6, 5),
        ("sran", "FEX-SRAN", "#e377c2", "-", 1.6, 4),
        ("vae", "FEX-VAE", "#2ca02c", "-", 1.6, 3),
    )
    nrows, ncols = len(rows), 8
    # Match other discussion grids: wider panels so 26–30 pt labels stay readable.
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.2 * ncols, 3.9 * nrows), sharex=True, squeeze=False,
    )
    for r, row in enumerate(rows):
        for c in range(ncols):
            ax = axes[r, c]
            stage = "origin" if c < 4 else "feedback"
            moment = c % 4
            time = np.asarray(row["time"], dtype=float)
            # Draw lower layers first so orange ends up on top of pink/green.
            for key, _label, color, style, width, z in sorted(
                series_keys, key=lambda item: item[5]
            ):
                values = row[stage].get(key)
                if values is None:
                    continue
                ax.plot(time, np.asarray(values[moment], dtype=float), style,
                        color=color, linewidth=width, zorder=z)
            if stage == "origin":
                ols = row[stage].get("ols")
                if ols is not None:
                    ols_time = np.asarray(row[stage]["ols_time"], dtype=float)
                    ax.plot(ols_time, np.asarray(ols[moment], dtype=float), "--",
                            color="#0072B2", linewidth=1.6, zorder=2.5)
            _shade_training_domain(ax, 10.0)
            if r == 0:
                ax.set_title(col_labels[c], fontsize=fs, pad=10)
            if c == 0:
                # Horizontal regime names as a clean left column.
                ax.set_ylabel(
                    row["label"],
                    fontsize=fs_yaxis,
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=28,
                )
            if r == nrows - 1:
                ax.set_xlabel("Time", fontsize=fs_xaxis)
            ax.tick_params(axis="both", labelsize=fs_xaxis, pad=4)
            ax.grid(True, alpha=0.25, linestyle="-", linewidth=0.6)
            ax.yaxis.get_offset_text().set_fontsize(max(14, fs_xaxis - 4))
    handles = [
        Line2D([0], [0], color=color, lw=3.0, linestyle=style, label=label)
        for _key, label, color, style, _width, _z in series_keys
    ]
    handles += [
        Line2D([0], [0], color="#0072B2", lw=3.0, linestyle="--", label="OLS + Gaussian"),
        _training_domain_handle(),
    ]
    # Extra left margin for horizontal regime names; reserve a thin strip for the legend.
    plt.tight_layout(rect=[0.11, 0.02, 1.0, 0.97])
    # Anchor legend bottom just above the panel titles (avoids a floating gap).
    fig.legend(
        handles=handles, loc="lower center", ncol=6, fontsize=fs, frameon=False,
        bbox_to_anchor=(0.55, 0.972), borderaxespad=0.0,
        columnspacing=1.6, handlelength=2.6, handletextpad=0.7,
    )
    save_path = os.path.abspath(save_path)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    root, ext = os.path.splitext(save_path)
    if ext.lower() != ".png":
        png_path = root + ".png"
        plt.savefig(png_path, dpi=300, bbox_inches="tight")
        print(f"[INFO] Saved {log_label} PNG to: {png_path}")
    plt.close(fig)
    print(f"[INFO] Saved {log_label} to: {save_path}")


def _ols_fifth_moments_subprocess(args, regime, case):
    """Calibrated OLS fifth moments in a process that has not loaded PyTorch."""
    import subprocess
    import sys
    import tempfile

    script = os.path.join(os.path.dirname(__file__), "ols_fifth_moments.py")
    fit = os.path.join(case, f"noise_{args.NOISE_LEVEL}", "feedback", "OLS", "regression_gaussians.npz")
    fd, out = tempfile.mkstemp(suffix=".npz")
    os.close(fd)
    cmd = [
        sys.executable, script,
        "--fit", fit,
        "--out", out,
        "--regime", regime,
        "--trajectories", str(int(args.DISCUSSION_TRAJECTORIES)),
        "--end-time", str(float(args.DISCUSSION_END_TIME)),
        "--seed", str(int(args.SEED)),
        "--noise-level", str(float(args.NOISE_LEVEL)),
    ]
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    print(f"[INFO] OLS fifth moments for {regime} in a separate process", flush=True)
    try:
        subprocess.check_call(cmd, env=env)
        with np.load(out, allow_pickle=False) as bundle:
            origin = np.asarray(bundle["origin"], dtype=np.float32)
            time = np.asarray(bundle["time"], dtype=np.float64)
    finally:
        if os.path.isfile(out):
            os.remove(out)
    return origin, time


def _stack_high_orders(series):
    """First two 4th-moment traces, then the first two 5th-moment traces."""
    return np.concatenate([
        np.asarray(series[4][:2], dtype=np.float32),
        np.asarray(series[5][:2], dtype=np.float32),
    ], axis=0)


def _ols_from_gaussian_cache(args, case):
    """Stage II OLS curves already stored with the Gaussian baseline."""
    end = float(args.DISCUSSION_END_TIME)
    mode = args.DISCUSSION_NOISE_MODE
    path = os.path.join(
        case, f"noise_{args.NOISE_LEVEL}", "feedback", "figure_cache",
        f"gaussian_{int(args.DISCUSSION_TRAJECTORIES)}_t{end:g}_{mode}_seed{args.SEED}.npz",
    )
    if not os.path.isfile(path):
        return None
    with np.load(path, allow_pickle=False) as bundle:
        if "ols_calibrated__high4" not in bundle.files or "ols_calibrated__high5" not in bundle.files:
            return None
        values = np.concatenate([
            np.asarray(bundle["ols_calibrated__high4"][:2], dtype=np.float32),
            np.asarray(bundle["ols_calibrated__high5"][:2], dtype=np.float32),
        ], axis=0)
        time = np.asarray(bundle["ols_calibrated__Time_ind"], dtype=np.float64)
    return values, time


def _ensure_kdv_moment_cache(path):
    import subprocess
    import sys
    if os.path.isfile(path):
        with np.load(path, allow_pickle=False) as bundle:
            needed = {"t", "truth", "tfdm_pre", "sran_pre", "vae_pre", "tfdm", "sran", "vae", "ols"}
            if needed.issubset(bundle.files):
                print(f"[INFO] Reusing KdV moment cache {path}", flush=True)
                return
    script = os.path.join(os.path.dirname(__file__), "kdv", "discussion5_moments.py")
    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    print(f"[INFO] Computing KdV-32 fourth and fifth moments", flush=True)
    subprocess.check_call([sys.executable, script], env=env)


def run_discussion5_fifth_moment_figure(args, device, base_path, kdv_npz, save_path):
    """Stage II in columns 1–4 and feedback in columns 5–8, for two 4th and two 5th moments."""
    import config
    from .helper import discussion_choice5_rollout

    regimes = (
        ("equipart", "Equipartition", 10000),
        ("cascade", "Forward cascade", 10000),
        ("dual_cascade", "Dual cascade", 10000),
        ("periodic_cascade", "Periodic cascade", 10000),
        ("random_cascade_deterministic", "Random cascade", 10000),
        ("perturbed_cascade", "Perturbed cascade", 20000),
    )
    tag = f"m45_{int(args.DISCUSSION_TRAJECTORIES)}_t{float(args.DISCUSSION_END_TIME):g}_{args.DISCUSSION_NOISE_MODE}_seed{args.SEED}.npz"
    _ensure_kdv_moment_cache(kdv_npz)
    saved_feedback = getattr(args, "DISCUSSION_FEEDBACK", None)
    saved_name = args.params_name
    saved_log = args.LOG_SAVE_PATH
    saved_count = getattr(args, "DISCUSSION_CHECKPOINT_SAMPLES", None)
    rows = []
    try:
        for regime, label, count in regimes:
            if regime == "perturbed_cascade":
                case = config.case_directory(
                    config.DIR_TRIAD, regime, str(device),
                    getattr(args, "PERTURB_EPSILON", 0.2), args.SEED,
                )
            else:
                case = os.path.join(base_path, regime)
            cache = os.path.join(case, f"noise_{args.NOISE_LEVEL}", "feedback", "figure_cache", tag)
            neural_cache = cache + ".neural.npz"
            if os.path.isfile(cache):
                print(f"[INFO] Reusing fifth-moment cache {cache}", flush=True)
                with np.load(cache, allow_pickle=False) as bundle:
                    stored = {key: bundle[key] for key in bundle.files}
            else:
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                if os.path.isfile(neural_cache):
                    print(f"[INFO] Reusing neural fifth-moment cache {neural_cache}", flush=True)
                    with np.load(neural_cache, allow_pickle=False) as bundle:
                        stored = {key: bundle[key] for key in bundle.files}
                else:
                    args.params_name = regime
                    args.LOG_SAVE_PATH = os.path.join(case, f"noise_{args.NOISE_LEVEL}")
                    args.DISCUSSION_CHECKPOINT_SAMPLES = count
                    args.DISCUSSION_PRECOMPUTE_HIGH_ORDER_MOMENTS = True
                    args.DISCUSSION_QUIET = True
                    stored = {}
                    for stage, flag in (("origin", None), ("feedback", "plot")):
                        args.DISCUSSION_FEEDBACK = flag
                        print(f"[INFO] {label} {stage} fifth-moment rollout", flush=True)
                        np.random.seed(args.SEED)
                        pack = discussion_choice5_rollout(args, device, plot_composite=False)
                        ho = pack["high_order_moment_series"]
                        stored["time"] = np.asarray(pack["Time_ind"], dtype=np.float64)
                        for name in ("gt", "tfdm", "sran", "vae"):
                            stored[f"{stage}_{name}"] = _stack_high_orders(ho[name])
                    np.savez_compressed(neural_cache, **stored)
                    print(f"[INFO] Saved {neural_cache}", flush=True)
                cached_ols = _ols_from_gaussian_cache(args, case)
                if cached_ols is None:
                    origin_ols, ols_time = _ols_fifth_moments_subprocess(args, regime, case)
                else:
                    origin_ols, ols_time = cached_ols
                    print(f"[INFO] Reusing Stage II OLS moments for {label}", flush=True)
                stored["origin_ols"] = origin_ols
                stored["origin_ols_time"] = ols_time
                np.savez_compressed(cache, **stored)
                print(f"[INFO] Saved {cache}", flush=True)
            def stage_block(stage, source):
                block = {name: source[f"{stage}_{name}"] for name in ("gt", "tfdm", "sran", "vae")}
                if stage == "origin":
                    block["ols"] = source["origin_ols"]
                    block["ols_time"] = source["origin_ols_time"]
                else:
                    block["ols"] = None
                return block
            rows.append({
                "label": label,
                "time": stored["time"],
                "origin": stage_block("origin", stored),
                "feedback": stage_block("feedback", stored),
            })
    finally:
        args.params_name = saved_name
        args.LOG_SAVE_PATH = saved_log
        args.DISCUSSION_FEEDBACK = saved_feedback
        if saved_count is None and hasattr(args, "DISCUSSION_CHECKPOINT_SAMPLES"):
            delattr(args, "DISCUSSION_CHECKPOINT_SAMPLES")
        else:
            args.DISCUSSION_CHECKPOINT_SAMPLES = saved_count

    with np.load(kdv_npz, allow_pickle=False) as bundle:
        kdv_time = np.asarray(bundle["t"], dtype=np.float64)
        truth = np.asarray(bundle["truth"], dtype=np.float64)
        ols = np.asarray(bundle["ols"], dtype=np.float64)
        before = {name: np.asarray(bundle[name], dtype=np.float64) for name in ("tfdm_pre", "sran_pre", "vae_pre")}
        after = {name: np.asarray(bundle[name], dtype=np.float64) for name in ("tfdm", "sran", "vae")}
    # The Heun Gaussian is identified on the training trajectories, which end at t=10.
    train = kdv_time <= 10.0 + 1e-9
    ols_time = kdv_time[train]
    ols = ols[train]
    for group, label in ((0, "KdV low modes"), (1, "KdV high modes")):
        def curves(values):
            return values[:, group, :].T
        rows.append({
            "label": label,
            "time": kdv_time,
            "origin": {
                "gt": curves(truth),
                "tfdm": curves(before["tfdm_pre"]),
                "sran": curves(before["sran_pre"]),
                "vae": curves(before["vae_pre"]),
                "ols": curves(ols),
                "ols_time": ols_time,
            },
            "feedback": {
                "gt": curves(truth),
                "tfdm": curves(after["tfdm"]),
                "sran": curves(after["sran"]),
                "vae": curves(after["vae"]),
                "ols": None,
            },
        })
    plot_discussion5_fifth_moment_recovery(
        rows, save_path, fs=30, fs_xaxis=26, fs_yaxis=28,
    )


def plot_discussion_stage_columns(
    rows,
    save_path,
    log_label,
    fs=22,
    fs_xaxis=16,
    fs_yaxis=16,
):
    """Six columns: three quantities at Stage II, then the same three after feedback."""
    from matplotlib.lines import Line2D

    # Overlap, top to bottom: orange TFDM, pink SRAN, green VAE, then ground truth.
    series_keys = (
        ("gt", "Ground Truth", "black", "-", 2.0, 2),
        ("tfdm", "FEX-TFDM", "#ff7f0e", "-", 1.6, 5),
        ("sran", "FEX-SRAN", "#e377c2", "-", 1.6, 4),
        ("vae", "FEX-VAE", "#2ca02c", "-", 1.6, 3),
    )
    nrows, ncols = len(rows), 6
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.6 * ncols, 3.2 * nrows), sharex=True, squeeze=False,
    )
    for r, row in enumerate(rows):
        titles = row["titles"]
        for c in range(ncols):
            ax = axes[r, c]
            stage = "origin" if c < 3 else "feedback"
            component = c % 3
            block = row[stage]
            time = np.asarray(block["time"], dtype=float)
            for key, _label, color, style, width, z in sorted(series_keys, key=lambda item: item[5]):
                values = block.get(key)
                if values is None:
                    continue
                ax.plot(time, np.asarray(values[component], dtype=float), style,
                        color=color, linewidth=width, zorder=z)
            if stage == "origin" and block.get("ols") is not None:
                ax.plot(
                    np.asarray(block["ols_time"], dtype=float),
                    np.asarray(block["ols"][component], dtype=float),
                    "--", color="#0072B2", linewidth=1.6, zorder=2.5,
                )
            _shade_training_domain(ax, 10.0)
            if r == 0:
                ax.set_title(titles[c], fontsize=fs)
            if c == 0:
                ax.set_ylabel(row["label"], fontsize=fs_yaxis, labelpad=12)
            if r == nrows - 1:
                ax.set_xlabel("Time", fontsize=fs_xaxis)
            ax.tick_params(axis="both", labelsize=fs_xaxis)
            ax.grid(True, alpha=0.25, linestyle="-", linewidth=0.6)
            ax.yaxis.get_offset_text().set_fontsize(max(10, fs_xaxis - 4))
    handles = [
        Line2D([0], [0], color=color, lw=2.5, linestyle=style, label=label)
        for _key, label, color, style, _width, _z in series_keys
    ]
    handles += [
        Line2D([0], [0], color="#0072B2", lw=2.5, linestyle="--", label="OLS + Gaussian"),
        _training_domain_handle(),
    ]
    fig.legend(
        handles=handles, loc="upper center", ncol=6, fontsize=fs, frameon=False,
        bbox_to_anchor=(0.5, 1.01), borderaxespad=0.0,
    )
    plt.tight_layout(rect=[0.04, 0.02, 1, 0.93])
    save_path = os.path.abspath(save_path)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    root, ext = os.path.splitext(save_path)
    if ext.lower() != ".png":
        png_path = root + ".png"
        plt.savefig(png_path, dpi=300, bbox_inches="tight")
        print(f"[INFO] Saved {log_label} PNG to: {png_path}")
    plt.close(fig)
    print(f"[INFO] Saved {log_label} to: {save_path}")


def _stage_titles(names):
    return [stage + "\n" + name for stage in ("Stage II", "Feedback") for name in names]


def _ensure_kdv_low_moment_cache(path):
    import subprocess
    import sys
    needed = {
        "t", "truth_mean", "truth_cov", "truth_m3",
        "tfdm_pre_mean", "sran_pre_mean", "vae_pre_mean",
        "tfdm_mean", "sran_mean", "vae_mean",
        "ols_t", "ols_mean", "ols_cov", "ols_m3",
    }
    if os.path.isfile(path):
        with np.load(path, allow_pickle=False) as bundle:
            if needed.issubset(bundle.files):
                print(f"[INFO] Reusing KdV mean/covariance cache {path}", flush=True)
                return
    script = os.path.join(os.path.dirname(__file__), "kdv", "discussion5_moments.py")
    env = os.environ.copy()
    env.update({
        "KMP_DUPLICATE_LIB_OK": "TRUE",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })
    print("[INFO] Computing KdV-32 means, covariances, and third moments", flush=True)
    subprocess.check_call([sys.executable, script, "--low"], env=env)


def run_discussion_low_order_figures(args, device, base_path, kdv_npz):
    """Four figures: means, variances, cross-covariances, and three third moments."""
    import config

    regimes = (
        ("equipart", "Equipartition"),
        ("cascade", "Forward cascade"),
        ("dual_cascade", "Dual cascade"),
        ("periodic_cascade", "Periodic cascade"),
        ("random_cascade_deterministic", "Random cascade"),
        ("perturbed_cascade", "Perturbed cascade"),
    )
    tag = (
        f"{int(args.DISCUSSION_TRAJECTORIES)}_t{float(args.DISCUSSION_END_TIME):g}_"
        f"{args.DISCUSSION_NOISE_MODE}_seed{args.SEED}.npz"
    )
    _ensure_kdv_low_moment_cache(kdv_npz)
    third = ((0, 1, 2), (0, 1, 1), (0, 2, 2))
    specs = (
        ("discussion5_first_moment.pdf", "first moments",
         _stage_titles((r"$\langle u_1\rangle$", r"$\langle u_2\rangle$", r"$\langle u_3\rangle$")),
         "mean"),
        ("discussion5_variance.pdf", "variances",
         _stage_titles((
             r"$\mathrm{cov}(u_1,u_1)$", r"$\mathrm{cov}(u_2,u_2)$", r"$\mathrm{cov}(u_3,u_3)$",
         )),
         "var"),
        ("discussion5_covariance.pdf", "cross-covariances",
         _stage_titles((
             r"$\mathrm{cov}(u_1,u_2)$", r"$\mathrm{cov}(u_1,u_3)$", r"$\mathrm{cov}(u_2,u_3)$",
         )),
         "cross"),
        ("discussion5_third_moment.pdf", "third moments",
         _stage_titles((
             r"$\langle M_{123}\rangle$", r"$\langle M_{122}\rangle$", r"$\langle M_{133}\rangle$",
         )),
         "third"),
    )

    def components(mean, cov, moment):
        cross = ((0, 1), (0, 2), (1, 2))
        return {
            "mean": np.asarray(mean, dtype=np.float32),
            "var": np.stack([cov[i, i] for i in range(3)]).astype(np.float32),
            "cross": np.stack([cov[i, j] for i, j in cross]).astype(np.float32),
            "third": np.stack([moment[i, j, k] for i, j, k in third]).astype(np.float32),
        }

    rows_by_kind = {kind: [] for _pdf, _label, _titles, kind in specs}
    for regime, label in regimes:
        if regime == "perturbed_cascade":
            case = config.case_directory(
                config.DIR_TRIAD, regime, str(device),
                getattr(args, "PERTURB_EPSILON", 0.2), args.SEED,
            )
        else:
            case = os.path.join(base_path, regime)
        cache = os.path.join(case, f"noise_{args.NOISE_LEVEL}", "feedback", "figure_cache")
        gauss_path = os.path.join(
            cache,
            f"gaussian_{int(args.DISCUSSION_TRAJECTORIES)}_t{float(args.DISCUSSION_END_TIME):g}_"
            f"{args.DISCUSSION_NOISE_MODE}_seed{args.SEED}.npz",
        )
        with np.load(os.path.join(cache, "origin_" + tag), allow_pickle=False) as origin, \
             np.load(os.path.join(cache, "feedback_" + tag), allow_pickle=False) as feedback, \
             np.load(gauss_path, allow_pickle=False) as gauss:
            origin_time = np.asarray(origin["Time_ind"], dtype=np.float64)
            feedback_time = np.asarray(feedback["Time_ind"], dtype=np.float64)
            ols_time = np.asarray(gauss["ols_calibrated__Time_ind"], dtype=np.float64)
            origin_parts = {
                name: components(origin[f"mean_pred_{name}"], origin[f"cov_pred_{name}"], origin[f"moment3_pred_{name}"])
                if name != "gt" else
                components(origin["mean_gt"], origin["cov_gt"], origin["moment3_gt"])
                for name in ("gt", "tfdm", "sran", "vae")
            }
            feedback_parts = {
                "gt": components(feedback["mean_gt"], feedback["cov_gt"], feedback["moment3_gt"]),
                **{
                    name: components(
                        feedback[f"mean_pred_{name}"], feedback[f"cov_pred_{name}"], feedback[f"moment3_pred_{name}"],
                    )
                    for name in ("tfdm", "sran", "vae")
                },
            }
            ols_parts = components(
                gauss["ols_calibrated__mean"], gauss["ols_calibrated__cov"], gauss["ols_calibrated__moment3"],
            )
        for _pdf, _label, titles, kind in specs:
            rows_by_kind[kind].append({
                "label": label,
                "titles": titles,
                "origin": {
                    "time": origin_time,
                    **{name: origin_parts[name][kind] for name in ("gt", "tfdm", "sran", "vae")},
                    "ols": ols_parts[kind],
                    "ols_time": ols_time,
                },
                "feedback": {
                    "time": feedback_time,
                    **{name: feedback_parts[name][kind] for name in ("gt", "tfdm", "sran", "vae")},
                    "ols": None,
                },
            })

    with np.load(kdv_npz, allow_pickle=False) as bundle:
        kdv_time = np.asarray(bundle["t"], dtype=np.float64)
        ols_time = np.asarray(bundle["ols_t"], dtype=np.float64)
        def group_parts(prefix, group):
            mean = np.asarray(bundle[f"{prefix}_mean"][:, group, :].T, dtype=np.float32)
            cov = np.asarray(bundle[f"{prefix}_cov"][:, group], dtype=np.float64)
            moment = np.asarray(bundle[f"{prefix}_m3"][:, group, :].T, dtype=np.float32)
            cov_t = np.transpose(cov, (1, 2, 0))
            return {
                "mean": mean,
                "var": np.stack([cov_t[i, i] for i in range(3)]).astype(np.float32),
                "cross": np.stack([cov_t[i, j] for i, j in ((0, 1), (0, 2), (1, 2))]).astype(np.float32),
                "third": moment,
            }
        stored = {}
        for group, label in ((0, "KdV low modes"), (1, "KdV high modes")):
            stored[label] = {
                "origin": {name: group_parts(prefix, group) for name, prefix in (
                    ("gt", "truth"), ("tfdm", "tfdm_pre"), ("sran", "sran_pre"), ("vae", "vae_pre"),
                )},
                "feedback": {name: group_parts(prefix, group) for name, prefix in (
                    ("gt", "truth"), ("tfdm", "tfdm"), ("sran", "sran"), ("vae", "vae"),
                )},
                "ols": group_parts("ols", group),
            }
    for _pdf, label, titles, kind in specs:
        for row_label, blocks in stored.items():
            rows_by_kind[kind].append({
                "label": row_label,
                "titles": titles,
                "origin": {
                    "time": kdv_time,
                    **{name: blocks["origin"][name][kind] for name in ("gt", "tfdm", "sran", "vae")},
                    "ols": blocks["ols"][kind],
                    "ols_time": ols_time,
                },
                "feedback": {
                    "time": kdv_time,
                    **{name: blocks["feedback"][name][kind] for name in ("gt", "tfdm", "sran", "vae")},
                    "ols": None,
                },
            })
        plot_discussion_stage_columns(
            rows_by_kind[kind], os.path.join(base_path, _pdf), f"discussion 5 {label}",
        )


def plot_discussion5_offdiagonal_cov_grid(
    packs,
    save_path,
    row_labels=("Equipartition", "Cascade", "Dual cascade"),
    fs=20,
):
    """
    3×3 grid: rows = regimes, columns = cov(u1,u2), cov(u1,u3), cov(u2,u3).
    Curves: Ground truth, FEX-TFDM time-independent, FEX-TFDM time-dependent
    (dependent only up to ``Time_dep``).

    ``packs`` are dicts from ``discussion_choice5_rollout(..., plot_composite=False)``:
    Time_ind, Time_dep, cov_gt, cov_pred_tfdm (or cov_pred_ind), cov_pred_dep.
    """
    from matplotlib.lines import Line2D

    assert len(packs) == len(row_labels) == 3
    ij_cols = [(0, 1), (0, 2), (1, 2)]
    col_labels = [
        r"$\mathrm{cov}(u_1,u_2)$",
        r"$\mathrm{cov}(u_1,u_3)$",
        r"$\mathrm{cov}(u_2,u_3)$",
    ]
    gt_color = "black"
    ind_color = "#ff7f0e"
    dep_color = "#1f77b4"

    fig, axes = plt.subplots(3, 3, figsize=(18, 12), sharex=False)

    for row, (axrow, pack, rlabel) in enumerate(zip(axes, packs, row_labels)):
        Time_ind = np.asarray(pack["Time_ind"], dtype=float).ravel()
        Time_dep = np.asarray(pack["Time_dep"], dtype=float).ravel()
        cov_gt = pack["cov_gt"]
        cov_tfdm = pack.get("cov_pred_tfdm", pack["cov_pred_ind"])
        cov_dep = pack["cov_pred_dep"]

        for col, (i, j) in enumerate(ij_cols):
            ax = axrow[col]
            y_gt = cov_gt[i, j, :]
            y_ind = cov_tfdm[i, j, :]
            y_dep_full = cov_dep[i, j, :]
            n_dep = min(Time_dep.size, np.asarray(y_dep_full).shape[-1])
            y_dep = np.asarray(y_dep_full).reshape(-1)[:n_dep]
            t_dep = Time_dep[:n_dep]

            ax.plot(Time_ind, y_gt, "-", color=gt_color, linewidth=2.0, label="Ground Truth")
            ax.plot(
                Time_ind,
                y_ind,
                "-",
                color=ind_color,
                linewidth=1.8,
                label="FEX-TFDM-time independent",
            )
            ax.plot(
                t_dep,
                y_dep,
                "-",
                color=dep_color,
                linewidth=1.8,
                label="FEX-TFDM-time-dependent",
            )

            if row == 0:
                ax.set_title(col_labels[col], fontsize=fs)
            if col == 0:
                ax.set_ylabel(rlabel, fontsize=fs)
            if row == 2:
                ax.set_xlabel("Time", fontsize=fs)
            ax.tick_params(axis="both", labelsize=fs)
            ax.grid(False)

    handles = [
        Line2D([0], [0], color=gt_color, lw=2.5, linestyle="-", label="Ground Truth"),
        Line2D(
            [0],
            [0],
            color=ind_color,
            lw=2.5,
            linestyle="-",
            label="FEX-TFDM-time independent",
        ),
        Line2D(
            [0],
            [0],
            color=dep_color,
            lw=2.5,
            linestyle="-",
            label="FEX-TFDM-time-dependent",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        fontsize=fs,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    save_path = os.path.abspath(save_path)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved discussion choice 5 off-diagonal cov grid to: {save_path}")


def run_discussion_choice5_offdiagonal_cov_grid(
    args,
    base_path: str,
    dir_example: str,
    model_name: str,
    rollout_worker,
    regimes=("equipart", "cascade", "dual_cascade"),
    fs=20,
):
    """
    Three rollouts (one per regime), then :func:`plot_discussion5_offdiagonal_cov_grid`.
    """
    _saved_pn = args.params_name
    _saved_log = args.LOG_SAVE_PATH
    packs = []
    try:
        for regime in regimes:
            args.params_name = regime
            args.LOG_SAVE_PATH = f"{base_path}/{regime}"
            packs.append(rollout_worker(plot_composite=False))
    finally:
        args.params_name = _saved_pn
        args.LOG_SAVE_PATH = _saved_log
    out_dir = os.path.join(dir_example, model_name, "Results")
    os.makedirs(out_dir, exist_ok=True)
    save_pdf = os.path.abspath(
        os.path.join(out_dir, "discussion_offdiag_cov_grid.pdf")
    )
    print(f"[INFO] Discussion choice 5 off-diagonal cov output path: {save_pdf}")
    plot_discussion5_offdiagonal_cov_grid(packs, save_path=save_pdf, fs=fs)


def plot_probability_distributions(u_all, u_pred, Time_record, save_path=None, title_suffix="FEX-framework"):
    """
    Plot probability distributions and joint distributions comparing ground truth and prediction.
    
    Args:
        u_all (np.ndarray): Ground truth trajectories (NPATH, 3, time_steps)
        u_pred (np.ndarray): Predicted trajectories (NPATH, 3, time_steps)
        Time_record (np.ndarray): Time points
        save_path (str): Path to save the plot
        title_suffix (str): Suffix for the title
    """
    fig, axs = plt.subplots(2, 3, figsize=(18, 12))
    
    # Select a time point for analysis (e.g., middle of simulation)
    time_idx = len(Time_record) // 2
    print(f"Plotting distributions at time step {time_idx} (t = {Time_record[time_idx]:.2f})")
    
    # Extract data at the selected time point
    u1_truth = u_all[:, 0, time_idx]
    u2_truth = u_all[:, 1, time_idx]
    u3_truth = u_all[:, 2, time_idx]
    
    u1_pred = u_pred[:, 0, time_idx]
    u2_pred = u_pred[:, 1, time_idx]
    u3_pred = u_pred[:, 2, time_idx]
    
    # Top row: Probability distributions for each mode
    mode_data = [(u1_truth, u1_pred, 'u1'), (u2_truth, u2_pred, 'u2'), (u3_truth, u3_pred, 'u3')]
    
    for idx, (truth_data, pred_data, mode_name) in enumerate(mode_data):
        ax = axs[0, idx]
        
        # Create histogram bins
        all_data = np.concatenate([truth_data, pred_data])
        bins = np.linspace(np.min(all_data), np.max(all_data), 50)
        
        # Plot histograms
        hist_truth, bin_edges = np.histogram(truth_data, bins=bins, density=True)
        hist_pred, _ = np.histogram(pred_data, bins=bins, density=True)
        
        # Plot with log scale
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        ax.semilogy(bin_centers, hist_truth, 'b-', linewidth=2, label=f'Ground Truth {mode_name}')
        ax.semilogy(bin_centers, hist_pred, 'k--', linewidth=2, label=f'Prediction {mode_name}')
        
        # Remove grid and clean up styling
        ax.grid(False)
        ax.set_xlabel('')
        ax.set_ylabel('Probability Density')
        ax.set_title('')
        ax.legend(frameon=False)
        
        # Set y-axis limits similar to the image
        ax.set_ylim(1e-2, 10) # 10 for cascade, 3e-01 for equipart
        ax.set_xlim(-5, 5)
        # Remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    # Bottom row: Joint distributions (scatter plots)
    joint_pairs = [(u1_truth, u2_truth, u1_pred, u2_pred, 'u1', 'u2'),
                   (u1_truth, u3_truth, u1_pred, u3_pred, 'u1', 'u3'),
                   (u2_truth, u3_truth, u2_pred, u3_pred, 'u2', 'u3')]
    
    for idx, (x_truth, y_truth, x_pred, y_pred, x_label, y_label) in enumerate(joint_pairs):
        ax = axs[1, idx]
        
        # Plot ground truth (blue dots only, like in the reference image)
        ax.scatter(x_truth, y_truth, c='blue', s=1, alpha=0.6, label='Ground Truth')
        
        ax.set_xlabel('')
        ax.set_ylabel(y_label)
        ax.set_title('')
        
        # Remove grid and clean up styling
        ax.grid(False)
        
        # Remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Set equal aspect ratio for better visualization
        ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.95, bottom=0.1, left=0.1, right=0.95)
    
    if save_path:
        plt.savefig(os.path.join(save_path, 'probability_distributions.pdf'), dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig


def plot_mean_comparison_tfdm_vae_nn(mean_state_record, mean_state_nn, mean_state_tfdm, mean_state_vae, Time_record, save_path=None):
    """Plot mean components with Ground Truth / FEX+TFDM / FEX+SRAN / FEX+VAE."""
    fig, axs = plt.subplots(3, 1, figsize=(12, 15), sharex=True)
    for i in range(3):
        axs[i].plot(Time_record, mean_state_record[i], linestyle=':', color='black', linewidth=3,
                    label=fr'Ground Truth $\langle u_{i+1} \rangle$')
        axs[i].plot(Time_record, mean_state_nn[i], linestyle='-', color='pink', linewidth=2.5,
                    label=fr'Prediction - FEX+TFDM $\langle u_{i+1} \rangle$')
        axs[i].plot(Time_record, mean_state_tfdm[i], linestyle='-', color='orange', linewidth=2.5,
                    label=fr'Prediction - FEX+SRAN $\langle u_{i+1} \rangle$')
        axs[i].plot(Time_record, mean_state_vae[i], linestyle='-', color='green', linewidth=2.5,
                    label=fr'Prediction - FEX+VAE $\langle u_{i+1} \rangle$')
        axs[i].set_ylabel(fr'Mean $u_{i+1}$', fontsize=15)
        axs[i].set_title(f'Component {i+1}', fontsize=18)
        axs[i].legend(loc='upper right', frameon=False, fontsize=11)
        axs[i].tick_params(axis='both', labelsize=12)
    axs[2].set_xlabel('Time', fontsize=15)
    plt.tight_layout()
    plt.suptitle('Mean Values: FEX+TFDM / FEX+SRAN / FEX+VAE', fontsize=20, y=1.02)
    plt.subplots_adjust(top=0.9)
    if save_path:
        plt.savefig(os.path.join(save_path, 'mean_components_over_time.pdf'), dpi=300, bbox_inches='tight')
    plt.show()
    return fig


def plot_covariance_comparison_tfdm_vae_nn(cov_state_record, cov_state_nn, cov_state_tfdm, cov_state_vae, Time_record, save_path=None):
    fig, axs = plt.subplots(3, 3, figsize=(15, 15))
    for i in range(3):
        for j in range(3):
            axs[i, j].plot(Time_record, cov_state_record[i, j], linestyle=':', color='black', linewidth=2, label='Ground Truth')
            axs[i, j].plot(Time_record, cov_state_nn[i, j], linestyle='-', color='pink', linewidth=2, label='FEX+TFDM')
            axs[i, j].plot(Time_record, cov_state_tfdm[i, j], linestyle='-', color='orange', linewidth=2, label='FEX+SRAN')
            axs[i, j].plot(Time_record, cov_state_vae[i, j], linestyle='-', color='green', linewidth=2, label='FEX+VAE')
            axs[i, j].set_title(f'Cov(u{i+1}, u{j+1})', fontsize=12)
            axs[i, j].set_xlabel('Time', fontsize=10)
            axs[i, j].set_ylabel('Covariance', fontsize=10)
            axs[i, j].legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.suptitle('Covariance Comparison: FEX+TFDM / FEX+SRAN / FEX+VAE', fontsize=16, y=1.02)
    plt.subplots_adjust(top=0.9)
    if save_path:
        plt.savefig(os.path.join(save_path, 'covariance_comparison.pdf'), dpi=300, bbox_inches='tight')
    plt.show()
    return fig


def plot_energy_comparison_tfdm_vae_nn(Energy_MC_all, Energy_MC_nn, Energy_MC_tfdm, Energy_MC_vae, Time_record, save_path=None):
    fig, axs = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    energy_labels = ['Total', 'Mode 1', 'Mode 2', 'Mode 3']
    for idx, label in enumerate(energy_labels):
        ax = axs[idx // 2, idx % 2]
        ax.plot(Time_record, Energy_MC_all[idx], color='black', linestyle=':', linewidth=2, label=f'{label} (Truth)')
        ax.plot(Time_record, Energy_MC_nn[idx], color='pink', linewidth=2, label=f'{label} (FEX+TFDM)')
        ax.plot(Time_record, Energy_MC_tfdm[idx], color='orange', linewidth=2, label=f'{label} (FEX+SRAN)')
        ax.plot(Time_record, Energy_MC_vae[idx], color='green', linewidth=2, label=f'{label} (FEX+VAE)')
        ax.set_title(label)
        ax.set_xlabel('Time')
        ax.set_ylabel('Energy')
        ax.legend(frameon=False)
    plt.tight_layout()
    plt.suptitle('Energy Comparison: FEX+TFDM / FEX+SRAN / FEX+VAE', fontsize=16, y=1.02)
    plt.subplots_adjust(top=0.9)
    if save_path:
        plt.savefig(os.path.join(save_path, 'energy_comparison.pdf'), dpi=300, bbox_inches='tight')
    plt.show()
    return fig


def plot_third_order_moments_tfdm_vae_nn(moment3_state_record, moment3_state_nn, moment3_state_tfdm, moment3_state_vae, Time_record, save_path=None):
    fig, axs = plt.subplots(4, 1, figsize=(12, 20), sharex=True)
    moment_indices = [(0, 1, 2), (0, 1, 1), (0, 2, 2), (1, 1, 2)]
    moment_labels = [r'$\langle M_{123} \rangle$', r'$\langle M_{122} \rangle$', r'$\langle M_{133} \rangle$', r'$\langle M_{223} \rangle$']
    for idx, (i, j, k) in enumerate(moment_indices):
        axs[idx].plot(Time_record, moment3_state_record[i, j, k, :], linestyle=':', color='black', linewidth=3, label=f'Ground Truth {moment_labels[idx]}')
        axs[idx].plot(Time_record, moment3_state_nn[i, j, k, :], linestyle='-', color='pink', linewidth=2.5, label=f'FEX+TFDM {moment_labels[idx]}')
        axs[idx].plot(Time_record, moment3_state_tfdm[i, j, k, :], linestyle='-', color='orange', linewidth=2.5, label=f'FEX+SRAN {moment_labels[idx]}')
        axs[idx].plot(Time_record, moment3_state_vae[i, j, k, :], linestyle='-', color='green', linewidth=2.5, label=f'FEX+VAE {moment_labels[idx]}')
        axs[idx].set_ylabel('3rd Moment', fontsize=15)
        axs[idx].set_title(moment_labels[idx], fontsize=18)
        axs[idx].legend(loc='upper right', frameon=False, fontsize=11)
    axs[3].set_xlabel('Time', fontsize=15)
    plt.tight_layout()
    plt.suptitle('Third-Order Moments: FEX+TFDM / FEX+SRAN / FEX+VAE', fontsize=20, y=1.02)
    plt.subplots_adjust(top=0.95)
    if save_path:
        plt.savefig(os.path.join(save_path, 'third_order_moments_over_time.pdf'), dpi=300, bbox_inches='tight')
    plt.show()
    return fig


def plot_high_order_moments_tfdm_vae_nn(
    moment_state_record,
    moment_state_single,
    moment_state_tfdm,
    moment_state_vae,
    Time_record,
    order: int,
    index_tuples,
    save_path=None,
    *,
    single_method_label: str = "FEX+TFDM",
    show_figure: bool = True,
    figure_filename: str | None = None,
):
    """
    Plot four selected central moments of given ``order`` (each row is one multi-index), same layout as
    ``plot_third_order_moments_tfdm_vae_nn``. ``moment_*`` arrays have shape (4, n_time).

    ``single_method_label`` names the pink curve (FEX+TFDM in training scripts, FEX-TFDM in ``discussion_test``).
    If ``figure_filename`` is set, it is used as the PDF name under ``save_path`` instead of the default
    ``fourth_order_moments_over_time.pdf``, etc. When ``show_figure`` is False, the figure is closed after save.
    """
    fig, axs = plt.subplots(4, 1, figsize=(12, 20), sharex=True)
    moment_labels = []
    for tup in index_tuples:
        sub = "".join(str(i) for i in tup)
        moment_labels.append(rf"$M^{{({order})}}_{{{sub}}}$")

    for idx in range(4):
        axs[idx].plot(
            Time_record,
            moment_state_record[idx, :],
            linestyle=":",
            color="black",
            linewidth=3,
            label=f"Ground Truth {moment_labels[idx]}",
        )
        axs[idx].plot(
            Time_record,
            moment_state_single[idx, :],
            linestyle="-",
            color="pink",
            linewidth=2.5,
            label=f"{single_method_label} {moment_labels[idx]}",
        )
        axs[idx].plot(
            Time_record,
            moment_state_tfdm[idx, :],
            linestyle="-",
            color="orange",
            linewidth=2.5,
            label=f"FEX-SRAN {moment_labels[idx]}",
        )
        axs[idx].plot(
            Time_record,
            moment_state_vae[idx, :],
            linestyle="-",
            color="green",
            linewidth=2.5,
            label=f"FEX-VAE {moment_labels[idx]}",
        )
        axs[idx].set_ylabel(f"{order}th moment", fontsize=15)
        axs[idx].set_title(moment_labels[idx], fontsize=18)
        axs[idx].legend(loc="upper right", frameon=False, fontsize=11)
    axs[3].set_xlabel("Time", fontsize=15)
    plt.tight_layout()
    plt.suptitle(
        f"{order}-Order Moments: {single_method_label} / FEX-SRAN / FEX-VAE",
        fontsize=20,
        y=1.02,
    )
    plt.subplots_adjust(top=0.95)
    if save_path:
        fname = {
            4: "fourth_order_moments_over_time.pdf",
            5: "fifth_order_moments_over_time.pdf",
            6: "sixth_order_moments_over_time.pdf",
            7: "seventh_order_moments_over_time.pdf",
        }.get(order, f"order{order}_moments_over_time.pdf")
        plt.savefig(os.path.join(save_path, fname), dpi=300, bbox_inches="tight")
    if show_figure:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_probability_distributions_tfdm_vae_nn(u_all, u_pred_nn, u_pred_tfdm, u_pred_vae, Time_record, save_path=None):
    fig, axs = plt.subplots(2, 3, figsize=(18, 12))
    time_idx = len(Time_record) // 2
    print(f"Plotting distributions at time step {time_idx} (t = {Time_record[time_idx]:.2f})")

    truth = [u_all[:, 0, time_idx], u_all[:, 1, time_idx], u_all[:, 2, time_idx]]
    nnv = [u_pred_nn[:, 0, time_idx], u_pred_nn[:, 1, time_idx], u_pred_nn[:, 2, time_idx]]
    tfdm = [u_pred_tfdm[:, 0, time_idx], u_pred_tfdm[:, 1, time_idx], u_pred_tfdm[:, 2, time_idx]]
    vae = [u_pred_vae[:, 0, time_idx], u_pred_vae[:, 1, time_idx], u_pred_vae[:, 2, time_idx]]
    names = ['u1', 'u2', 'u3']
    for idx in range(3):
        ax = axs[0, idx]
        all_data = np.concatenate([truth[idx], nnv[idx], tfdm[idx], vae[idx]])
        bins = np.linspace(np.min(all_data), np.max(all_data), 50)
        hc_t, be = np.histogram(truth[idx], bins=bins, density=True)
        hc_n, _ = np.histogram(nnv[idx], bins=bins, density=True)
        hc_f, _ = np.histogram(tfdm[idx], bins=bins, density=True)
        hc_v, _ = np.histogram(vae[idx], bins=bins, density=True)
        centers = (be[:-1] + be[1:]) / 2
        ax.semilogy(centers, hc_t, 'k:', linewidth=2, label=f'Ground Truth {names[idx]}')
        ax.semilogy(centers, hc_n, color='pink', linewidth=2, label=f'FEX+TFDM {names[idx]}')
        ax.semilogy(centers, hc_f, color='orange', linewidth=2, label=f'FEX+SRAN {names[idx]}')
        ax.semilogy(centers, hc_v, color='green', linewidth=2, label=f'FEX+VAE {names[idx]}')
        ax.legend(frameon=False)
        ax.set_ylabel('Probability Density')

    pairs = [(0, 1), (0, 2), (1, 2)]
    for idx, (a, b) in enumerate(pairs):
        ax = axs[1, idx]
        ax.scatter(truth[a], truth[b], c='blue', s=1, alpha=0.3, label='Ground Truth')
        ax.scatter(nnv[a], nnv[b], c='pink', s=1, alpha=0.2, label='FEX+TFDM')
        ax.scatter(tfdm[a], tfdm[b], c='orange', s=1, alpha=0.2, label='FEX+SRAN')
        ax.scatter(vae[a], vae[b], c='green', s=1, alpha=0.2, label='FEX+VAE')
        ax.legend(frameon=False, fontsize=8)
        ax.set_aspect('equal', adjustable='box')

    plt.tight_layout()
    if save_path:
        plt.savefig(os.path.join(save_path, 'probability_distributions.pdf'), dpi=300, bbox_inches='tight')
    plt.show()
    return fig





def plot_energy_conservation(coefficients, noise_levels=None, save_dir=None):
    """
    Plot the sum of cross-terms (x1x2 + x2x3 + x1x3) for different noise levels.
    
    Args:
        coefficients (dict): Dictionary containing coefficients for each dimension
        noise_levels (list): List of noise levels (optional, will be inferred from data)
        save_path (str): Path to save the plot
    """
    # Set publication style
    mpl.rcParams.update({
        "font.family": "serif",
        "font.size": 12,
        "axes.labelsize": 12,
        "legend.fontsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.dpi": 100,
    })
    
    # Extract cross-terms from each dimension
    x2x3_values = coefficients['dim_1']['x2x3']  # From dimension 1
    x1x3_values = coefficients['dim_2']['x1x3']  # From dimension 2  
    x1x2_values = coefficients['dim_3']['x1x2']  # From dimension 3
    
    # Calculate the sum
    cross_terms_sum = [x2x3 + x1x3 + x1x2 for x2x3, x1x3, x1x2 in zip(x2x3_values, x1x3_values, x1x2_values)]
    
    # If noise_levels not provided, create default range
    if noise_levels is None:
        noise_levels = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8][:len(cross_terms_sum)]
    
    # Create the plot
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    set_figure_position(x=100, y=100, width=1000, height=600)
    
    # Plot the sum of cross-terms
    ax.plot(noise_levels, cross_terms_sum, 'o-', color='#2171B5', linewidth=3, markersize=8, 
            label='x1x2 + x2x3 + x1x3')
    
   
    
    # Add value annotations
    for i, (x, y) in enumerate(zip(noise_levels, cross_terms_sum)):
        ax.annotate(f'{y:.4f}', (x, y), textcoords="offset points", 
                   xytext=(0,10), ha='center', fontsize=9)
    
    ax.set_xlabel('Noise Level', fontsize=14)
    ax.set_ylabel('Cross-terms Sum', fontsize=14)
    ax.set_title('Sum of Cross-terms vs Noise Level', fontsize=16)
    ax.legend(loc='upper right', frameon=False)
    ax.grid(True, alpha=0.3)
    
    # Set x-axis limits to show full range
    ax.set_xlim(min(noise_levels) - 0.1, max(noise_levels) + 0.1)
    
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'Energy_conservation_sum.pdf'), dpi=300, bbox_inches='tight')
        print(f"Cross-terms sum plot saved to {os.path.join(save_dir, 'Energy_conservation_sum.pdf')}")
    
    plt.show()
    
    return fig



def plot_comparative_grid(u_all, u_pred_single, u_pred_ensemble,
                             Energy_MC_all, Energy_MC_single, Energy_MC_ensemble,
                             Time_record, dt,
                             save_path=None, title_suffix="FEX-framework-3D"):
    """
    4x6 comparison figure for 3D triad system:

      Rows 1–3 (3D scatter, one panel = one time snapshot):
        - Row 1: Numerical model (u_all)
        - Row 2: Emulator (single)
        - Row 3: Thermalized (ensemble)

      Row 4:
        - Energy vs time (log scale), up to that column's snapshot time.

    Args
    ----
    u_all, u_pred_single, u_pred_ensemble : np.ndarray
        Shape (NPATH, 3, Nt) or (NPATH, 3, Nt+1).
    Energy_MC_* : np.ndarray
        Shape (4, Nt)  # [total, u1, u2, u3]
    Time_record : np.ndarray
        Time indices (0..Nt-1 or Nt), length Nt.
    dt : float
        Time step.
    """

    # -------- style --------
    mpl.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.dpi": 150,
    })

    Nt = Time_record.shape[0]
    total_steps = Nt
    # target physical times (秒)
    target_times = [0.0, 1.0, 5.0, 7.0, 10.0, min(20.0, (total_steps - 1) * dt)]

    time_indices = []
    time_values = []
    for t in target_times:
        idx = min(int(round(t / dt)), total_steps - 1)
        time_indices.append(idx)
        time_values.append(idx * dt)

    all_states = np.concatenate([
        u_all.reshape(-1, 3),
        u_pred_single.reshape(-1, 3),
        u_pred_ensemble.reshape(-1, 3)
    ], axis=0)
    u1_min, u1_max = np.percentile(all_states[:, 0], [1, 99])
    u2_min, u2_max = np.percentile(all_states[:, 1], [1, 99])
    u3_min, u3_max = np.percentile(all_states[:, 2], [1, 99])

    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(f'3D triad: Numerical vs Emulator vs Thermalized – {title_suffix}',
                 fontsize=14, fontweight='bold')

    row_labels = ['Numerical model', 'Emulator', 'Thermalized']
    data_sets = [u_all, u_pred_single, u_pred_ensemble]

    np.random.seed(0)
    NPATH = u_all.shape[0]
    sample_size = min(1000, NPATH)
    sample_idx = np.random.choice(NPATH, sample_size, replace=False)

    for row in range(3):
        U = data_sets[row]  # (NPATH, 3, Nt)

        for col in range(6):
            tidx = time_indices[col]
            snapshot = U[sample_idx, :, tidx]  # (sample_size, 3)

            ax_idx = row * 6 + col + 1
            ax = fig.add_subplot(4, 6, ax_idx, projection='3d')

            ax.scatter(snapshot[:, 0],
                       snapshot[:, 1],
                       snapshot[:, 2],
                       s=2, alpha=0.25, c='tab:purple')

            ax.set_xlim([u1_min, u1_max])
            ax.set_ylim([u2_min, u2_max])
            ax.set_zlim([u3_min, u3_max])

            if col == 0:
                ax.set_xlabel('u1')
                ax.set_ylabel('u2')
                ax.set_zlabel('u3')
            else:
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_zticks([])


            if row == 0:
                ax.set_title(f't={time_values[col]:.1f}s\nstep={tidx}',
                             fontsize=9, pad=2)

            if col == 0:
                ax.text2D(-0.25, 0.5, row_labels[row],
                          transform=ax.transAxes,
                          fontsize=11, fontweight='bold',
                          rotation=90, va='center', ha='right')

    
    t_full = Time_record * dt

    for col in range(6):
        tidx = time_indices[col]
        ax_idx = 3 * 6 + col + 1
        ax = fig.add_subplot(4, 6, ax_idx)

        t_slice = t_full[:tidx + 1]

        # Numerical
        if Energy_MC_all is not None and Energy_MC_all.shape[1] > tidx:
            ax.plot(t_slice, Energy_MC_all[0, :tidx+1],
                    color='tab:red', lw=1.5, label='Numerical')

        # Emulator
        if Energy_MC_single is not None and Energy_MC_single.shape[1] > tidx:
            ax.plot(t_slice, Energy_MC_single[0, :tidx+1],
                    color='gray', lw=1.0, ls='--', label='Emulator')

        # Thermalized
        if Energy_MC_ensemble is not None and Energy_MC_ensemble.shape[1] > tidx:
            ax.plot(t_slice, Energy_MC_ensemble[0, :tidx+1],
                    color='tab:blue', lw=1.2, ls='-', label='Thermalized')

        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('Time')

        if col == 0:
            ax.set_ylabel('Total kinetic energy')
            ax.legend(frameon=False, fontsize=8)

    fig.text(0.5, 0.03,
             'Energy evolution from different models (log scale)',
             ha='center', fontsize=11)

    plt.tight_layout(rect=[0.03, 0.06, 0.98, 0.93])

    # -------- save --------
    if save_path is not None:
        base = f'comparative_grid_3D_{title_suffix.replace(" ", "_")}'
        pdf_path = os.path.join(save_path, base + '.pdf')
        png_path = os.path.join(save_path, base + '.png')
        fig.savefig(pdf_path, dpi=300, bbox_inches='tight')
        fig.savefig(png_path, dpi=300, bbox_inches='tight')
        print(f"[INFO] Saved: {pdf_path}")
        print(f"[INFO] Saved: {png_path}")

    return fig


def plot_triad_3d_snapshot(u,
                           time_idx,
                           dt,
                           title="Numerical model",
                           cmap="viridis",
                           sample_size=5000,
                           save_path=None):
    """
    u: np.ndarray, shape (NPATH, 3, Nt+1)
       Triad trajectories (can be u_all, u_pred_single, etc.)
    time_idx: int
       Index in time (0..Nt)
    dt: float
       Time step (only for labeling)
    """
    NPATH = u.shape[0]
    Nt = u.shape[2]

    time_idx = min(time_idx, Nt - 1)
    t_val = time_idx * dt

    # sample trajectories if too many
    if sample_size is not None and sample_size < NPATH:
        np.random.seed(0)
        idx = np.random.choice(NPATH, sample_size, replace=False)
        snapshot = u[idx, :, time_idx]
    else:
        snapshot = u[:, :, time_idx]

    x = snapshot[:, 0]
    y = snapshot[:, 1]
    z = snapshot[:, 2]

    # color by radius in state space (like "magnitude")
    r = np.sqrt(x**2 + y**2 + z**2)

    # global bounds to make a nice box
    pad = 0.1 * (np.max(snapshot) - np.min(snapshot) + 1e-8)
    xmin, xmax = x.min() - pad, x.max() + pad
    ymin, ymax = y.min() - pad, y.max() + pad
    zmin, zmax = z.min() - pad, z.max() + pad

    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(111, projection="3d")

    sc = ax.scatter(x, y, z, c=r, s=2, alpha=0.25, cmap=cmap)

    ax.set_xlim([xmin, xmax])
    ax.set_ylim([ymin, ymax])
    ax.set_zlim([zmin, zmax])

    ax.set_xlabel(r"$u_1$")
    ax.set_ylabel(r"$u_2$")
    ax.set_zlabel(r"$u_3$")

    ax.set_title(f"{title}\n t = {t_val:.2f}, step = {time_idx}")

    # make it look more "DNS box"-like
    ax.view_init(elev=20, azim=-60)
    fig.colorbar(sc, ax=ax, shrink=0.6, label=r"$|\mathbf{u}|$")

    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[INFO] Saved 3D snapshot to {save_path}")

    return fig


def plot_triad_3d_time_grid_matplotlib_cloud_3x3_times(
    u_gt: np.ndarray,
    u_ind: np.ndarray,
    u_dep=None,
    dt: float = 0.01,
    time_points: list | None = None,
    save_path: str | None = None,
    grid_rows: int = 2,
    grid_cols: int = 3,
    elev: float = 20,
    azim: float = -60,
    opacity: float = 0.55,
    point_size: float = 6.0,
    cmap: str = "turbo",
    sample_size: int = 15000,
):
    """
    Matplotlib-based 3D scatter "cloud" renderer (no mesh, no 3D grid/panes).

    Layout: grid_rows x grid_cols (e.g. 2x3 for 6 panels, 1x3 for 3 panels).
    Default time_points: [0, 4, 8, 12, 16, 20].

    u_* shape: (NPATH, 3, Nt+1)
    """
    if time_points is None:
        time_points = [0, 4, 8, 12, 16, 20]

    # Ensure Matplotlib is only imported if we actually call this function.
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    # Use consistent samples across all panels/datasets.
    NPATH = u_gt.shape[0]
    sample_size = min(sample_size, NPATH)
    np.random.seed(0)
    sample_idx = np.random.choice(NPATH, sample_size, replace=False)

    Nt_gt = u_gt.shape[2]
    max_idx_gt = Nt_gt - 1
    time_indices = [min(int(round(t / dt)), max_idx_gt) for t in time_points]
    time_values = [idx * dt for idx in time_indices]

    # Global bounds computed from GT at requested times (consistent look).
    states = []
    for tidx in time_indices:
        snap = u_gt[sample_idx, :, tidx]  # (sample, 3)
        states.append(snap)
    all_states = np.concatenate(states, axis=0)
    u1_min, u1_max = np.percentile(all_states[:, 0], [1, 99])
    u2_min, u2_max = np.percentile(all_states[:, 1], [1, 99])
    u3_min, u3_max = np.percentile(all_states[:, 2], [1, 99])

    n_rows, n_cols = int(grid_rows), int(grid_cols)
    fig = plt.figure(figsize=(4.0 * n_cols, 3.7 * n_rows))

    n_panels = min(len(time_indices), n_rows * n_cols)
    for panel_idx in range(n_panels):
        ax = fig.add_subplot(n_rows, n_cols, panel_idx + 1, projection="3d")
        ax.set_facecolor("white")
        ax.grid(False)

        tidx = time_indices[panel_idx]
        t_val = time_values[panel_idx]

        points_list = [u_gt[sample_idx, :, tidx], u_ind[sample_idx, :, tidx]]
        if u_dep is not None and tidx < u_dep.shape[2]:
            points_list.append(u_dep[sample_idx, :, tidx])

        points_xyz = np.concatenate(points_list, axis=0)  # (k*sample, 3)
        x = points_xyz[:, 0]
        y = points_xyz[:, 1]
        z = points_xyz[:, 2]
        r = np.sqrt(x**2 + y**2 + z**2)

        ax.scatter(
            x,
            y,
            z,
            c=r,
            cmap=cmap,
            s=point_size,
            alpha=opacity,
            linewidths=0,
            marker="o",
        )

        ax.set_xlim([u1_min, u1_max])
        ax.set_ylim([u2_min, u2_max])
        ax.set_zlim([u3_min, u3_max])

        ax.view_init(elev=elev, azim=azim)

        # Remove any 3D "grid/box" look.
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_zlabel("")
        ax.set_title(f"t={t_val:g}", fontsize=18, pad=6)

        # Hide panes/borders if available in this Matplotlib version.
        try:
            ax.xaxis.pane.set_visible(False)
            ax.yaxis.pane.set_visible(False)
            ax.zaxis.pane.set_visible(False)
        except Exception:
            pass
        ax.xaxis.line.set_alpha(0)
        ax.yaxis.line.set_alpha(0)
        ax.zaxis.line.set_alpha(0)

    # If time_points < 6, hide remaining axes in the 2x3 grid.
    for panel_idx in range(n_panels, n_rows * n_cols):
        ax = fig.add_subplot(n_rows, n_cols, panel_idx + 1, projection="3d")
        ax.set_axis_off()

    if save_path:
        # If the user wants a "image then pdf" workflow, write both PNG and PDF.
        # Matplotlib can render directly to either, but we explicitly produce a PNG too.
        save_kwargs = dict(dpi=300, bbox_inches="tight")
        if save_path.lower().endswith(".pdf"):
            png_path = save_path[:-4] + ".png"
            fig.savefig(png_path, **save_kwargs)
            print(f"[INFO] Saved Matplotlib 3x3 3D cloud grid to: {png_path}")

        fig.savefig(save_path, **save_kwargs)
        print(f"[INFO] Saved Matplotlib 3x3 3D cloud grid to: {save_path}")

    plt.close(fig)
    return None


def plot_triad_3d_grid(u_all, u_pred_single, u_pred_ensemble,
                       Time_record, dt,
                       save_path=None,
                       title_suffix="triad_3D"):
    """
    3x6 grid:
      rows: Numerical / Emulator / Thermalized
      cols: t = 0, 1, 5, 7, 10, 20 (or max available)
    """
    import matplotlib as mpl
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    mpl.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 8,
        "legend.fontsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "figure.dpi": 150,
    })

    Nt = Time_record.shape[0]
    total_steps = Nt
    target_times = [0.0, 1.0, 5.0, 7.0, 10.0, min(20.0, (total_steps - 1) * dt)]

    time_indices = []
    time_values = []
    for t in target_times:
        idx = min(int(round(t / dt)), total_steps - 1)
        time_indices.append(idx)
        time_values.append(idx * dt)

    # global ranges over all models & times
    all_states = np.concatenate([
        u_all.reshape(-1, 3),
        u_pred_single.reshape(-1, 3),
        u_pred_ensemble.reshape(-1, 3)
    ], axis=0)
    u1_min, u1_max = np.percentile(all_states[:, 0], [1, 99])
    u2_min, u2_max = np.percentile(all_states[:, 1], [1, 99])
    u3_min, u3_max = np.percentile(all_states[:, 2], [1, 99])

    fig = plt.figure(figsize=(16, 8))
    fig.suptitle(f"Triad phase-space clouds – {title_suffix}",
                 fontsize=14, fontweight="bold")

    row_labels = ['Numerical model', 'Emulator', 'Thermalized']
    data_sets = [u_all, u_pred_single, u_pred_ensemble]

    np.random.seed(0)
    NPATH = u_all.shape[0]
    sample_size = min(2500, NPATH)
    sample_idx = np.random.choice(NPATH, sample_size, replace=False)

    for row in range(3):
        U = data_sets[row]
        for col in range(6):
            tidx = time_indices[col]
            t_val = time_values[col]

            snapshot = U[sample_idx, :, tidx]
            x = snapshot[:, 0]
            y = snapshot[:, 1]
            z = snapshot[:, 2]

            r = np.sqrt(x**2 + y**2 + z**2)

            ax_idx = row * 6 + col + 1
            ax = fig.add_subplot(3, 6, ax_idx, projection="3d")
            sc = ax.scatter(x, y, z, c=r, s=2, alpha=0.25, cmap="viridis")

            ax.set_xlim([u1_min, u1_max])
            ax.set_ylim([u2_min, u2_max])
            ax.set_zlim([u3_min, u3_max])

            if col == 0:
                ax.set_xlabel(r"$u_1$")
                ax.set_ylabel(r"$u_2$")
                ax.set_zlabel(r"$u_3$")
                ax.text2D(-0.22, 0.5, row_labels[row],
                          transform=ax.transAxes,
                          fontsize=10, fontweight="bold",
                          rotation=90, va="center", ha="right")
            else:
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_zticks([])

            if row == 0:
                ax.set_title(f"t={t_val:.1f}s\nstep={tidx}",
                             fontsize=8, pad=2)

            ax.view_init(elev=20, azim=-60)

    plt.tight_layout(rect=[0.03, 0.03, 0.97, 0.93])

    if save_path is not None:
        base = f"triad_3D_grid_{title_suffix.replace(' ', '_')}"
        pdf_path = os.path.join(save_path, base + ".pdf")
        png_path = os.path.join(save_path, base + ".png")
        fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        print(f"[INFO] Saved: {pdf_path}")
        print(f"[INFO] Saved: {png_path}")

    return fig


def plot_state_projections_3x3(
    u_all: np.ndarray,
    dt: float,
    times=(5, 10, 20),
    save_path: str = None,
    bins: int = 70,
    levels: int = 12,
    cmap: str = "jet",
    fs: int = 28,
):
    """
    Plot 3x3 projection panel of triad states:
    columns = (u1,u2), (u2,u3), (u1,u3), rows = selected times.
    """
    if u_all.ndim != 3 or u_all.shape[1] != 3:
        raise ValueError(f"u_all must have shape (N,3,T); got {u_all.shape}")

    idxs = [int(round(float(t) / float(dt))) for t in times]
    nt = u_all.shape[2]
    if any(i < 0 or i >= nt for i in idxs):
        raise ValueError(f"Times {list(times)} map outside available index range [0, {nt-1}]")

    pairs = [(0, 1), (1, 2), (0, 2)]
    pair_labels = [("u1", "u2"), ("u2", "u3"), ("u1", "u3")]
    proj_titles = ["u1-u2 projection", "u2-u3 projection", "u1-u3 projection"]

    fig, axes = plt.subplots(3, 3, figsize=(16, 15))
    mappable = None
    for r, (t, idx) in enumerate(zip(times, idxs)):
        state = u_all[:, :, idx]
        for c, (a, b) in enumerate(pairs):
            ax = axes[r, c]
            x = state[:, a]
            y = state[:, b]
            H, xedges, yedges = np.histogram2d(x, y, bins=int(bins), density=True)
            xc = 0.5 * (xedges[:-1] + xedges[1:])
            yc = 0.5 * (yedges[:-1] + yedges[1:])
            Xc, Yc = np.meshgrid(xc, yc, indexing="xy")
            Hplot = H.T
            vmax = np.max(Hplot)
            if vmax > 0:
                level_vals = np.linspace(0.0, vmax, int(levels) + 1)[1:]
                cf = ax.contourf(Xc, Yc, Hplot, levels=level_vals, cmap=cmap)
                ax.contour(
                    Xc,
                    Yc,
                    Hplot,
                    levels=level_vals,
                    colors="black",
                    linewidths=0.9,
                    alpha=0.95,
                )
                mappable = cf
            if r == len(times) - 1:
                ax.set_xlabel(pair_labels[c][0], fontsize=fs)
            else:
                ax.set_xlabel("")
            if c == 0:
                ax.set_ylabel("u2", fontsize=fs, labelpad=4)
                ax.yaxis.set_label_coords(-0.15, 0.5)
            else:
                ax.set_ylabel("")
            if r == 0:
                ax.set_title(proj_titles[c], fontsize=fs, pad=16)
            ax.grid(True, alpha=0.2)
            ax.tick_params(axis="both", labelsize=max(fs - 6, 12))

    if mappable is not None:
        fig.subplots_adjust(left=0.20, right=0.88, top=0.94, bottom=0.08, wspace=0.42, hspace=0.48)
        row_y = [0.81, 0.50, 0.19]
        for yy, t in zip(row_y, times):
            fig.text(0.05, yy, f"t={t}", fontsize=fs, va="center", ha="left")
        cax = fig.add_axes([0.90, 0.14, 0.02, 0.72])
        cbar = fig.colorbar(mappable, cax=cax)
        cbar.set_label("Probability density", fontsize=fs)
        cbar.ax.tick_params(labelsize=max(fs - 8, 12))
    else:
        fig.subplots_adjust(left=0.20, right=0.95, top=0.94, bottom=0.08, wspace=0.42, hspace=0.48)
        row_y = [0.81, 0.50, 0.19]
        for yy, t in zip(row_y, times):
            fig.text(0.05, yy, f"t={t}", fontsize=fs, va="center", ha="left")
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return save_path
    return fig


def plot_discussion_first_moments_5x6(
    regime_series: list,
    save_path: str,
    *,
    fs: int = 28,
):
    """
    N×6 grid: rows = regimes; cols 0–2 = ⟨u1⟩,⟨u2⟩,⟨u3⟩; cols 3–5 =
    :math:`\\log_{10}(|\\langle u_i\\rangle_{\\mathrm{pred}}-\\langle u_i\\rangle_{\\mathrm{GT}}|)`
    for FEX-TFDM / FEX-SRAN / FEX-VAE (dashed, same colors as means).

    Legend uses phantom :class:`~matplotlib.lines.Line2D` handles (same pattern as
    :func:`plot_discussion_cov_moments_grid`) so entries render inside a framed box.

    Each ``regime_series`` item: ``row_label``, ``rollout`` with ``Time_ind``,
    ``mean_gt``, ``mean_pred_tfdm``, ``mean_pred_sran``, ``mean_pred_vae``.

    Regime and log y-axis titles use ``fs - 10`` (min 12) so long names overlap less.
    """
    from matplotlib.lines import Line2D

    n_rows = len(regime_series)
    if n_rows == 0:
        raise ValueError("regime_series is empty.")

    ncols = 6
    fig_w = 26.0
    fig_h = max(4.0, 3.0 * n_rows)
    fig, axes = plt.subplots(n_rows, ncols, figsize=(fig_w, fig_h), sharex="col")
    if n_rows == 1:
        axes = np.asarray([axes])

    gt_color = "black"
    tfdm_color = "#ff7f0e"
    sran_color = "#e377c2"
    vae_color = "#2ca02c"
    eps = 1e-16
    last_row = n_rows - 1
    fs_yaxis_label = max(12, fs - 10)
    feedback_prefix = "Feedback-" if regime_series and regime_series[0]["rollout"].get("feedback") else ""
    label_tfdm = f"{feedback_prefix}FEX-TFDM"
    label_sran = f"{feedback_prefix}FEX-SRAN"
    label_vae = f"{feedback_prefix}FEX-VAE"

    mean_titles = [
        r"$\langle u_1\rangle$",
        r"$\langle u_2\rangle$",
        r"$\langle u_3\rangle$",
    ]
    # Matplotlib mathtext has no \\bigl/\\bigr; use \\left| \\right| instead.
    log_titles = [
        r"$\log_{10}\left|\langle u_1\rangle_{\mathrm{pred}}-\langle u_1\rangle_{\mathrm{GT}}\right|$",
        r"$\log_{10}\left|\langle u_2\rangle_{\mathrm{pred}}-\langle u_2\rangle_{\mathrm{GT}}\right|$",
        r"$\log_{10}\left|\langle u_3\rangle_{\mathrm{pred}}-\langle u_3\rangle_{\mathrm{GT}}\right|$",
    ]
    log_ylabel = r"$\log_{10}|\,\mathrm{error}\,|$"

    def _finite_mask(y):
        y = np.asarray(y, dtype=float)
        m = np.isfinite(y)
        return m if np.any(m) else np.ones_like(y, dtype=bool)

    for r, item in enumerate(regime_series):
        row_label = item["row_label"]
        out = item["rollout"]
        t = np.asarray(out["Time_ind"], dtype=float).ravel()
        mean_gt = np.asarray(out["mean_gt"], dtype=float)
        mean_tfdm = np.asarray(out["mean_pred_tfdm"], dtype=float)
        mean_sran = np.asarray(
            out.get("mean_pred_sran", mean_tfdm), dtype=float
        )
        mean_vae = np.asarray(out.get("mean_pred_vae", mean_tfdm), dtype=float)
        gauss, _gauss_label, gauss_color, gauss_ls = _matched_gaussian(out)

        for c in range(3):
            ax = axes[r, c]
            mg = mean_gt[c]
            mask = _finite_mask(mg)
            ax.plot(
                t[mask],
                mg[mask],
                "-",
                color=gt_color,
                linewidth=2.2,
            )
            for series, color in (
                (mean_tfdm[c], tfdm_color),
                (mean_sran[c], sran_color),
                (mean_vae[c], vae_color),
            ):
                m2 = _finite_mask(series)
                ax.plot(t[m2], series[m2], "--", color=color, linewidth=2.0)
            if gauss is not None:
                ax.plot(np.asarray(gauss['Time_ind'], dtype=float).ravel(),
                        np.asarray(gauss['mean'][c], dtype=float),
                        gauss_ls, color=gauss_color, linewidth=1.7, zorder=3)
            _shade_training_domain(ax)

            if c == 0:
                ax.set_ylabel(row_label, fontsize=fs_yaxis_label, labelpad=6)
            if r == 0:
                ax.set_title(mean_titles[c], fontsize=fs)
            ax.tick_params(axis="both", labelsize=fs - 2)
            ax.grid(True, alpha=0.25)

        for j in range(3):
            ax = axes[r, 3 + j]
            mg = np.asarray(mean_gt[j], dtype=float)
            for series, color in (
                (mean_tfdm[j], tfdm_color),
                (mean_sran[j], sran_color),
                (mean_vae[j], vae_color),
            ):
                pred = np.asarray(series, dtype=float)
                err = np.abs(pred - mg) + eps
                log_e = np.log10(err)
                # Include t=t[0] (initial state); align x so time starts at first sample (usually 0).
                m3 = np.isfinite(t) & np.isfinite(log_e)
                if not np.any(m3):
                    m3 = np.ones_like(log_e, dtype=bool)
                ax.plot(t[m3], log_e[m3], "--", color=color, linewidth=2.0)
            if gauss is not None:
                gx = np.asarray(gauss['Time_ind'], dtype=float).ravel()
                gy = np.asarray(gauss['mean'][j], dtype=float)
                gerr = np.log10(np.abs(gy - np.asarray(mean_gt[j], dtype=float)[:len(gx)]) + eps)
                ax.plot(gx, gerr, gauss_ls, color=gauss_color, linewidth=1.7, zorder=3)
            _shade_training_domain(ax)

            if t.size:
                ax.set_xlim(left=float(t[0]), right=float(t[-1]))
            ax.set_ylim(-6.0, 0.0)

            if r == 0:
                ax.set_title(log_titles[j], fontsize=max(10, fs - 4))
            if j == 0:
                ax.set_ylabel(log_ylabel, fontsize=fs_yaxis_label, labelpad=6)
            if r == last_row:
                ax.set_xlabel("Time", fontsize=fs)
            ax.tick_params(axis="both", labelsize=fs - 2)
            ax.grid(True, alpha=0.25)

        for c in range(3):
            axes[r, c].set_xlabel("Time" if r == last_row else "", fontsize=fs)

    handles = [
        Line2D([0], [0], color=gt_color, lw=2.5, linestyle="-", label="Ground truth"),
        Line2D([0], [0], color=tfdm_color, lw=2.5, linestyle="--", label=label_tfdm),
        Line2D([0], [0], color=sran_color, lw=2.5, linestyle="--", label=label_sran),
        Line2D([0], [0], color=vae_color, lw=2.5, linestyle="--", label=label_vae),
    ]
    _g, _glabel, _gcolor, _gls = _matched_gaussian(regime_series[0]["rollout"])
    if _g is not None:
        handles.append(Line2D([0], [0], color=_gcolor, lw=2.5, linestyle=_gls, label=_glabel))
    handles.append(_training_domain_handle())
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        fontsize=fs,
        frameon=True,
        fancybox=True,
        edgecolor="0.35",
        facecolor="white",
        bbox_to_anchor=(0.5, 1.0),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.90])

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return save_path


# Backward-compatible alias
plot_discussion_first_moments_5x3 = plot_discussion_first_moments_5x6


def plot_discussion_energy_modes_5x6(
    regime_series: list,
    save_path: str,
    *,
    fs: int = 28,
    log_ylim: tuple | None = None,
):
    """
    N×6 grid: per-regime row; columns 0–2 = per-dimension stochastic energy (modes 1–3,
    not total); columns 3–5 = :math:`\\log_{10}(|E^{\\mathrm{pred}}-E^{\\mathrm{GT}}|)` for
    each mode (FEX-TFDM / FEX-SRAN / FEX-VAE dashed).

    Row / log y-axis titles are vertical (default rotation) with a smaller font than ``fs``
    to reduce overlap. Log panels omit :math:`t=0` (error starts from the first evolved step).
    If ``log_ylim`` is None, log-column y-limits are chosen automatically from the data.

    ``Energy_MC`` convention: index 0 total, 1–3 = :math:`\\frac12(\\langle u_i\\rangle^2+\\mathrm{var}(u_i))`.

    Each ``regime_series`` item: ``row_label``, ``rollout`` with ``Time_ind``,
    ``energy_gt``, ``energy_pred_tfdm``, ``energy_pred_sran``, ``energy_pred_vae``
    (each shape ``(4, n_times)``).
    """
    from matplotlib.lines import Line2D

    n_rows = len(regime_series)
    if n_rows == 0:
        raise ValueError("regime_series is empty.")

    ncols = 6
    fig_w = 30.0
    fig_h = max(4.0, 3.0 * n_rows)
    fig, axes = plt.subplots(n_rows, ncols, figsize=(fig_w, fig_h), sharex="col")
    if n_rows == 1:
        axes = np.asarray([axes])

    gt_color = "black"
    tfdm_color = "#ff7f0e"
    sran_color = "#e377c2"
    vae_color = "#2ca02c"
    eps = 1e-16
    last_row = n_rows - 1
    mode_idx = (1, 2, 3)
    feedback_prefix = "Feedback-" if regime_series and regime_series[0]["rollout"].get("feedback") else ""
    label_tfdm = f"{feedback_prefix}FEX-TFDM"
    label_sran = f"{feedback_prefix}FEX-SRAN"
    label_vae = f"{feedback_prefix}FEX-VAE"

    energy_titles = [
        r"Mode 1 ($u_1$)",
        r"Mode 2 ($u_2$)",
        r"Mode 3 ($u_3$)",
    ]
    log_titles = [
        r"$\log_{10}\left|E_1^{\mathrm{pred}}-E_1^{\mathrm{GT}}\right|$",
        r"$\log_{10}\left|E_2^{\mathrm{pred}}-E_2^{\mathrm{GT}}\right|$",
        r"$\log_{10}\left|E_3^{\mathrm{pred}}-E_3^{\mathrm{GT}}\right|$",
    ]
    log_ylabel = r"$\log_{10}|\,\mathrm{error}\,|$"
    fs_yaxis_label = max(12, fs - 10)

    def _finite_mask(y):
        y = np.asarray(y, dtype=float)
        m = np.isfinite(y)
        return m if np.any(m) else np.ones_like(y, dtype=bool)

    for r, item in enumerate(regime_series):
        row_label = item["row_label"]
        out = item["rollout"]
        t = np.asarray(out["Time_ind"], dtype=float).ravel()
        e_gt = np.asarray(out["energy_gt"], dtype=float)
        e_tfdm = np.asarray(out["energy_pred_tfdm"], dtype=float)
        e_sran = np.asarray(out.get("energy_pred_sran", e_tfdm), dtype=float)
        e_vae = np.asarray(out.get("energy_pred_vae", e_tfdm), dtype=float)
        gauss, _gauss_label, gauss_color, gauss_ls = _matched_gaussian(out)
        gauss_energy = None
        if gauss is not None:
            gmean = np.asarray(gauss['mean'], dtype=float)
            gcov = np.asarray(gauss['cov'], dtype=float)
            gauss_energy = 0.5 * (gmean ** 2 + np.stack([gcov[i, i] for i in range(3)]))

        for ci, k in enumerate(mode_idx):
            ax = axes[r, ci]
            mg = e_gt[k]
            mask = _finite_mask(mg)
            ax.plot(
                t[mask],
                mg[mask],
                "-",
                color=gt_color,
                linewidth=2.2,
            )
            for series, color in (
                (e_tfdm[k], tfdm_color),
                (e_sran[k], sran_color),
                (e_vae[k], vae_color),
            ):
                m2 = _finite_mask(series)
                ax.plot(t[m2], series[m2], "--", color=color, linewidth=2.0)
            if gauss_energy is not None:
                ax.plot(np.asarray(gauss['Time_ind'], dtype=float).ravel(),
                        gauss_energy[k - 1], gauss_ls, color=gauss_color, linewidth=1.7, zorder=3)
            _shade_training_domain(ax)

            if ci == 0:
                ax.set_ylabel(row_label, fontsize=fs_yaxis_label, labelpad=6)
            if r == 0:
                ax.set_title(energy_titles[ci], fontsize=fs)
            ax.tick_params(axis="both", labelsize=fs - 2)
            ax.grid(True, alpha=0.25)

        for j, k in enumerate(mode_idx):
            ax = axes[r, 3 + j]
            mg = np.asarray(e_gt[k], dtype=float)
            for series, color in (
                (e_tfdm[k], tfdm_color),
                (e_sran[k], sran_color),
                (e_vae[k], vae_color),
            ):
                pred = np.asarray(series, dtype=float)
                err = np.abs(pred - mg) + eps
                log_e = np.log10(err)
                if t.size > 1:
                    t_plot = t[1:]
                    log_e = log_e[1:]
                else:
                    t_plot = t
                m3 = np.isfinite(t_plot) & np.isfinite(log_e)
                if not np.any(m3):
                    m3 = np.ones_like(log_e, dtype=bool)
                ax.plot(t_plot[m3], log_e[m3], "--", color=color, linewidth=2.0)
            if gauss_energy is not None:
                gx = np.asarray(gauss['Time_ind'], dtype=float).ravel()
                gerr = np.log10(np.abs(gauss_energy[k - 1] - np.asarray(e_gt[k], dtype=float)[:len(gx)]) + eps)
                if gx.size > 1:
                    ax.plot(gx[1:], gerr[1:], gauss_ls, color=gauss_color, linewidth=1.7, zorder=3)
            _shade_training_domain(ax)

            if t.size > 1:
                ax.set_xlim(left=float(t[1]), right=float(t[-1]))
            elif t.size:
                ax.set_xlim(left=float(t[0]), right=float(t[-1]))
            if log_ylim is not None:
                ax.set_ylim(log_ylim[0], log_ylim[1])
            else:
                ax.relim(visible_only=True)
                ax.autoscale_view(scalex=False, scaley=True)

            if r == 0:
                ax.set_title(log_titles[j], fontsize=max(10, fs - 4))
            if j == 0:
                ax.set_ylabel(log_ylabel, fontsize=fs_yaxis_label, labelpad=6)
            if r == last_row:
                ax.set_xlabel("Time", fontsize=fs)
            ax.tick_params(axis="both", labelsize=fs - 2)
            ax.grid(True, alpha=0.25)

        for c in range(3):
            axes[r, c].set_xlabel("Time" if r == last_row else "", fontsize=fs)

    handles = [
        Line2D([0], [0], color=gt_color, lw=2.5, linestyle="-", label="Ground truth"),
        Line2D([0], [0], color=tfdm_color, lw=2.5, linestyle="--", label=label_tfdm),
        Line2D([0], [0], color=sran_color, lw=2.5, linestyle="--", label=label_sran),
        Line2D([0], [0], color=vae_color, lw=2.5, linestyle="--", label=label_vae),
    ]
    _g, _glabel, _gcolor, _gls = _matched_gaussian(regime_series[0]["rollout"])
    if _g is not None:
        handles.append(Line2D([0], [0], color=_gcolor, lw=2.5, linestyle=_gls, label=_glabel))
    handles.append(_training_domain_handle())
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        fontsize=fs,
        frameon=True,
        fancybox=True,
        edgecolor="0.35",
        facecolor="white",
        bbox_to_anchor=(0.5, 1.0),
    )

    plt.tight_layout(rect=[0.10, 0, 1, 0.93])

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    return save_path


def plot_state_projections_cases_3x9(
    case_data: dict,
    dt: float,
    times=(5, 10, 20),
    save_path: str = None,
    bins: int = 70,
    levels: int = 12,
    cmap: str = "jet",
    fs: int = 56,
):
    """
    Plot 3x9 projection panel:
    - rows: times (t=5, t=10, t=20)
    - columns grouped by case (Equipartition, Forward Cascade, Dual Cascade)
      each case has 3 projection columns: (u1,u2), (u2,u3), (u1,u3)
    """
    case_items = list(case_data.items())
    n_cases = len(case_items)
    if n_cases == 0:
        raise ValueError("case_data is empty.")

    # Enforce readable type at fs=42; restore rcParams after so other plots are unaffected.
    tick_fs = max(int(fs) - 4, 24)
    _rc_keys = (
        "font.size",
        "axes.labelsize",
        "axes.titlesize",
        "xtick.labelsize",
        "ytick.labelsize",
    )
    _rc_old = {k: mpl.rcParams[k] for k in _rc_keys}
    try:
        mpl.rcParams.update(
            {
                "font.size": fs,
                "axes.labelsize": fs,
                "axes.titlesize": fs,
                "xtick.labelsize": tick_fs,
                "ytick.labelsize": tick_fs,
            }
        )

        pairs = [(0, 1), (1, 2), (0, 2)]
        pair_labels = [("u1", "u2"), ("u2", "u3"), ("u1", "u3")]
        proj_titles = ["u1-u2", "u2-u3", "u1-u3"]

        # First pass: compute panel histograms.
        hist_data = {}
        for ci, (_, u_all) in enumerate(case_items):
            if u_all.ndim != 3 or u_all.shape[1] != 3:
                raise ValueError(f"u_all for case index {ci} must have shape (N,3,T); got {u_all.shape}")
            idxs = [int(round(float(t) / float(dt))) for t in times]
            nt = u_all.shape[2]
            if any(i < 0 or i >= nt for i in idxs):
                raise ValueError(f"Times {list(times)} map outside available index range [0, {nt-1}]")

            for r, idx in enumerate(idxs):
                state = u_all[:, :, idx]
                for pidx, (a, b) in enumerate(pairs):
                    x = state[:, a]
                    y = state[:, b]
                    H, xedges, yedges = np.histogram2d(x, y, bins=int(bins), density=True)
                    xc = 0.5 * (xedges[:-1] + xedges[1:])
                    yc = 0.5 * (yedges[:-1] + yedges[1:])
                    Xc, Yc = np.meshgrid(xc, yc, indexing="xy")
                    Hplot = H.T
                    hist_data[(r, ci, pidx)] = (Xc, Yc, Hplot)

        fig, axes = plt.subplots(len(times), n_cases * 3, figsize=(68, 22))
        mappable = None
        level_vals = np.linspace(0.0, 1.0, int(levels) + 1)[1:]

        for r, t in enumerate(times):
            for ci, (case_name, _) in enumerate(case_items):
                for pidx, (a, b) in enumerate(pairs):
                    c = ci * 3 + pidx
                    ax = axes[r, c]
                    Xc, Yc, Hplot = hist_data[(r, ci, pidx)]

                    panel_max = float(np.max(Hplot))
                    if panel_max > 0:
                        Hnorm = Hplot / panel_max
                        cf = ax.contourf(Xc, Yc, Hnorm, levels=level_vals, cmap=cmap)
                        ax.contour(Xc, Yc, Hnorm, levels=level_vals, colors="black", linewidths=0.8, alpha=0.95)
                        mappable = cf

                    # Horizontal axis = first component, vertical = second (e.g. u1–u2 → x=u1, y=u2).
                    xname, yname = pair_labels[pidx][0], pair_labels[pidx][1]
                    if r == len(times) - 1:
                        ax.set_xlabel(xname, fontsize=fs, labelpad=16)
                    else:
                        ax.set_xlabel("")
                        ax.set_xticklabels([])
                    # Y label: extra padding + shift left so it does not overlap tick numerals.
                    ax.set_ylabel(yname, fontsize=fs, labelpad=24)
                    # Keep Forward/Dual case y-labels farther left.
                    if ci >= 1:
                        # Shift Forward/Cascade and Dual/Cascade y labels further left.
                        ax.yaxis.set_label_coords(-0.33, 0.5)
                    else:
                        # Periodic cascade: move slightly left.
                        ax.yaxis.set_label_coords(-0.23, 0.5)

                    if r == 0:
                        ax.set_title(proj_titles[pidx], fontsize=fs, pad=22)

                    ax.grid(True, alpha=0.2)
                    ax.tick_params(axis="both", labelsize=tick_fs, pad=8)

        # Layout: extra left margin for y labels shifted left at fs≈42.
        fig.subplots_adjust(left=0.16, right=0.86, top=0.90, bottom=0.14, wspace=0.58, hspace=0.65)

        # Row labels on the left.
        row_y = [0.80, 0.50, 0.20]
        for yy, t in zip(row_y, times):
            fig.text(0.09, yy, f"t={t}", fontsize=fs, va="center", ha="left")

        # Case labels centered above each 3-column block.
        for ci, (case_name, _) in enumerate(case_items):
            x_center = 0.10 + (ci * 3 + 1.5) * (0.78 / (n_cases * 3))
            fig.text(x_center, 0.965, case_name, fontsize=fs, ha="center", va="center")

        if mappable is not None:
            cax = fig.add_axes([0.90, 0.17, 0.012, 0.66])
            cbar = fig.colorbar(mappable, cax=cax)
            cbar.set_label("Normalized density (per panel)", fontsize=fs)
            cbar.ax.tick_params(labelsize=tick_fs)

        if save_path is not None:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.35)
            plt.close(fig)
            return save_path
        return fig
    finally:
        for k, v in _rc_old.items():
            mpl.rcParams[k] = v


def plot_state_projections_cases_3x9_scatter(
    case_data: dict,
    dt: float,
    times=(5, 10, 20),
    save_path: str = None,
    fs: int = 56,
    max_points: int = 8000,
    point_size: float = 1.25,
    alpha: float = 0.4,
    seed: int = 0,
    color: str = "#2171B5",
    equal_aspect: bool = False,
    case_title_x_shift: float = 0.0,
):
    """
    Same panel layout as :func:`plot_state_projections_cases_3x9`, but draw **scatter**
    samples (no 2D histogram / normalized contours). Works for any number of cases
    (e.g. three regimes or two for periodic/random).

    Projections use ``(x, y) = (u_a, u_b)`` with pairs (u1,u2), (u2,u3), (u1,u3) — so
    the u2–u3 column is **x = u2**, **y = u3** (same as the contour version).

    For each panel, if the path count exceeds ``max_points``, indices are subsampled
    with a fixed RNG seed for reproducibility.

    By default ``equal_aspect=False`` so axes follow the data range (typical for scatter
    figures). Set ``equal_aspect=True`` for 1:1 scale on x and y (can compress clouds
    when horizontal and vertical spreads differ a lot).
    """
    case_items = list(case_data.items())
    n_cases = len(case_items)
    if n_cases == 0:
        raise ValueError("case_data is empty.")

    tick_fs = max(int(fs) - 4, 24)
    _rc_keys = (
        "font.size",
        "axes.labelsize",
        "axes.titlesize",
        "xtick.labelsize",
        "ytick.labelsize",
    )
    _rc_old = {k: mpl.rcParams[k] for k in _rc_keys}
    rng = np.random.default_rng(seed)

    try:
        mpl.rcParams.update(
            {
                "font.size": fs,
                "axes.labelsize": fs,
                "axes.titlesize": fs,
                "xtick.labelsize": tick_fs,
                "ytick.labelsize": tick_fs,
            }
        )

        pairs = [(0, 1), (1, 2), (0, 2)]
        pair_labels = [("u1", "u2"), ("u2", "u3"), ("u1", "u3")]
        proj_titles = ["u1-u2", "u2-u3", "u1-u3"]

        idxs = [int(round(float(t) / float(dt))) for t in times]
        for ci, (_, u_all) in enumerate(case_items):
            if u_all.ndim != 3 or u_all.shape[1] != 3:
                raise ValueError(
                    f"u_all for case index {ci} must have shape (N,3,T); got {u_all.shape}"
                )
            nt = u_all.shape[2]
            if any(i < 0 or i >= nt for i in idxs):
                raise ValueError(
                    f"Times {list(times)} map outside available index range [0, {nt-1}]"
                )

        fig, axes = plt.subplots(len(times), n_cases * 3, figsize=(68, 22))

        for r, t in enumerate(times):
            idx = idxs[r]
            for ci, (_, u_all) in enumerate(case_items):
                state = u_all[:, :, idx]
                n_paths = state.shape[0]
                sub = (
                    np.arange(n_paths)
                    if n_paths <= max_points
                    else rng.choice(n_paths, size=max_points, replace=False)
                )
                for pidx, (a, b) in enumerate(pairs):
                    c = ci * 3 + pidx
                    ax = axes[r, c]
                    x = state[sub, a]
                    y = state[sub, b]
                    ax.scatter(
                        x,
                        y,
                        c=color,
                        s=point_size,
                        alpha=alpha,
                        linewidths=0,
                        rasterized=True,
                    )

                    xname, yname = pair_labels[pidx][0], pair_labels[pidx][1]
                    if r == len(times) - 1:
                        ax.set_xlabel(xname, fontsize=fs, labelpad=16)
                    else:
                        ax.set_xlabel("")
                        ax.set_xticklabels([])
                    ax.set_ylabel(yname, fontsize=fs, labelpad=24)
                    if ci >= 1:
                        ax.yaxis.set_label_coords(-0.33, 0.5)
                    else:
                        ax.yaxis.set_label_coords(-0.23, 0.5)

                    if r == 0:
                        ax.set_title(proj_titles[pidx], fontsize=fs, pad=22)

                    ax.grid(True, alpha=0.2)
                    ax.tick_params(axis="both", labelsize=tick_fs, pad=8)
                    if equal_aspect:
                        ax.set_aspect("equal", adjustable="datalim")
                    else:
                        ax.set_aspect("auto")

        fig.subplots_adjust(left=0.16, right=0.95, top=0.90, bottom=0.14, wspace=0.58, hspace=0.65)

        row_y = [0.80, 0.50, 0.20]
        for yy, t in zip(row_y, times):
            fig.text(0.09, yy, f"t={t}", fontsize=fs, va="center", ha="left")

        for ci, (case_name, _) in enumerate(case_items):
            x_center = 0.10 + (ci * 3 + 1.5) * (0.78 / (n_cases * 3)) + float(case_title_x_shift)
            fig.text(x_center, 0.965, case_name, fontsize=fs, ha="center", va="center")

        if save_path is not None:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.35)
            plt.close(fig)
            return save_path
        return fig
    finally:
        for k, v in _rc_old.items():
            mpl.rcParams[k] = v


def plot_state_projections_cases_4x9_scatter_and_gt_density(
    case_data: dict,
    dt: float,
    time: float = 20.0,
    save_path: str = None,
    fs: int = 40,
    max_points: int = 8000,
    point_size: float = 1.25,
    alpha: float = 0.45,
    seed: int = 0,
    case_title_x_shift: float = 0.0,
    panel_margin: float = 0.10,
    save_pad_inches: float = 0.45,
    row_label_pad: float = 0.0012,
    cell_side_inches: float = 5.0,
    wspace: float = 0.56,
    hspace: float = 0.50,
    gt_u23_xticks_forward_dual: tuple | None = (-2.0, 0.0, 2.0),
    forward_cascade_yticks: tuple | None = (-2.0, 0.0, 2.0),
    dual_cascade_yticks: tuple | None = (-2.0, 0.0, 2.0),
    case_title_x_shift_forward_dual_extra: float = 0.028,
    random_cascade_case_name: str = "Random cascade",
    random_cascade_yticks: tuple | None = None,
    periodic_cascade_case_name: str = "Periodic cascade",
    periodic_cascade_yticks: tuple | None = None,
    xaxis_maxn_bins: int | None = None,
    xaxis_numticks: int | None = None,
    feedback_models: bool = False,
):
    """
    4×(3·N) panels: **N** cases × three projection pairs (u1–u2, u2–u3, u1–u3):
    row 0 — FEX-TFDM (orange scatter);
    row 1 — FEX-SRAN (pink scatter);
    row 2 — FEX-VAE (green scatter);
    row 3 — ground truth (black scatter).

    Each subplot is square (``Axes.set_box_aspect(1)``). Figure size is
    ``(cell_side_inches * (3·N), cell_side_inches * 4)`` (e.g. N=3 → 4×9, N=5 → 4×15).
    Row method labels sit just left of each first-column axes (``row_label_pad``).

    ``case_data`` maps case display name → dict with keys
    ``"gt"``, ``"tfdm"``, ``"sran"``, ``"vae"`` → arrays ``(N, 3, T)``.

    On the **Ground truth** row only, for **Forward Cascade** and **Dual Cascade**,
    the **u2–u3** column (x = u2) gets x-axis ticks ``gt_u23_xticks_forward_dual``
    (default ``-2, 0, 2``); all other panels keep matplotlib defaults unless below applies.

    For **Forward Cascade** / **Dual Cascade**, every subplot in that block uses y-axis
    ticks ``forward_cascade_yticks`` / ``dual_cascade_yticks`` (default ``-2, 0, 2`` each).
    Set either to ``None`` for automatic y ticks in that block.

    Column titles for Forward and Dual are shifted right by ``case_title_x_shift_forward_dual_extra``
    (figure coordinates), in addition to ``case_title_x_shift``.

    If ``random_cascade_yticks`` is set, every subplot in the ``random_cascade_case_name``
    block gets those y-ticks. If ``periodic_cascade_yticks`` is set, every subplot in the
    ``periodic_cascade_case_name`` block gets those y-ticks (e.g. ``-5``). Do **not** force
    the same x-ticks on every panel; x positions use matplotlib defaults unless other
    options above fix ticks. All subplots use a tick **formatter** so ``0.0`` displays as
    ``0`` on both x and y (e.g. ``-2.5, 0, 2.5``).

    If ``xaxis_numticks`` is set (e.g. ``3``), for each **column** the **Ground truth**
    row (bottom row of scatter) alone defines **x**: its limits are read, widened with
    ``_expand_axis_limits_nice``, then that ``xlim`` and a ``LinearLocator`` with
    ``numticks`` are copied to **every** row in that column so all methods share the same
    **x** scale as GT for that projection. If GT’s ``xlim`` is non-finite or degenerate,
    **x** is autoscaled on that axis first. Overrides GT u2–u3
    ``gt_u23_xticks_forward_dual`` when set.

    If ``xaxis_maxn_bins`` is set (e.g. ``6``) and ``xaxis_numticks`` is ``None``, every
    subplot gets ``MaxNLocator(nbins=...)`` on **x**, except panels where GT row +
    Forward/Dual u2–u3 fixed ``gt_u23_xticks_forward_dual`` already set ticks.

    Forward / Dual Cascade: large ``labelpad``, ``label_coords`` shifted left (more
    negative x in axes coords), and ``ytick`` pad so rotated u2/u3 labels sit clear of
    tick numbers; default ``wspace``/``hspace`` add subplot gutters.

    ``wspace`` / ``hspace`` add gutter between subplots; ``set_box_aspect(1)`` still
    forces square axes afterward.
    """
    case_items = list(case_data.items())
    n_cases = len(case_items)
    if n_cases == 0:
        raise ValueError("case_data is empty.")
    required = ("gt", "tfdm", "sran", "vae")
    for name, bundle in case_items:
        for k in required:
            if k not in bundle:
                raise KeyError(f"case {name!r} missing key {k!r}")

    tick_fs = max(int(fs) - 2, 12)
    _rc_keys = (
        "font.size",
        "axes.labelsize",
        "axes.titlesize",
        "xtick.labelsize",
        "ytick.labelsize",
    )
    _rc_old = {k: mpl.rcParams[k] for k in _rc_keys}
    rng = np.random.default_rng(seed)

    color_tfdm = "#ff7f0e"
    color_sran = "#e377c2"
    color_vae = "#2ca02c"
    color_gt = "black"
    row_colors = (color_tfdm, color_sran, color_vae, color_gt)
    method_prefix = "Feedback-" if feedback_models else ""
    row_method_labels = (
        f"{method_prefix}FEX-TFDM",
        f"{method_prefix}FEX-SRAN",
        f"{method_prefix}FEX-VAE",
        "Ground truth",
    )

    pairs = [(0, 1), (1, 2), (0, 2)]
    pair_labels = [("u1", "u2"), ("u2", "u3"), ("u1", "u3")]
    proj_titles = ["u1-u2", "u2-u3", "u1-u3"]

    idx = int(round(float(time) / float(dt)))
    for _, bundle in case_items:
        for k in required:
            u = bundle[k]
            if u.ndim != 3 or u.shape[1] != 3:
                raise ValueError(
                    f"bundle[{k!r}] must have shape (N,3,T); got {u.shape}"
                )
            nt = u.shape[2]
            if idx < 0 or idx >= nt:
                raise ValueError(
                    f"time={time} → index {idx} outside [0, {nt - 1}]"
                )

    n_rows = 4
    try:
        mpl.rcParams.update(
            {
                "font.size": fs,
                "axes.labelsize": fs,
                "axes.titlesize": fs,
                "xtick.labelsize": tick_fs,
                "ytick.labelsize": tick_fs,
            }
        )

        ncols = n_cases * 3
        cell = float(cell_side_inches)
        fig_w = cell * float(ncols)
        fig_h = cell * float(n_rows)
        fig, axes = plt.subplots(n_rows, ncols, figsize=(fig_w, fig_h))
        fig.patch.set_facecolor("white")

        key_for_row = ("tfdm", "sran", "vae", "gt")
        fmt_tick_zero_plain = FuncFormatter(_format_tick_zero_not_point_zero)
        for r in range(n_rows):
            for ci, (case_name, bundle) in enumerate(case_items):
                u_src = bundle[key_for_row[r]]
                state = u_src[:, :, idx]
                n_paths = state.shape[0]
                sub = (
                    np.arange(n_paths)
                    if n_paths <= max_points
                    else rng.choice(n_paths, size=max_points, replace=False)
                )

                for pidx, (a, b) in enumerate(pairs):
                    c = ci * 3 + pidx
                    ax = axes[r, c]
                    x = state[sub, a]
                    y = state[sub, b]
                    ax.scatter(
                        x,
                        y,
                        c=row_colors[r],
                        s=point_size,
                        alpha=alpha,
                        linewidths=0,
                        rasterized=True,
                    )

                    xname, yname = pair_labels[pidx][0], pair_labels[pidx][1]
                    ylab_pad = 14
                    if case_name == "Forward Cascade":
                        ylab_pad = 56 + 14 * pidx
                    elif case_name == "Dual Cascade":
                        ylab_pad = 54 + 13 * pidx
                    if r == n_rows - 1:
                        ax.set_xlabel(xname, fontsize=fs, labelpad=18)
                    else:
                        ax.set_xlabel("")
                        ax.set_xticklabels([])
                    ax.set_ylabel(yname, fontsize=fs, labelpad=ylab_pad)
                    # Axes coords: more negative x = y-label further left (away from tick numbers).
                    if ci == 0:
                        ax.yaxis.set_label_coords(-0.14, 0.5)
                    elif case_name == "Forward Cascade":
                        ax.yaxis.set_label_coords(
                            -0.22 - 0.065 * float(pidx), 0.5
                        )
                    elif case_name == "Dual Cascade":
                        ax.yaxis.set_label_coords(
                            -0.225 - 0.06 * float(pidx), 0.5
                        )
                    else:
                        ax.yaxis.set_label_coords(-0.22, 0.5)

                    if r == 0:
                        ax.set_title(proj_titles[pidx], fontsize=fs, pad=20)

                    ax.grid(True, alpha=0.2)
                    if case_name in ("Forward Cascade", "Dual Cascade"):
                        ax.tick_params(
                            axis="x", labelsize=tick_fs, pad=7
                        )
                        ax.tick_params(
                            axis="y",
                            labelsize=tick_fs,
                            pad=22,
                            which="major",
                        )
                    else:
                        ax.tick_params(
                            axis="both", labelsize=tick_fs, pad=6
                        )
                    ax.margins(panel_margin, panel_margin)
                    if (
                        gt_u23_xticks_forward_dual is not None
                        and r == n_rows - 1
                        and pidx == 1
                        and case_name in ("Forward Cascade", "Dual Cascade")
                    ):
                        ax.set_xticks(list(gt_u23_xticks_forward_dual))
                    if (
                        forward_cascade_yticks is not None
                        and case_name == "Forward Cascade"
                    ):
                        ax.set_yticks(list(forward_cascade_yticks))
                    if (
                        dual_cascade_yticks is not None
                        and case_name == "Dual Cascade"
                    ):
                        ax.set_yticks(list(dual_cascade_yticks))
                    if (
                        periodic_cascade_yticks is not None
                        and case_name == periodic_cascade_case_name
                    ):
                        ax.set_yticks(list(periodic_cascade_yticks))
                    if (
                        random_cascade_yticks is not None
                        and case_name == random_cascade_case_name
                    ):
                        ax.set_yticks(list(random_cascade_yticks))

        fig.subplots_adjust(
            left=0.175,
            right=0.97,
            top=0.91,
            bottom=0.09,
            wspace=float(wspace),
            hspace=float(hspace),
        )

        # Each subplot axis is a square in physical space (requires MPL ≥ 3.3).
        for r in range(n_rows):
            for c in range(ncols):
                axes[r, c].set_box_aspect(1)

        if xaxis_numticks is not None:
            nt = int(xaxis_numticks)
            if nt < 2:
                raise ValueError("xaxis_numticks must be >= 2.")
            r_gt = n_rows - 1
            for c in range(ncols):
                ax_gt = axes[r_gt, c]
                lo, hi = ax_gt.get_xlim()
                if (not (np.isfinite(lo) and np.isfinite(hi))) or lo == hi:
                    ax_gt.relim()
                    ax_gt.autoscale_view()
                    lo, hi = ax_gt.get_xlim()
                if not (np.isfinite(lo) and np.isfinite(hi)):
                    ax_gt.autoscale(enable=True, axis="x", tight=False)
                    lo, hi = ax_gt.get_xlim()
                elif lo == hi:
                    ax_gt.autoscale(enable=True, axis="x", tight=False)
                    lo, hi = ax_gt.get_xlim()
                nlo, nhi = _expand_axis_limits_nice(lo, hi)
                for r in range(n_rows):
                    ax = axes[r, c]
                    ax.set_xlim(nlo, nhi)
                    ax.xaxis.set_major_locator(LinearLocator(numticks=nt))
        elif xaxis_maxn_bins is not None:
            nb = int(xaxis_maxn_bins)
            skip_gt_u23_xy: set[tuple[int, int]] = set()
            if gt_u23_xticks_forward_dual is not None:
                r_gt = n_rows - 1
                for ci, (cn, _) in enumerate(case_items):
                    if cn in ("Forward Cascade", "Dual Cascade"):
                        skip_gt_u23_xy.add((r_gt, ci * 3 + 1))
            for r in range(n_rows):
                for c in range(ncols):
                    if (r, c) in skip_gt_u23_xy:
                        continue
                    axes[r, c].xaxis.set_major_locator(
                        MaxNLocator(nbins=nb, prune=None)
                    )

        for r in range(n_rows):
            for c in range(ncols):
                ax = axes[r, c]
                ax.xaxis.set_major_formatter(fmt_tick_zero_plain)
                ax.yaxis.set_major_formatter(fmt_tick_zero_plain)

        # Row labels immediately left of each first-column subplot (tight bbox = labels+ticks+axes).
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for r, lab in enumerate(row_method_labels):
            bb = (
                axes[r, 0]
                .get_tightbbox(renderer)
                .transformed(fig.transFigure.inverted())
            )
            x_text = bb.x0 - float(row_label_pad)
            y_text = 0.5 * (bb.y0 + bb.y1)
            fig.text(
                x_text,
                y_text,
                lab,
                fontsize=fs,
                va="center",
                ha="right",
            )

        for ci, (case_name, _) in enumerate(case_items):
            x_center = (
                0.10 + (ci * 3 + 1.5) * (0.78 / (n_cases * 3)) + float(case_title_x_shift)
            )
            if case_name in ("Forward Cascade", "Dual Cascade"):
                x_center += float(case_title_x_shift_forward_dual_extra)
            fig.text(x_center, 0.97, case_name, fontsize=fs, ha="center", va="center")

        if save_path is not None:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            fig.savefig(
                save_path,
                dpi=300,
                bbox_inches="tight",
                pad_inches=float(save_pad_inches),
                facecolor="white",
            )
            plt.close(fig)
            return save_path
        return fig
    finally:
        for k, v in _rc_old.items():
            mpl.rcParams[k] = v
