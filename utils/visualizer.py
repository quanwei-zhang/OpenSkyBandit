from enum import Enum
from typing import List, Tuple
from utils.ob_map import ObstructionMap
import numpy as np
import os

import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42


label_size = 20
line_width = 4
legend_size = 15
tick_size = 14
fig_size = (7, 5)

def plot_ratios(elapsed_hours: List[List[float]], exploration_ratios: List[List[float]], labels: List[str], colors: List[str], 
                ground_truth: Tuple[List[float], List[float]] = None,
                save_path: str = None):
    """
    Plot exploration ratios over elapsed hours.
    
    Args:
        elapsed_hours: List of elapsed hours
        exploration_ratios: Corresponding exploration ratios
        save_path: Optional path to save the plot
    """
    assert len(elapsed_hours) == len(exploration_ratios) == len(labels), "Input lists must have the same length."
    plt.figure(figsize=fig_size)
    for i, label in enumerate(labels):
        plt.plot(elapsed_hours[i], exploration_ratios[i], color=colors[i], linewidth=line_width, label=label)
    if ground_truth is not None:
        gt_x, gt_y = ground_truth
        plt.plot(gt_x, gt_y, linestyle='--', color='#7F7F7F', linewidth=line_width, label='Starlink')
    plt.xlabel("Time (hours)", fontsize=label_size)
    plt.ylabel("Exploration Ratio", fontsize=label_size)
    plt.xticks(fontsize=tick_size)
    plt.yticks(fontsize=tick_size)
    plt.legend(fontsize=legend_size, loc='upper left')
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    else:
        plt.show()


def plot_ratios_with_ci(
        data: dict,
        band: str = "ci95",
        xlabel: str = "Time (hours)",
        ylabel: str = "Exploration Ratio",
        ground_truth: Tuple[List[float], List[float]] = None,
        save_path: str = None
    ):
    plt.figure(figsize=fig_size)
    for algo_key, d in data.items():
        label = d.get("label", algo_key)
        x = np.asarray(d["elapsed_times"], dtype=float)

        Y = np.asarray(d["results"], dtype=float)  # shape: (n_trials, T)
        if Y.ndim != 2 or Y.shape[1] != len(x):
            raise ValueError(f"{algo_key}: results must be (n_trials, T) and match elapsed_times length.")

        mu = Y.mean(axis=0)
        sd = Y.std(axis=0, ddof=1) if Y.shape[0] > 1 else np.zeros_like(mu)

        if band.lower() == "std":
            lo, hi = mu - sd, mu + sd
        elif band.lower() == "ci95":
            n = Y.shape[0]
            se = sd / np.sqrt(max(n, 1))
            lo, hi = mu - 1.96 * se, mu + 1.96 * se
        elif band.lower() == "mean":
            pass
        else:
            raise ValueError("band must be 'ci95', 'std' or 'mean'.")

        plt.plot(x, mu, label=label, linewidth=line_width, color=d.get("color", None))
        if band.lower() in ["ci95", "std"]:
            plt.fill_between(x, lo, hi, alpha=0.2)
    if ground_truth is not None:
        gt_x, gt_y = ground_truth
        plt.plot(gt_x, gt_y, linestyle='--', color='#7F7F7F', linewidth=line_width, label='Starlink')
    
    plt.ylim(0, 1.05)
    plt.xlabel(xlabel, fontsize=label_size)
    plt.ylabel(ylabel, fontsize=label_size)
    plt.xticks(fontsize=tick_size)
    plt.yticks(fontsize=tick_size)
    plt.legend(fontsize=legend_size, loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.7)

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    else:
        plt.show()


def visualize_trajectory(
    hours_elapsed: List[float],
    coordinates: List[Tuple[float, float]],
    duration_hours: float,
    ground_truth: ObstructionMap,
    coord_frame: str = "FRAME_UT",  # coordinates的原始frame
    save_path: str = None
) -> Tuple[List[float], List[float]]:
    """
    Visualize trajectory and calculate exploration ratio over time.
    
    Args:
        hours_elapsed: Hours elapsed from first timestamp
        coordinates: List of (Y, X) pixel coordinate tuples
        duration_hours: Time window to extract (e.g., 3.0 hours)
        ground_truth: Ground truth ObstructionMap for coloring
        coord_frame: Frame of input coordinates (default FRAME_UT)
        save_path: Optional path to save visualization
    
    Returns:
        filtered_hours: Hours elapsed within duration
        exploration_ratios: Exploration ratio at each timestamp
    """
    total_white = int((ground_truth.pixels == 1).sum())
    
    need_convert = (coord_frame != ground_truth.frame)
    if need_convert:
        src_map = ObstructionMap(
            ground_truth.tilt_deg,
            ground_truth.boresight_az_deg,
            coord_frame
        )
    
    seen_white = set()
    seen_all = set()
    filtered_hours = []
    exploration_ratios = []
    
    for h, (y, x) in zip(hours_elapsed, coordinates):
        if h > duration_hours:
            break
        
        x_int, y_int = int(round(x)), int(round(y))
        
        if need_convert:
            az_el = src_map.pixel_to_az_el(x_int, y_int)
            if az_el is None:
                continue
            new_pos = ground_truth.az_el_to_pixel(*az_el)
            if new_pos is None:
                continue
            x_int, y_int = new_pos
        
        if 0 <= x_int < ObstructionMap.SIZE and 0 <= y_int < ObstructionMap.SIZE:
            seen_all.add((y_int, x_int))
            if ground_truth.pixels[y_int, x_int] == 1:
                seen_white.add((y_int, x_int))
        
        filtered_hours.append(h)
        exploration_ratios.append(len(seen_white) / total_white if total_white > 0 else 0)
    
    # Visualize with ground truth colors
    ob_map = ObstructionMap(
        ground_truth.tilt_deg, 
        ground_truth.boresight_az_deg, 
        ground_truth.frame
    )
    
    for y, x in seen_all:
        ob_map.pixels[y, x] = ground_truth.pixels[y, x]
    
    ob_map.visualize(save_path)
    
    return filtered_hours, exploration_ratios