import os
import pandas as pd
from typing import List, Tuple, Optional, Dict, Any
import re
from pathlib import Path


def extract_truth(folder_path: str) -> Tuple[List[float], List[Tuple[float, float]]]:
    """
    Extract timestamp and coordinates from obstruction data CSVs.
    
    Args:
        folder_path: Directory containing obstruction-data-*.csv files
        
    Returns:
        hours_elapsed: Hours elapsed from first timestamp
        coordinates: List of (Y, X) tuples
    """
    # Get and sort CSV files by date in filename
    files = sorted([f for f in os.listdir(folder_path) 
                   if f.startswith('obstruction-data-') and f.endswith('.csv')])
    
    # Read and concatenate all files
    dfs = [pd.read_csv(os.path.join(folder_path, f)) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    
    # Calculate hours elapsed from first timestamp
    timestamps = pd.to_datetime(df['timestamp'], format='%Y-%m-%d %H:%M:%S')
    hours_elapsed = [(t - timestamps.iloc[0]).total_seconds() / 3600 
                     for t in timestamps]
    
    # Extract coordinates as (Y, X) tuples
    coordinates = list(zip(df['Y'], df['X']))
    
    return hours_elapsed, coordinates


def extract_benchmark(csv_path: str) -> Tuple[List[float], List[Tuple[float, float]], List[float]]:
    """
    Extract data from a benchmark CSV file.
    
    Args:
        csv_path: Path to the CSV file
        
    Returns:
        hours_elapsed: Hours elapsed from first timestamp
        coordinates: List of (Y, X) tuples
        exploration_ratios: List of ExplorationRatio values
    """
    df = pd.read_csv(csv_path, usecols=range(10))
    
    # Calculate hours elapsed from first timestamp
    timestamps = pd.to_datetime(df['Timestamp'])
    hours_elapsed = [(t - timestamps.iloc[0]).total_seconds() / 3600 
                     for t in timestamps]
    
    # Extract coordinates and exploration ratios
    coordinates = list(zip(df['Y'], df['X']))
    exploration_ratios = df['ExplorationRatio'].tolist()
    
    return hours_elapsed, coordinates, exploration_ratios


def extract_strategy_csvs(folder_path: str, strategy: str) -> List[str]:
    """
    Extract CSV filenames for a given strategy from a folder.
    
    Args:
        folder_path: Directory containing CSV files
        strategy: Strategy name (e.g., 'skybandit_full', 'highest_elevation', 'weighted_random')
        
    Returns:
        Sorted list of CSV filenames matching the pattern
    """
    # Get all files in the folder
    files = os.listdir(folder_path)
    
    # Pattern: digits_{strategy}_anything.csv
    # Use re.escape to handle special regex characters in strategy name
    pattern = re.compile(rf'^\d+_{re.escape(strategy)}_.*\.csv$')
    
    # Filter files matching the pattern
    matching_files = [f for f in files if pattern.match(f)]
    
    # Sort by the leading number for consistency
    matching_files.sort(key=lambda x: int(x.split('_')[0]))
    
    return matching_files


def extract_pop_ping_latency_ms(
    folder: str | Path,
    max_csv: int | None = None,
) -> tuple[list[pd.Timestamp], list[float]]:
    """
    Return:
      timestamps: Sequence[float]  # UTC unix epoch seconds
      values:     Sequence[float]  # popPingLatencyMs
    """
    folder = Path(folder)
    timestamps: list[float] = []
    values: list[float] = []

    csv_paths = sorted(folder.glob("GRPC_STATUS-*.csv"))
    if max_csv is not None:
        csv_paths = csv_paths[:max_csv]

    for csv_path in csv_paths:
        df = pd.read_csv(csv_path)
        if "popPingLatencyMs" not in df.columns or "timestamp" not in df.columns:
            continue

        ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        lat = pd.to_numeric(df["popPingLatencyMs"], errors="coerce")

        mask = ts.notna() & lat.notna()

        ts_sec = (ts[mask].astype("int64") / 1e9).to_numpy(dtype=float)
        timestamps.extend(ts_sec.tolist())
        values.extend(lat[mask].astype(float).tolist())

    return timestamps, values


def extract_ping_time(csv_path: str | Path, col_name: str = "PingTime") -> list[float]:
    """
    Read one CSV and extract column 'PingTime' as a list.
    """
    df = pd.read_csv(csv_path, usecols=range(10))
    if "PingTime" not in df.columns:
        return []
    col = pd.to_numeric(df[col_name], errors="coerce").dropna()
    return col.astype(float).tolist()


def get_hours_at_ratio(target_ratio: float, hours_elapsed: List[float], 
                       exp_ratios: List[float]) -> float | None:
    """
    Get elapsed hours when exploration ratio first reaches target value.
    
    Returns:
        Hours elapsed at target ratio, or None if not reached
    """
    for h, ratio in zip(hours_elapsed, exp_ratios):
        if ratio >= target_ratio:
            return h
    return None

def get_hours_list_at_ratio(
    target_ratio: float,
    d: Dict[str, Any],
) -> List[Optional[float]]:
    hours_elapsed = d["elapsed_times"]
    trials = d["results"]  # List[List[float]]

    out: List[Optional[float]] = []
    for exp_ratios in trials:
        if len(exp_ratios) != len(hours_elapsed):
            raise ValueError("A trial length does not match elapsed_times length.")
        out.append(get_hours_at_ratio(target_ratio, hours_elapsed, exp_ratios))
    return out

def get_value_at_time_or_last(
    target_time: float,
    hours_elapsed: List[float],
    exp_ratios: List[float],
) -> float:
    for h, y in zip(hours_elapsed, exp_ratios):
        if h >= target_time:
            return y
    return exp_ratios[-1]

def get_trials_values_at_time_or_last(
    target_time: float,
    d: Dict[str, Any]
) -> List[float]:
    hours_elapsed = d["elapsed_times"]
    trials = d["results"]

    out: List[float] = []
    for exp_ratios in trials:
        if len(exp_ratios) != len(hours_elapsed):
            raise ValueError("A trial length does not match elapsed_times length.")
        if len(exp_ratios) == 0:
            raise ValueError("Empty trial.")
        out.append(get_value_at_time_or_last(target_time, hours_elapsed, exp_ratios))
    return out