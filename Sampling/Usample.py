#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Uniform sampling of trajectory CSVs with rolling split export.

This script provides:
1) An iterative uniform sampling method that selects exactly N rows from M rows.
2) Optional rolling splits by circularly shifting the 0/1 selection mask.
3) Robust CSV I/O while preserving headers and using the first column as index.
4) Optional zero-speed row filtering by a configurable column name.

Directory layout:
    Unsampled_data/<mode>   -> input CSVs
    Sampled_data/<mode>     -> sampled outputs

Examples
--------
Default run:

>>> python Usample.py

Custom parameters:

>>> python Usample.py --N 4096 --mode test \\
...   --input-root Unsampled_data --output-root Sampled_data
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# ------------------------------- Core Logic -------------------------------- #
def sampling_mask_iterative(length: int, N: int) -> np.ndarray:
    """
    Build a boolean mask that selects exactly N positions from a sequence of length M
    using an iterative stride-based allocation.

    Parameters
    ----------
    length : int
        Total number of rows (M).
    N : int
        Number of rows to select (N). If N >= M, the mask is all True.

    Returns
    -------
    mask : ndarray of shape (length,), dtype=bool
        Boolean mask with exactly min(N, M) True values.

    Notes
    -----
    The method repeats the following steps until N rows are selected:

    1) Let ``M_rem`` be the number of remaining rows and ``N_rem`` the remaining quota.
    2) Compute ``sample_rate = ceil(M_rem / N_rem)`` and ``s = floor(M_rem / sample_rate)``.
    3) Mark every ``sample_rate``-th row among the remaining rows, for a total of ``s`` rows.
    4) Remove the marked rows from the remaining set and update ``M_rem, N_rem``.

    This yields an evenly distributed selection without requiring floating-point rounding.
    """
    M = int(length)
    if M <= 0:
        return np.zeros(0, dtype=bool)
    if N >= M:
        return np.ones(M, dtype=bool)
    if N <= 0:
        return np.zeros(M, dtype=bool)

    mask = np.zeros(M, dtype=bool)

    # Remaining indices (shrinks each iteration)
    I = np.arange(M, dtype=np.int64)
    M_rem = M
    N_rem = int(N)

    while N_rem > 0:
        sample_rate = int(np.ceil(M_rem / N_rem))
        s = M_rem // sample_rate  # number selected in this round

        # Select s items at stride = sample_rate from the front
        round_flags = np.zeros(M_rem, dtype=bool)
        round_flags[0 : sample_rate * s : sample_rate] = True

        picked = I[round_flags]
        mask[picked] = True

        # Keep non-picked for next round
        I = I[~round_flags]
        M_rem -= s
        N_rem -= s

    return mask


def read_csv_indexed(path: Path) -> pd.DataFrame:
    """
    Read a CSV file using the first column as index while preserving headers.

    Parameters
    ----------
    path : pathlib.Path
        CSV file path.

    Returns
    -------
    pandas.DataFrame
        Loaded DataFrame.
    """
    return pd.read_csv(path, index_col=0)


def filter_zero_speed(df: pd.DataFrame, speed_col: str = "speed") -> pd.DataFrame:
    """
    Remove rows with zero speed, if the specified column exists.

    Parameters
    ----------
    df : pandas.DataFrame
        Input table.
    speed_col : str, default="speed"
        Column name used for zero-speed filtering. If absent, no filtering is applied.

    Returns
    -------
    pandas.DataFrame
        Filtered DataFrame.
    """
    if speed_col in df.columns:
        return df[df[speed_col].to_numpy(copy=False) != 0]
    return df


def export_rolling_splits(
    df: pd.DataFrame,
    N: int,
    out_dir: Path,
    base_name: str,
    num_splits: Optional[int] = None,
) -> list[Path]:
    """
    Export one or more sampled CSV files by rolling the selection mask.

    Parameters
    ----------
    df : pandas.DataFrame
        Source DataFrame.
    N : int
        Target number of rows per split.
    out_dir : pathlib.Path
        Output directory (created if needed).
    base_name : str
        Base file name (e.g., "<name>.csv").
    num_splits : int, optional
        Number of splits to export. If None, defaults to ``ceil(M/N) + 1``.

    Returns
    -------
    list of pathlib.Path
        Paths to exported CSV files.

    Notes
    -----
    - The first split uses the mask from :func:`sampling_mask_iterative`.
    - Each subsequent split circularly shifts the mask by one position.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    M = len(df)
    if M == 0:
        return []

    mask = sampling_mask_iterative(M, N)

    if num_splits is None:
        num_splits = int(math.ceil(M / max(N, 1))) + 1

    paths: list[Path] = []
    for j in range(num_splits):
        sampled = df.loc[mask].copy()
        out_path = out_dir / f"{base_name}_split_{j}.csv"
        sampled.to_csv(out_path, index=True, header=True)
        paths.append(out_path)

        # Roll the mask by +1 for the next split
        if M > 0:
            mask = np.roll(mask, 1)

    return paths


# ---------------------------------- CLI ----------------------------------- #
def build_argparser() -> argparse.ArgumentParser:
    """
    Create an argument parser for command-line usage.

    Returns
    -------
    argparse.ArgumentParser
        Configured parser with sensible defaults.
    """
    p = argparse.ArgumentParser(description="Uniform sampling of trajectory CSV files.")
    p.add_argument("--N", type=int, default=4096, help="Target number of rows per sampled split.")
    p.add_argument("--mode", type=str, default="test", help="Subfolder name under input/output roots.")
    p.add_argument("--input-root", type=str, default="Unsampled_data", help="Root folder for input files.")
    p.add_argument("--output-root", type=str, default="Sampled_data", help="Root folder for sampled outputs.")
    p.add_argument(
        "--splits",
        type=int,
        default=None,
        help="Number of splits to export (default: ceil(M/N)+1).",
    )
    p.add_argument(
        "--speed-col",
        type=str,
        default="speed",
        help="Column used for zero-speed filtering (ignored if missing).",
    )
    return p


def main(args: Optional[argparse.Namespace] = None) -> None:
    """
    Batch-process CSV files and export uniformly sampled splits.

    Parameters
    ----------
    args : argparse.Namespace, optional
        Parsed CLI arguments. If None, they are read from ``sys.argv``.
    """
    if args is None:
        parser = build_argparser()
        args = parser.parse_args()

    input_folder = Path(args.input_root) / args.mode
    output_folder = Path(args.output_root) / args.mode
    output_folder.mkdir(parents=True, exist_ok=True)

    if not input_folder.exists():
        raise FileNotFoundError(f"Input folder not found: {input_folder}")

    for filename in os.listdir(input_folder):
        if not filename.endswith(".csv"):
            continue

        in_path = input_folder / filename
        df = read_csv_indexed(in_path)

        # Optional pre-filter
        df = filter_zero_speed(df, speed_col=args.speed_col)

        _ = export_rolling_splits(
            df=df,
            N=args.N,
            out_dir=output_folder,
            base_name=filename,
            num_splits=args.splits,
        )


if __name__ == "__main__":
    # Example:
    #   python Usample.py --N 4096 --mode test \
    #       --input-root Unsampled_data --output-root Sampled_data
    main()
