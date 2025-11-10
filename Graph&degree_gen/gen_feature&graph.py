"""
Generate per-point features and cooperative graphs from sampled trajectory CSVs.

This script:
1) Reads CSV files from `input_folder` (expects XY columns and optional `time`).
2) (Optional) Parses `time` to UNIX epoch seconds (robust to a few common formats).
3) Adds a very small jitter to XY to break exact duplicates for triangulation.
4) Builds a cooperative graph using Delaunay over laterally expanded points.
5) Computes a per-node degree-like feature from undirected edges (with counts),
   clips it, aligns length to the original table, and normalizes to [0, 1].
6) Writes:
   - Feature CSV (original columns + `degree`, with min-max normalized XY).
   - Graph CSV with edge list (two columns of integer node IDs).

Everything is vectorized where possible for throughput. Behavior-wise it matches
the previously refactored, unannotated version.
"""

import os
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from NEAUfunc import Delaunaycal


# --------------------------- Configuration knobs --------------------------- #
N = 4096                 # Target number of points per trajectory (kept for context; not used here)
width = 3                # Implement width used by Delaunaycal (meters)
dataset = "test"         # Dataset name used in output directory layout
mode = "width_3_test"    # Subfolder name under input base

input_folder = Path("../Sampling/Sampled_data") / mode
output_folder_feature = Path(f"Degree_data/{dataset}/Feature")
output_folder_graph = Path(f"Degree_data/{dataset}/Graph")
output_folder_feature.mkdir(parents=True, exist_ok=True)
output_folder_graph.mkdir(parents=True, exist_ok=True)
# -------------------------------------------------------------------------- #


def _parse_time_to_epoch(s: pd.Series) -> pd.Series:
    """
    Parse a timestamp column into UNIX epoch seconds (UTC), robust to formats.

    Parameters
    ----------
    s : pandas.Series
        A series containing datetime strings. Supported common formats:
        - "%Y-%m-%d %H:%M:%S" (e.g., "2022-05-01 08:30:00")
        - "%Y/%m/%d %H:%M:%S" (e.g., "2022/05/01 08:30:00")
        - If the series only holds times (HH:MM:SS), it is prefixed with
          "2022/5/1 " and parsed as "%Y/%m/%d %H:%M:%S".

    Returns
    -------
    pandas.Series (float64)
        Epoch seconds (UTC) as float64. Unparseable rows become NaT -> NaN.

    Notes
    -----
    - Uses vectorized `pandas.to_datetime` for performance.
    - The chosen default date for time-only rows is arbitrary but stable;
      downstream code should treat absolute values with care if original dates
      are unknown.
    """
    t1 = pd.to_datetime(s, errors="coerce", format="%Y-%m-%d %H:%M:%S", utc=True)
    miss = t1.isna()
    if miss.any():
        t2 = pd.to_datetime(s[miss], errors="coerce", format="%Y/%m/%d %H:%M:%S", utc=True)
        t1.loc[miss] = t2
        miss = t1.isna()
    if miss.any():
        fill = "2022/5/1 " + s[miss].astype(str)
        t3 = pd.to_datetime(fill, errors="coerce", format="%Y/%m/%d %H:%M:%S", utc=True)
        t1.loc[miss] = t3
    # Convert to seconds since epoch; NaT stays NaT and casts to NaN
    return (t1.view("int64") // 10**9).astype("float64")


# ------------------------------- Main routine ------------------------------ #
for filename in os.listdir(input_folder):
    if not filename.endswith(".csv"):
        continue

    path = input_folder / filename
    df = pd.read_csv(path, index_col=0)

    # Robust, vectorized timestamp parsing if a `time` column exists
    if "time" in df.columns:
        df["time"] = _parse_time_to_epoch(df["time"])

    # Copy XY as float and add tiny noise to prevent degenerate triangles
    data_xy = df.iloc[:, 0:2].to_numpy(dtype=float, copy=True)
    if data_xy.shape[0] == 0:
        continue
    data_xy += np.random.uniform(-0.01, 0.01, size=data_xy.shape)

    # Construct cooperative graph via laterally expanded Delaunay
    data_tri = Delaunaycal(data_xy, width=width)
    graph_edge = data_tri.cooperative_graph_construct()

    # Degree-like feature: sum multiplicities over incident edges for each node.
    # Each undirected edge contributes to two endpoints, hence repeat counts twice.
    nodes = (graph_edge.max() + 1)
    deg = np.bincount(graph_edge.ravel(), minlength=nodes)

    # Clip very high degrees for stability (empirical cap = 10)
    deg = np.minimum(deg.astype(float), 10.0)

    # Align length with the original dataframe (pad or trim as needed)
    n = len(df)
    if deg.size < n:
        deg = np.pad(deg, (0, n - deg.size), mode="edge")
    elif deg.size > n:
        deg = deg[:n]

    # Assemble output features: keep original columns and append/overwrite `degree`
    df_out = df.copy()
    if "degree" in df_out.columns:
        df_out["degree"] = deg
    else:
        df_out.insert(df_out.shape[1], "degree", deg)

    # Min–max normalize XY to [0, 1] for downstream stability/visual comparability
    xy = df_out.iloc[:, 0:2].to_numpy(dtype=float, copy=False)
    xy_min = xy.min(axis=0)
    xy -= xy_min
    xy_max = xy.max(axis=0)
    xy_max[xy_max == 0] = 1.0  # avoid division by zero on degenerate axes
    df_out.iloc[:, 0:2] = xy / xy_max

    # Normalize degree to [0, 1] as well (only if non-constant)
    dmax = df_out["degree"].max()
    if dmax and np.isfinite(dmax) and dmax > 0:
        df_out["degree"] = df_out["degree"] / dmax

    # Output paths
    # Keep original naming but sanitize double underscores from prior sampling
    f = re.sub(r"\.csv_", "_", filename, count=1)
    f = re.search(r"(.*)\.csv", f).group(1)
    feature_path = output_folder_feature / f"{f}.csv"
    graph_path = output_folder_graph / f"{f}.csv"

    # Persist: features as CSV (with index), graph as integer edge list
    df_out.to_csv(feature_path, index=True)
    np.savetxt(graph_path, graph_edge, delimiter=",", fmt="%d")
# -------------------------------------------------------------------------- #
