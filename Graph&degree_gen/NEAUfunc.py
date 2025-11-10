"""
Geometry and graph utilities for trajectory preprocessing.

This module provides:
- Coordinate conversion from WGS84 (lat/lon) to a local Gauss–Krüger (GK) projection.
- Vectorized distance/difference calculation along a 2D polyline.
- A `Delaunaycal` class to (1) densify a trajectory and produce a laterally
  expanded point set and (2) construct a cooperative graph by Delaunay
  triangulation with edge-length filtering.

All functions/classes keep the original algorithmic behavior while adding clear
documentation and small readability improvements.
"""

from typing import Optional, Tuple

import numpy as np
from pyproj import CRS, Transformer
from scipy.spatial import Delaunay


def wgs842gk(data: np.ndarray) -> np.ndarray:
    """
    Convert WGS84 coordinates to a Gauss–Krüger (GK) projected coordinate system.

    Parameters
    ----------
    data : ndarray of shape (N, >=3)
        Input array with columns ordered as:
        [longitude (deg), latitude (deg), ... other columns are preserved].

    Returns
    -------
    ndarray of shape (N, >=3)
        Output array where the first two columns are planar coordinates (x, y) in meters
        under a GK transverse Mercator projection chosen by the 3° zone of the first point.
        Remaining columns from `data[:, 2:]` are preserved in order.

    Notes
    -----
    - The central meridian is determined by the first point's longitude:
      `d = floor((lon0 + 1.5) / 3) * 3`.
    - This is a practical local-projection choice for short-range agricultural trajectories.
    """
    lat, lon = data[:, 1], data[:, 0]
    crs_wgs84 = CRS.from_epsg(4326)

    # Choose a 3-degree zone based on the first longitude (heuristic commonly used in GK)
    d = int((lon[0] + 1.5) / 3)
    proj4 = (
        "+proj=tmerc +lat_0=0 +lon_0="
        + str(d * 3)
        + " +k=1 +x_0=500000 +y_0=0 +ellps=WGS84 +units=m +no_defs"
    )
    crs_gk = CRS.from_proj4(proj4)
    transformer = Transformer.from_crs(crs_wgs84, crs_gk)

    # pyproj returns (x, y) as separate arrays; keep original trailing columns
    x, y = transformer.transform(lat, lon)
    xy = np.c_[np.array(x), np.array(y)]
    return np.c_[xy, data[:, 2:]]


def caldis(datapoints: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute consecutive segment differences and Euclidean distances along a polyline.

    Parameters
    ----------
    datapoints : ndarray of shape (N, 2)
        2D points ordered along the trajectory (x, y).

    Returns
    -------
    distance : ndarray of shape (N-1,)
        Euclidean lengths of consecutive segments.
    difference : ndarray of shape (N-1, 2)
        Vector differences `p[i+1] - p[i]` for each segment.
    datapoints : ndarray of shape (N, 2)
        The original input (returned for convenience to mirror existing usage).

    Notes
    -----
    This function is vectorized and free of Python loops for performance.
    """
    difference = np.diff(datapoints[:, 0:2], axis=0)
    distance = np.sqrt(np.sum(difference * difference, axis=1))
    return distance, difference, datapoints


class Delaunaycal:
    """
    Densify a 2D trajectory, perform lateral expansion, and build a cooperative graph.

    The workflow follows the paper's preprocessing idea:
    1) Densify each original polyline segment by linear interpolation controlled
       by the implement width and a ratio.
    2) Create laterally shifted copies of the densified polyline to emulate the
       effective working width.
    3) Run Delaunay triangulation on the expanded points and keep only triangles
       whose edges are shorter than a threshold derived from width/ratio.
    4) Map triangles back to original segment indices (attributions) and
       construct an undirected, de-duplicated graph among segment IDs.

    Parameters
    ----------
    data : ndarray of shape (N, 2)
        Original 2D trajectory points ordered along the path (x, y).
    width : float, default=4
        Implement working width in the same length unit as `data` (meters).
        Internally halved and reused in computations (stored as `self.width/2`).
    ratio : float, default=1
        Slope/ratio used to derive edge-length threshold after triangulation.

    Attributes
    ----------
    data : ndarray of shape (N, 2)
        Original trajectory points.
    width : float
        Half width used in the algorithm (`width/2`).
    ratio : float
        Ratio parameter affecting the filtering threshold.
    split_points : ndarray or None
        Indices marking large longitudinal gaps used to drop laterally expanded
        points around those gaps. Set by `adinter()`.
    _adinter_cache : tuple or None
        Cached result from `adinter()` to avoid recomputation.

    Notes
    -----
    - The class is stateful and caches the densified/expanded points plus their
      attribution to original segments.
    - Complexity:
        * Densification and bookkeeping: O(N)
        * Delaunay triangulation on M expanded points: ~O(M log M)
    """

    def __init__(self, data: np.ndarray, width: float = 4, ratio: float = 1):
        self.split_points: Optional[np.ndarray] = None
        self.data = data
        self.width = width / 2
        self.ratio = ratio
        self._adinter_cache: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def adinter(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Densify the trajectory and create a laterally expanded point set.

        Returns
        -------
        allpoints : ndarray of shape (M, 2)
            Densified polyline points plus two lateral offset copies (left/right),
            with rows belonging to segments between consecutive original points.
        attribution : ndarray of shape (M, 1)
            Integer IDs mapping each expanded point back to an original segment
            index. Used later to connect segments after triangulation.

        Notes
        -----
        - The number of interpolation points per original segment is proportional
          to segment length and inversely proportional to the half width.
        - Points around large longitudinal gaps (e.g., >500 units) are removed
          using a three-pass neighborhood mask around `split_points`.
        - The result is cached; repeated calls return the cached arrays.
        """
        if self._adinter_cache is not None:
            return self._adinter_cache

        # 1) Segment lengths & per-segment interpolation counts
        dis, _, data = caldis(self.data)
        fl = np.floor(dis / (self.width / 2 * self.ratio)).astype(int)
        fl[fl <= 1] = 1  # at least one interpolated point per segment

        # Expand counts into a per-interpolated-point column
        flk = np.expand_dims(np.repeat(fl, fl, axis=0), 1)
        nfl = fl[fl > 0].tolist()
        interk = np.concatenate([np.arange(1, n + 1) for n in nfl]).reshape(-1, 1)

        # 2) Linear interpolation between consecutive original points
        aloneinter = (
            np.c_[np.repeat(data[:, 0], np.r_[fl, 0], axis=0), np.repeat(data[:, 1], np.r_[fl, 0], axis=0)]
            * (flk - interk)
            + np.c_[
                np.repeat(data[:, 0], np.r_[0, fl], axis=0),
                np.repeat(data[:, 1], np.r_[0, fl], axis=0),
            ]
            * interk
        ) / flk

        # 3) Build lateral offsets (left/right) of the densified polyline
        interdis, interdif, aloneinter = caldis(aloneinter)
        interdis_col = np.expand_dims(interdis, 1)
        widthinter = np.r_[
            aloneinter[0:-1, :] - np.c_[interdif[:, 1], -interdif[:, 0]] * (self.width / 2) / interdis_col,
            aloneinter[0:-1, :] + np.c_[interdif[:, 1], -interdif[:, 0]] * (self.width / 2) / interdis_col,
        ]
        # Drop the trailing point to keep pairs aligned
        aloneinter = np.delete(aloneinter, -1, 0)
        allpoints = np.r_[aloneinter, widthinter]

        # 4) Build attribution (segment IDs) for expanded points
        #    Use cumulative grouping with a few masks to match original logic.
        attribution = interk.copy()
        mask = attribution == 1
        attribution[mask] = 1e7
        nz = attribution != 1e7
        attribution[nz] -= (flk[nz] / 2 + 1)

        att_backup = attribution.copy().ravel()
        att = attribution.ravel()
        cond = np.zeros_like(att_backup, dtype=bool)
        cond[1:] = (att[1:] == 0) | ((att[1:] * att_backup[:-1]) == 1e14) | (
            (att[1:] > 0) & (att_backup[:-1] < 0)
        )
        group_ids = np.cumsum(cond.astype(int))
        attribution = group_ids.reshape((-1, 1))

        # Mirror attribution to lateral copies and remove points near large gaps
        attribution = np.delete(attribution, -1, 0)
        attribution = np.r_[attribution, attribution, attribution]
        dis_trim = np.delete(np.expand_dims(dis, 1), -1, 0).ravel()
        split_points = np.where(dis_trim > 500)[0] + 1
        split_points = np.r_[0, split_points]

        # Remove points with attribution in {s-1, s, s+1} around each split index
        for s in (split_points - 1):
            over = np.squeeze(attribution == s)
            allpoints = np.delete(allpoints, over, 0)
            attribution = np.delete(attribution, over, 0)
        for s in split_points:
            over = np.squeeze(attribution == s)
            allpoints = np.delete(allpoints, over, 0)
            attribution = np.delete(attribution, over, 0)
        for s in (split_points + 1):
            over = np.squeeze(attribution == s)
            allpoints = np.delete(allpoints, over, 0)
            attribution = np.delete(attribution, over, 0)

        self.split_points = split_points
        self._adinter_cache = (allpoints, attribution)
        return self._adinter_cache

    def cooperative_graph_construct(self) -> np.ndarray:
        """
        Construct a cooperative graph from the laterally expanded point set and
        return a deduplicated list of undirected edges.

        The method runs a Delaunay triangulation on points produced by
        :meth:`adinter`, filters triangles by an edge-length threshold, maps
        triangle vertices back to their segment IDs, appends a chain of consecutive
        segment pairs to ensure connectivity, removes self-loops, and deduplicates
        edges.

        Returns
        -------
        edges : ndarray of shape (M, 2), dtype=int
            Unique undirected edges as pairs ``(u, v)`` with ``u < v``.
            Self-loops are removed. If no valid edge exists, an empty array with
            shape ``(0, 2)`` is returned.

        Notes
        -----
        - Triangle filtering uses a length threshold:
          ``(self.width / 2) / cos(arctan(self.ratio)) * 2 * sqrt(2)``.
        - Consecutive segment pairs (``i, i+1``) are appended except across
          indices marked by ``self.split_points`` to avoid bridging large gaps.
        - Edges are returned row-wise sorted (``u < v``) and unique, but the
          global order of rows is not guaranteed. Use ``np.lexsort`` if a
          particular ordering is required.
        - Time complexity is dominated by Delaunay triangulation over the
          expanded points: approximately ``O(P log P)`` for ``P`` points.
        """
        pts, attr = self.adinter()

        # 1) Delaunay triangulation on the laterally expanded, densified points
        tri = Delaunay(pts)

        # 2) Compute edge lengths for each triangle and keep only "short" triangles
        dif = tri.points[tri.simplices] - np.roll(tri.points[tri.simplices], 1, axis=1)
        dis = np.sqrt(np.sum(dif * dif, axis=2))
        max_len = (self.width / 2 / np.cos(np.arctan(self.ratio)) * 2 * np.sqrt(2))
        mask_keep = np.all(dis <= max_len, axis=1)
        simplices = tri.simplices[mask_keep]

        # 3) Map triangle vertices back to original segment IDs via attribution
        attr_tri = np.squeeze(attr[simplices])  # shape: (T, 3)
        e = np.stack([np.roll(attr_tri, 1, axis=1), attr_tri], axis=0)  # (2, T, 3)
        e = np.moveaxis(e, -1, 0)  # (3, 2, T)
        e = np.moveaxis(e, -1, 1).reshape(-1, 2)  # (3*T, 2)

        # 4) Remove self-loops, canonicalize undirected edges (u < v), and deduplicate
        e = e[e[:, 0] != e[:, 1]]
        e.sort(axis=1)
        e = np.unique(e, axis=0)

        # 5) Optionally add chain edges between consecutive segment IDs
        n_nodes = int(attr.max()) + 1 if attr.size else 0
        nodes = np.arange(n_nodes)
        if self.split_points is not None and n_nodes > 0:
            # Avoid linking across large gaps
            nodes = np.delete(nodes, self.split_points[self.split_points <= nodes.max()])
        if nodes.size >= 2:
            series_edges = np.column_stack([nodes[:-1], nodes[1:]])
            e = np.vstack([e, series_edges])

        # 6) Final unique undirected edge list (no counts returned)
        e.sort(axis=1)
        e_unique, _ = np.unique(e, axis=0, return_counts=True)
        return e_unique
