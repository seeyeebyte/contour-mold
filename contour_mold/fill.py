# SPDX-License-Identifier: GPL-3.0-or-later
"""Hydrostatic fill volume of a sealed cavity minus its fused master, in mm/mL."""
import numpy as np


def _slab(vertices, faces, levels):
    """Exact triangular surface integral between z=0 and each horizontal level."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces)
    n = len(levels)
    linear = np.zeros(n + 1)
    constant = np.zeros(n + 1)
    partial = np.zeros(n)
    # For a closed solid, the flux of (0,0,min(z,h)) gives volume below h.
    # Subtracting the h=0 flux excludes the plate and any embedded portion.
    for start in range(0, len(f), 16384):
        t = v[f[start:start + 16384]]
        u = t[:, 1, :2] - t[:, 0, :2]
        w = t[:, 2, :2] - t[:, 0, :2]
        area = (u[:, 0]*w[:, 1] - u[:, 1]*w[:, 0]) * .5
        keep = (area != 0) & (t[:, :, 2].max(1) > 0)
        if not keep.any():
            continue
        area = area[keep]
        a, b, c = np.sort(t[keep, :, 2], axis=1).T
        mean = (a+b+c)/3.
        # For h <= a, mean min(z,h) = h. For h >= c it is the mean
        # vertex height. Prefix/suffix sums handle these ranges in one pass.
        lo = np.searchsorted(levels, a, side='right')
        hi = np.maximum(lo, np.searchsorted(levels, c, side='left'))
        linear += np.bincount(lo, weights=area, minlength=n+1)
        constant += np.bincount(hi, weights=area*mean, minlength=n+1)
        # Only evaluate the partial levels a < h < c. z=b is handled by
        # either nonempty cap, so no division by zero on horizontal edges.
        count = hi-lo
        if not count.any():
            continue
        face = np.repeat(np.arange(len(lo)), count)
        k = np.arange(len(face)) + np.repeat(hi-np.cumsum(count), count)
        h = levels[k]
        lower = h < b[face]
        delta = np.where(lower, h-a[face], c[face]-h)
        width = np.where(lower, b[face]-a[face], c[face]-b[face])
        # Similar triangles: cap area fraction = delta² / (width*(c-a)).
        # Its average height relative to the clipping plane is delta/3.
        cap = delta * (delta/width) * (delta/(c[face]-a[face])) / 3.
        part = np.where(lower, h, mean[face]) - cap
        partial += np.bincount(k, weights=area[face]*part, minlength=n)
    flux = (levels * np.cumsum(linear[:0:-1])[::-1]
            + np.cumsum(constant[:-1]) + partial)
    return np.abs(flux - flux[0])


def table(v, f, base_v, base_f):
    """101 mL values at heights 0%, 1%, ..., 100% of the closed cavity.

    Both solids are consistently wound triangle meshes in assembled millimetres.
    z=0 is the platform. Includes the ports, excludes all volume below z=0.
    Assumes a level free surface and complete filling without trapped air.
    """
    height = float(np.max(np.asarray(v)[:, 2]))
    if not np.isfinite(height) or height <= 0:
        raise ValueError('The top of the cavity must be above the base.')
    levels = np.linspace(0., height, 101)
    net = (_slab(v, f, levels) - _slab(base_v, base_f, levels)) / 1000.
    return net.tolist()
