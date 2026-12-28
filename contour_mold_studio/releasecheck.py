# SPDX-License-Identifier: GPL-3.0-or-later
"""Sample straight-pull obstructions in a two-part mold. No Blender state.

Inputs are evaluated vertices in mm, indexed triangles, and a plane coordinate
in the same frame. A useful solid has alternating entrance/exit hits along a
ray. On the positive side a solid interval must reach the plane to release by
straight translation. If it starts beyond the plane, silicone behind it can
catch on the model. The negative side uses the opposite test.

All percentages use the full occupied projected footprint as denominator.
Overlapping obstructions count once in the union. This is not surface area
or a strain model. Thin features may fall between rays. Odd hit counts are
reported separately because a leaking mesh can make parity unreliable.
"""
import numpy as np


def _axis_index(axis):
    if isinstance(axis, str) and axis.upper() in ("X", "Y", "Z"):
        return "XYZ".index(axis.upper())
    if isinstance(axis, (int, np.integer)) and 0 <= axis <= 2:
        return int(axis)
    raise ValueError('Parting plane normal must be X, Y or Z.')


def _seam_top(height, depth, faces):
    """Exact highest Z on the triangular mesh cut by depth = 0."""
    best = -np.inf
    for i in range(0, len(faces), 32768):
        ids = faces[i:i+32768]
        d = depth[ids]
        cuts = (d.min(1) <= 0) & (d.max(1) >= 0)
        if not cuts.any():
            continue
        ids, d = ids[cuts], d[cuts]
        flat = (d == 0)
        if flat.any():
            best = max(best, height[ids[flat]].max())
        r, c = np.where((d < 0) != (np.roll(d, 1, axis=1) < 0))
        if len(r):
            p, q = ids[r, c], ids[r, c-1]
            t = depth[p] / (depth[p] - depth[q])
            best = max(best, (height[p] + t*(height[q]-height[p])).max())
    return float(best)


def _intersections(xy, depth, faces, shape):
    """Yield flat ray indices and signed depths, with bounded raster batches."""
    for first in range(0, len(faces), 32768):
        idx = faces[first:first+32768]
        tri = xy[idx]
        lo = np.maximum(np.ceil(tri.min(1)-1e-10).astype(np.int32), 0)
        hi = np.minimum(np.floor(tri.max(1)+1e-10).astype(np.int32), shape-1)
        sizes = np.maximum(hi-lo+1, 0)
        counts = sizes[:, 0] * sizes[:, 1]
        active = np.flatnonzero(counts)
        ends = np.cumsum(counts[active], dtype=np.int64)
        start = 0
        while start < len(active):
            budget = (ends[start-1] if start else 0) + 300000
            stop = max(start+1, int(np.searchsorted(ends, budget, side="right")))
            pick = active[start:stop]
            start = stop
            p, q, r = tri[pick].transpose(1, 0, 2)
            a, b = (q-p).T
            c, d = (r-p).T
            det = a*d - b*c
            ns = counts[pick]
            k = np.repeat(np.arange(len(pick)), ns)
            j = np.arange(len(k)) - (np.cumsum(ns)-ns)[k]
            ny = sizes[pick, 1][k]
            ix = lo[pick, 0][k] + j // ny
            iy = lo[pick, 1][k] + j % ny
            u, v = ix-p[k, 0], iy-p[k, 1]
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (u*d[k]-v*c[k])/det[k]
                t = (v*a[k]-u*b[k])/det[k]
                inside = ((np.abs(det[k]) > 1e-14) & (s >= -1e-10) &
                          (t >= -1e-10) & (s+t <= 1+1e-10))
            if inside.any():
                z0, z1, z2 = depth[idx[pick[k[inside]]]].T
                z = z0 + s[inside]*(z1-z0) + t[inside]*(z2-z0)
                yield ix[inside]*shape[1] + iy[inside], z


def analyze(v, f, axis="X", offset=0., resolution=160):
    """Return JSON-friendly area estimates for a planar split normal to axis.

    The plane is at axis = offset. No axis is assumed to be the model base.
    For upright X or Y splits, above_seam_mm estimates how far a high point
    lies above the highest available seam vent when the casting fills in +Z.
    Zero does not rule out other local pockets. This is not an airflow test.
    Sample spacing is governed by the larger projected extent, with at least
    eight samples on the short side. Face winding does not affect the test.
    """
    ax = _axis_index(axis)
    v = np.asarray(v, dtype=float)
    f = np.asarray(f)
    if (v.ndim != 2 or v.shape[1] != 3 or len(v) < 3 or
            f.ndim != 2 or f.shape[1] != 3 or not len(f) or
            f.dtype.kind not in "iu" or f.min() < 0 or f.max() >= len(v) or
            not np.isfinite(v).all() or not np.isfinite(offset)):
        raise ValueError('Provide a valid triangle mesh and parting plane position.')
    size = np.ptp(v, axis=0)
    if np.min(size) <= 0:
        raise ValueError('Undercut checks require a 3D mesh with thickness.')
    uv = v[:, [i for i in range(3) if i != ax]]
    span = np.delete(size, ax)
    samples = int(np.clip(resolution, 16, 1024))
    shape = np.maximum(8, np.rint(span * (samples/span.max())).astype(np.int32))
    pitch = span / shape
    # Slightly asymmetric cell centers avoid grazing regular triangulation.
    xy = (uv - uv.min(0)) / pitch - np.array([0.481703, 0.516829])
    depth = v[:, ax] - float(offset)
    hits = list(_intersections(xy, depth, f, shape))
    if not hits:
        raise ValueError('No master projection sampled. Check the mesh or increase the sampling resolution.')
    rays = np.concatenate([h[0] for h in hits])
    z = np.concatenate([h[1] for h in hits])
    del hits
    order = np.lexsort((z, rays))
    rays, z = rays[order], z[order]
    # A shared edge can produce two copies of the very same surface hit.
    tol = max(1e-9, float(size[ax]) * 1e-8)
    keep = np.r_[True, (rays[1:] != rays[:-1]) | (np.diff(z) > tol)]
    rays, z = rays[keep], z[keep]
    counts = np.bincount(rays, minlength=int(shape.prod()))
    occupied = counts > 0
    unknown = counts % 2 != 0
    valid = ~unknown[rays]
    # Once odd rays are removed, consecutive pairs delimit solid intervals.
    entry, exit_ = z[valid].reshape(-1, 2).T
    ray = rays[valid][::2]
    pos = np.zeros_like(occupied)
    neg = np.zeros_like(occupied)
    pos[ray[entry > tol]] = True
    neg[ray[exit_ < -tol]] = True
    multi = (counts >= 4) & ~unknown
    union = pos | neg
    total = int(occupied.sum())
    cell_area = float(pitch.prod())
    top = _seam_top(v[:, 2], depth, f) if ax != 2 else float(offset)
    crosses = bool(depth.min() < -tol and depth.max() > tol and np.isfinite(top))
    result = {
        "axis": "XYZ"[ax], "offset": float(offset), "sample_count": total,
        "projected_cmstudio": total*cell_area,
        "crosses_plane": crosses,
        "above_seam_mm": max(0., float(v[:, 2].max())-top) if crosses and ax != 2 else 0.,
    }
    for name, mask in (("positive", pos), ("negative", neg), ("multi", multi),
                       ("risk", union), ("unknown", unknown)):
        n = int(mask.sum())
        result[name+"_pct"] = 100.*n/total
        result[name+"_cmstudio"] = n*cell_area
    result["score"] = result["risk_pct"] + result["unknown_pct"]
    if not result["crosses_plane"]:
        message = 'Parting plane misses the master. Move it.'
    elif unknown.any() and not union.any():
        message = 'Incomplete projection. Check that the mesh is watertight.'
    elif union.any():
        pct = result["risk_pct"]
        amount = f"{pct:.1f}%" if pct >= .1 else "<0.1%"
        message = f"Projected area at risk of undercuts · {amount}. Check how far the silicone must flex"
        if unknown.any():
            message += '. Part of the projection is uncertain.'
    else:
        message = 'No obvious undercuts found. Test release.'
    result["message"] = message
    return result


def suggest(v, f, axes=("X", "Y"), offset=0., resolution=112):
    """Pick the lowest obstructed/unknown footprint among candidate normals."""
    choices = [analyze(v, f, a, offset, resolution) for a in axes]
    if not choices:
        raise ValueError('Specify at least one candidate split axis.')
    return min(choices, key=lambda r: (not r["crosses_plane"], r["score"],
                                       r["multi_pct"], r["risk_cmstudio"]))
