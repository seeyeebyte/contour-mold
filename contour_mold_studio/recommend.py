# SPDX-License-Identifier: GPL-3.0-or-later
"""Estimate one-face openings and compare centered upright two-part splits.

Coordinates are world millimeters. This is a geometry heuristic for choosing a
starting point, not a test of silicone strain or proof that a casting releases.
Only numpy and the add-on's geometry helpers are used. No scene access.
"""
import numpy as np
from . import adaptive, releasecheck
from .relief import components


def _opening(p, f, embed, resolution=224):
    """Measure contact islands on the actual embedded plane.

    An open ray can also be obstructed higher up, for example by the body
    above a leg. Count these independently instead of subtracting one
    percentage from 100. Ignore intervals completely buried in the base.
    """
    size = np.ptp(p, axis=0)
    shape = np.maximum(16, np.rint(size[:2]*resolution/size[:2].max()).astype(np.int32))
    step = size[:2]/shape
    xy = (p[:, :2]-p[:, :2].min(0))/step - [.481703, .516829]
    z = p[:, 2]-p[:, 2].min()-embed
    hits = list(releasecheck._intersections(xy, z, f, shape))
    if not hits:
        raise ValueError('No base contact detected. Check the model and scale')
    rays, depths = (np.concatenate(t) for t in zip(*hits))
    del hits
    order = np.lexsort((depths, rays))
    rays, depths = rays[order], depths[order]
    tol = max(1.e-9, size[2]*1.e-8)
    keep = np.r_[True, (rays[1:] != rays[:-1]) | (np.diff(depths) > tol)]
    rays, depths = rays[keep], depths[keep]
    counts = np.bincount(rays, minlength=int(shape.prod()))
    valid = counts[rays] % 2 == 0
    entry, exit_ = depths[valid].reshape(-1, 2).T
    visible = exit_ > tol
    ray = rays[valid][::2][visible]
    enter = entry[visible]
    if not len(ray):
        raise ValueError('No closed footprint above the base. Check the mesh and embed depth')
    layers = np.bincount(ray, minlength=len(counts))
    unknown = counts % 2 != 0
    footprint = int(((layers > 0) | unknown).sum())
    opened = np.zeros(len(counts), bool)
    blocked = np.zeros_like(opened)
    opened[ray[enter <= tol]] = True
    blocked[ray[enter > tol]] = True
    _, areas = components(opened.reshape(shape))
    # One isolated sample is not enough to assert a separate opening.
    n = int(np.count_nonzero(areas >= max(3, footprint*.00025)))
    pct = 100./footprint
    return dict(contact=float(areas.max(initial=0)*pct),
                total_contact=float(opened.sum()*pct), contacts=n,
                single_risk=float(blocked.sum()*pct),
                multi=float((layers > 1).sum()*pct),
                single_unknown=float(unknown.sum()*pct),
                contact_cmstudio=float(areas.max(initial=0)*step.prod()),
                footprint_cmstudio=float(footprint*step.prod()))


def recommend(v, f, embed=.035):
    """Return a JSON-ready starting mode and X/Y split normal at offset 0.

    contact is the largest connected opening, total_contact includes all
    openings. single_risk and multi measure overhead obstruction and stacked
    intervals in the automatic single-face orientation. risk is for the
    preferred two-piece axis, even when SINGLE wins. All ratios are percent
    of the respective projected footprint, except occupancy, which measures
    the selected two-piece silhouette against its projected bounding box.
    """
    v, f = np.asarray(v, dtype=float), np.asarray(f)
    embed = float(embed)
    if (v.ndim != 2 or v.shape[1] != 3 or len(v) < 4 or
            f.ndim != 2 or f.shape[1] != 3 or len(f) < 4 or
            f.dtype.kind not in 'iu' or f.min() < 0 or f.max() >= len(v) or
            not np.isfinite(v).all() or not np.isfinite(embed) or embed < 0):
        raise ValueError('Provide a valid triangle mesh and embed depth')
    size = np.ptp(v, axis=0)
    if size.min() <= 0:
        raise ValueError('The master must have thickness')
    # Match the centered frame used by pair.read, without modifying the input.
    v = v - (v.max(0)+v.min(0))*.5
    try:
        flat, basis = adaptive.orient(v, f, True)
    except ValueError:
        # Still measure a hypothetical +Z opening, but do not present a
        # round-bottomed object as an automatically recognized flat back.
        flat, basis = '', np.eye(3)
    p = v @ basis.T
    one = _opening(p, f, embed)
    axes = [releasecheck.analyze(v, f, axis=a, offset=0., resolution=160)
            for a in ('X', 'Y')]
    best = min(axes, key=lambda t: (not t['crosses_plane'], t['score'],
                                    t['above_seam_mm'], t['multi_pct'],
                                    size['XY'.index(t['axis'])]))
    axis = best['axis']
    extent = np.delete(size, 'XY'.index(axis))
    occupancy = min(100., 100.*best['projected_cmstudio']/float(extent.prod()))

    # These cutoffs choose a starting workflow, not a material limit.
    # Retain broad, continuous apertures with mild local curls. Several
    # feet under one body, by contrast, may lock even if they cover most
    # of the footprint. Concave outlines and through-holes alone are fine.
    contact = one['contact']
    single = one['single_risk']
    gaps = one['multi']
    split_feet = one['contacts'] > 1 and (single > .5 or gaps > .1)
    broad = (flat and contact >= 65. and not split_feet and
             single <= 35. and gaps <= 10. and one['single_unknown'] < 1. and
             embed < np.ptp(p[:, 2])*.4)
    reasons = []
    if broad:
        mode = 'SINGLE'
        reasons.append('Largest opening covers %.1f%% of footprint' % contact)
        if single >= .1:
            reasons.append('Possible undercuts %.1f%%. Check peeling clearance' % single)
        else:
            reasons.append('Wide opening suits a one-piece mold')
    else:
        if split_feet:
            reasons.append('Contact areas %d · Largest opening %.1f%%' % (one['contacts'], contact))
        elif not flat:
            reasons.append('No flat back found for a one-piece mold')
        elif one['single_unknown'] >= 1.:
            reasons.append('Incomplete footprint. Check for gaps in the mesh')
        elif embed >= np.ptp(p[:, 2])*.4:
            reasons.append('Embed depth too large for this master')
        else:
            reasons.append('Largest opening covers %.1f%% of footprint' % contact)
        if single >= .1:
            reasons.append('One-piece undercut risk over %.1f%% of footprint' % single)
        # A small rectangular tray leaves room for alignment. For larger
        # parts a sparse silhouette also favors following the outline.
        long = float(size.max())
        if long >= 80. or (long >= 52. and occupancy < 75.):
            mode = 'WRAP'
            reasons.append('Length %.0f mm · Outline fills %.0f%% of box' % (long, occupancy))
        else:
            mode = 'PAIR'
            reasons.append('Length %.0f mm · Try Press Mold' % long)
        if best['unknown_pct'] > 0 or not best['crosses_plane']:
            reasons.append('Incomplete split projection. Check the mesh')
        elif best['risk_pct'] >= .1:
            reasons.append('%s axis · Possible undercuts %.1f%%' % (axis, best['risk_pct']))
    return dict(mode=mode, axis=axis, reasons=reasons,
                risk=float(best['risk_pct']), unknown=float(best['unknown_pct']),
                risk_x=float(axes[0]['risk_pct']), risk_y=float(axes[1]['risk_pct']),
                occupancy=float(occupancy), size=size.tolist(), flat_axis=flat,
                **one)
