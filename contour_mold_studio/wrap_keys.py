# SPDX-License-Identifier: GPL-3.0-or-later
"""Convex sealing skirt, registration pins and an optional recessed mark.

The input is the common outer silhouette of both rubber bodies in side A's
mating plane, in mm. Each local +Z points into its rubber half. For B, reflect
the X coordinates of seam and keys, and reverse the reflected seam winding.
"""
import math
import numpy as np


def _support(points, normals):
    # Bound memory when a dense mesh projection is supplied.
    support = np.full(len(normals), -np.inf)
    for start in range(0, len(points), 2048):
        p = points[start:start+2048]
        support = np.maximum(support, (p @ normals.T).max(0))
    return support


def _smooth_envelope(normals, h):
    # h is a convex support function including strictly positive clearance.
    # Each circular shift corresponds to a rotation. Their weighted Minkowski
    # average stays convex. Correcting by the mean cosine keeps every original
    # support point *inside*, even on a long straight segment.
    delta = 2*math.pi/len(normals)
    sm = h.copy()
    scale = 1.
    for i, w in enumerate((.73, .29, .066, .008), 1):
        sm += w*(np.roll(h, i) + np.roll(h, -i))
        scale += 2*w*math.cos(delta*i)
    sm /= scale
    # Intersect consecutive supporting lines in each normal's local frame.
    along = (np.roll(sm, -1) - sm*math.cos(delta))/math.sin(delta)
    seam = sm[:, None]*normals + along[:, None]*normals[:, ::-1]*[-1., 1.]
    edge = np.roll(seam, -1, 0)-seam
    turn = np.roll(edge, -1, 0)
    if np.min(edge[:, 0]*turn[:, 1]-edge[:, 1]*turn[:, 0]) <= 0:
        raise ValueError('Unstable fitted outline. Check master scale and units.')
    return seam


def plan(outline, size, play=.15, logo=True,channels=(),curve=False):
    """Return a CCW polygon, three (x,y,r,h) pins, and a lower mark box.

    The mark box is (centre_x, centre_y, width, height) in side A coordinates
    or None. Dimensions and the single-sided pin clearance are in mm.
    """
    points = np.asarray(outline, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
            or not np.isfinite(points).all()):
        raise ValueError('The fitted perimeter requires a valid 2D outline')
    size, play = float(size), float(play)
    if not (2. <= size <= 20. and 0. <= play <= 1.):
        raise ValueError('Check the alignment pin diameter and clearance')
    lo, hi = points.min(0), points.max(0)
    centre = (lo+hi)*.5
    half = (hi-lo)*.5
    if half.min() <= 1.e-5:
        raise ValueError('Master projection on the parting plane is too narrow')
    angles = np.arange(160)*(2*math.pi/160)
    normal = np.column_stack((np.cos(angles), np.sin(angles)))
    hull = _support(points-centre, normal)
    # Each centre must clear at least one supporting line by radius + play
    # + a sealing margin. This also handles sloping or strongly tapered sides.
    def reach(axis, sign, lateral, r):
        direction = sign*normal[:, axis]
        active = direction > .01
        span = hull[active] + r + play + 1.18
        span -= lateral*normal[active, 1-axis]
        return float((span/direction[active]).min())

    r = size*.5
    height = min(2.70, max(1.2, size*.335))
    # Three unequal pads cannot seat upside down. Preserve a broad pin triangle
    # even on long, thin or very small silhouettes.
    flanks = []
    for sign, mult, bias in ((-1., 1., -.28), (1., .92, -.22)):
        radius = r*mult
        y = bias*half[1]
        x = sign*max(reach(0, sign, y, radius), radius+play+1.20)
        flanks.append((x, y, radius, height))
    top_r = .82*r
    top_x = .055*half[0]
    if len(channels):
        choices=np.linspace(-.85*half[0],.85*half[0],161)
        for x,y,t,r0 in channels:
            choices=choices[np.abs(choices+centre[0]-x)>top_r+play+r0+1.4]
        if not len(choices):raise ValueError('Sprue overlaps an alignment key. Reduce the sprue or pin diameter.')
        top_x=float(choices[np.argmin(abs(choices-top_x))])
    top_y = max(reach(1, 1., top_x, top_r), top_r+play+1.2)
    for x, y, radius, h in flanks:
        distance = radius + top_r + 2*play + 1.65
        top_y = max(top_y, y + math.sqrt(max(0., distance**2-(x-top_x)**2)))
    keys = np.asarray([(top_x, top_y, top_r, height)] + flanks)
    support = np.maximum(hull + 1.12, (normal @ keys[:, :2].T
                                      + keys[:, 2]+play+1.34).max(1))
    logo_pos = None
    if logo:
        # Keep this band below the complete projection, even if the lower
        # silhouette happens to contain holes or disconnected features.
        width = min(24., max(15., 1.88*half[0]))
        from . import arc
        angle=arc.amount(width,half[0]*2) if curve else 0.
        height_box = width*(.15 + angle*.24) + .12
        upper = -half[1]-1.22
        for x, y, radius, h in keys:
            dx = max(0., abs(x)-width*.5)
            limit = radius+play+1.3
            if dx < limit:
                upper = min(upper, y-math.sqrt(limit**2-dx**2))
        cy = upper - height_box*.5
        bx=np.linspace(-width/2,width/2,55)
        rise=0. if not angle else .68*angle*bx**2/width
        edge=np.c_[bx,cy-height_box*.5+rise]
        support=np.maximum(support,(normal@edge.T).max(1)+1.40)
        logo_pos = (float(centre[0]), float(cy+centre[1]), float(width), float(height_box))
    seam = _smooth_envelope(normal, support) + centre
    keys[:, :2] += centre
    return dict(seam=seam, keys=keys, play=play, logo_pos=logo_pos)


def _artwork(ctx, spec, s, side):
    from . import branding
    x, y, width, height = spec['logo_pos']
    x *= side
    margin = max(.8, float(getattr(s, 'mark_margin', .8)))
    extra = max(0., margin-1.15)
    width = min(width-2*extra, float(getattr(s, 'mark_width', 24.)))
    height -= 2*extra
    depth = min(.5, float(getattr(s, 'mark_depth', .5)))
    if min(width, height, depth) <= 0:
        raise ValueError('Logo padding exceeds the available space')
    art = branding.obtain(ctx, s, getattr(s, 'mark_object', None))
    # Mirror placement only. The artwork is already mirrored.
    from . import arc
    if arc.enabled(s):art=arc.curve(art,arc.amount(width,np.ptp(spec['seam'][:,0])))
    for kind, points, faces, edges in art:
        lo, hi = points.min(0), points.max(0)
        w, h = hi-lo
        if min(w, h) <= 0:
            continue
        scale = min(width/w, height/h)
        if min(scale*w, scale*h) < 1.45:
            continue
        xy = (points-(lo+hi)*.5)*scale + [x, y]
        meta = [x, y, 0., float(w*scale), float(h*scale), depth]
        return (0., kind, xy, faces, edges, meta), margin
    raise ValueError('Not enough room at the bottom. Reduce padding or use a single-line logo.')


def stamp(ctx, mesh, spec, s, side):
    """Engrave the real planar land. On failure retain the original mesh."""
    if spec.get('logo_pos') is None or not getattr(s, 'use_mark', True):
        return mesh, ''
    from . import (adaptive, branding, check_solid, connected, data_arrays,
                   pair_mark, release_tmp, signed_volume)
    from .split import _mm_boolean
    tool = result = None
    try:
        if side not in (-1, 1):
            raise ValueError('Invalid orientation for silicone half')
        sol, margin = _artwork(ctx, spec, s, side)
        x, y, _, w, h, depth = sol[-1]
        v, f = data_arrays(mesh)
        # The shared contact test assumes X=0. Shift only the read-only check,
        # never the actual body or the cutter.
        from . import arc
        if arc.enabled(s):
            pts=sol[2];tri=pts[sol[3]]
            # Check the actual local sweep, including outer strokes.
            cuts=np.linspace(x-w*.5-.0001,x+w*.5+.0001,10)
            for a,b in zip(cuts,cuts[1:]):
                q=tri[(tri[:,:,0].min(1)<b)&(tri[:,:,0].max(1)>a)]
                if not len(q):continue
                l,u=q[:,:,1].min(),q[:,:,1].max()
                pair_mark._check_land(v-[(a+b)/2,0.,0.],f,[0,(l+u)/2,0,b-a,u-l,depth],margin)
        else:pair_mark._check_land(v-[x, 0., 0.] if x else v, f, sol[-1], margin)
        tool = branding.extrude(sol, -.08, depth)
        expected = signed_volume(*data_arrays(tool))*depth/(depth+.08)
        if not np.isfinite(expected) or expected < .001:
            raise ValueError('Logo volume too small')
        result = _mm_boolean(mesh, tool, 'DIFFERENCE')
        if not len(result.polygons):
            raise ValueError('Engraving failed to produce a solid')
        result = adaptive.straighten(result)
        vv, ff = data_arrays(result)
        check_solid(vv, ff, 'Fitted silicone logo')
        removed = signed_volume(v, f)-signed_volume(vv, ff)
        if abs(removed-expected) > max(.0015, expected*.0005):
            raise ValueError('Logo does not fully contact the mating surface')
        if (not connected(result) or len(np.unique(vv, axis=0)) != len(vv)
                or adaptive.folded(vv[ff], ff)):
            raise ValueError('Logo creates thin faces. Adjust the letter width or outline.')
        label = s.mark_text.strip() if s.mark_source == 'TEXT' else 'Custom artwork'
        note = f'{label} engraved at {w:.1f} × {h:.1f} mm, depth {depth:.2f} mm'
        release_tmp(mesh)
        return result, note
    except Exception as exc:
        release_tmp(result)
        return mesh, 'Logo skipped · '+str(exc)
    finally:
        release_tmp(tool)
