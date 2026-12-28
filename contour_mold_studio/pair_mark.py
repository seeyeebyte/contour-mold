# SPDX-License-Identifier: GPL-3.0-or-later
"""Recess a mirrored mark in the lower sealing land of each rubber half."""
import numpy as np


def _fit(spec, s, art):
    x, y = float(spec['X']), float(spec['Y'])
    margin = max(.8, float(getattr(s, 'mark_margin', .8)))
    from . import arc
    if arc.enabled(s):art=arc.curve(art,arc.amount(min(24.,s.mark_width),2*x))
    centre = -y + 2.9
    width = min(24., float(getattr(s, 'mark_width', 24.)), 2*(x-2.))
    depth = min(.50, float(getattr(s, 'mark_depth', .50)))
    if depth <= 0 or 2*y < 5.8+margin:
        raise ValueError('Too little space at the lower edge')
    # Both parts use the same conservative key radius, including socket play.
    # This keeps width and position independent of side and cavity geometry.
    keys = np.asarray(spec.get('keys', ()), float).reshape(-1, 4)
    rails = np.asarray(spec.get('rails', np.zeros(len(keys))), float)
    play = float(spec.get('play', 0.))
    for kind, xy, faces, edges in art:
        w, h = np.ptp(xy, axis=0)
        if min(w, h) <= 0:
            continue
        upper = min(width, (5.8-2*margin)*w/h)
        if upper <= 0:
            continue
        lo, hi = 0., upper
        for _ in range(18):
            test = (lo+hi)/2
            d = np.abs(keys[:, :2]-[0., centre])-[test/2, test*h/(2*w)]
            d[:, 1] -= rails
            if np.any(np.linalg.norm(np.maximum(d, 0.), axis=1) <
                      keys[:, 2]+play+margin+.03):
                hi = test
            else:
                lo = test
        span = upper if upper-lo < .0002 else np.floor(lo*100.)*.01
        height = span*h/w
        if min(span, height) < 1.45:
            continue
        p = xy-(xy.min(0)+xy.max(0))*.5
        p = p*(span/w)+[0., centre]
        return (0., kind, p, faces, edges,
                [0., centre, 0., span, height, depth]), margin
    raise ValueError('Widen the silicone border or use smaller keys.')


def _check_land(v, f, meta, margin):
    """Reject any cavity, vent, key or outside wall reaching the protected box."""
    _, y, _, w, h, depth = meta
    # Square clearance inside the reserved band, with conservative Z clearance
    # below a possible overhanging cavity. Ignore the flat mating surface itself.
    centre = np.array([0., y])
    half = np.array([w, h])*.5 + margin/np.sqrt(2.)
    for i in range(0, len(f), 32768):
        tri = v[f[i:i+32768]]
        z = tri[:, :, 2]
        keep = ((np.max(np.abs(z), axis=1) > .00001) &
                (z.min(1) < depth+margin) & (z.max(1) > -.1))
        p = tri[keep, :, :2]-centre
        if not len(p):
            continue
        p = p[((p.min(1) < half) & (p.max(1) > -half)).all(1)]
        if not len(p):
            continue
        # Complete the 2D triangle/rectangle separating-axis test. A broad
        # triangle near a round pad can have a misleading bounding box.
        edges = np.roll(p, -1, axis=1)-p
        normals = edges[:, :, ::-1]*[-1., 1.]
        radius = np.abs(normals) @ half
        projections = np.einsum('bij,bkj->bik', normals, p)
        separate = ((projections.min(2) > radius) |
                    (projections.max(2) < -radius))
        if np.any(~separate.any(1)):
            raise ValueError('Lower edge too close to the cavity, outer rim or keys. Thicken the silicone.')


def run(ctx, spec, s, gel, side):
    # A coplanar boolean can create a sliver where an edge of the artwork
    # meets a long face of the tray. Retry wholly inside the reserved band.
    result, note = _stamp(ctx, spec, s, gel, side, 0.)
    if note.startswith('Logo skipped') and 'thin faces' in note.casefold():
        for offset in (.035, -.035, .09, -.09):
            result, note = _stamp(ctx, spec, s, gel, side, offset)
            if not note.startswith('Logo skipped'):
                break
    return result, note


def _stamp(ctx, spec, s, gel, side, offset):
    """Return (silicone mesh, note). A failed or disabled mark keeps the input."""
    if not getattr(s, 'use_mark', False):
        return gel, ''
    from . import (adaptive, branding, check_solid, connected, data_arrays,
                   release_tmp, signed_volume)
    from .split import _mm_boolean

    tool = result = None
    try:
        if side not in (-1, 1):
            raise ValueError('Invalid orientation for silicone half')
        # The shapes from branding.planar are already mirrored. FACES turns
        # both gels over about Y; an extra side-specific flip would reverse B.
        art = branding.obtain(ctx, s, getattr(s, 'mark_object', None))
        sol, margin = _fit(spec, s, art)
        meta = sol[-1]
        _, _, _, w, h, depth = meta
        if offset:
            if h*.5 + abs(offset) + margin > 2.9:
                raise ValueError('Not enough clearance below the logo')
            sol[2][:, 1] += offset
            meta[1] += offset
        v, f = data_arrays(gel)
        _check_land(v, f, meta, margin)
        tool = branding.extrude(sol, -.08, depth)
        expected = signed_volume(*data_arrays(tool))*depth/(depth+.08)
        if not np.isfinite(expected) or expected < .001:
            raise ValueError('Logo volume too small')
        result = _mm_boolean(gel, tool, 'DIFFERENCE')
        if not len(result.polygons):
            raise ValueError('Engraving failed to produce a solid')
        result = adaptive.straighten(result)
        vv, ff = data_arrays(result)
        check_solid(vv, ff, 'Silicone with logo')
        removed = signed_volume(v, f)-signed_volume(vv, ff)
        if abs(removed-expected) > max(.0015, expected*.0005):
            raise ValueError('Logo not fully seated on the mating face')
        if (not connected(result) or len(np.unique(vv, axis=0)) != len(vv)
                or adaptive.folded(vv[ff], ff)):
            raise ValueError('Logo outline creates thin faces. Adjust width or artwork.')
        label = s.mark_text.strip() if s.mark_source == 'TEXT' else 'Custom artwork'
        note = f'{label} engraved at {w:.1f} × {h:.1f} mm, depth {depth:.2f} mm'
        release_tmp(gel)
        return result, note
    except Exception as exc:
        release_tmp(result)
        return gel, 'Logo skipped · '+str(exc)
    finally:
        release_tmp(tool)
