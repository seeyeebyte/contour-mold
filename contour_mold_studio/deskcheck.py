# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only checks on finished wrap meshes in tray-local mm.

The support test uses static geometric centroids (uniform equal densities).
The port test checks vertical access, not air or fluid flow. Grip refers to
a continuous rectangular landing, not the force rating of a physical clamp.
"""
import json
import numpy as np
from . import data_arrays

_EPS = 6.e-5  # float32 geometry, coordinates up to a few hundred mm


def _cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def _mass(t):
    # Signed tetrahedra with a common apex at the origin. Only XY moments
    # are needed, and faces in the parting plane contribute exactly zero.
    w = np.einsum('ij,ij->i', np.cross(t[:, 0], t[:, 1]), t[:, 2])/6.
    return np.array([w.sum(), *(w @ t[:, :, :2].sum(1)*.25)])


def _above(t):
    """Clip at Z=0 for the exact mass and first moments of a product half."""
    z = t[:, :, 2]
    out = _mass(t[z.min(1) >= 0])
    cut = t[(z.min(1) < 0) & (z.max(1) > 0)]
    for n in (1, 2):
        a = cut[(cut[:, :, 2] > 0).sum(1) == n]
        if not len(a):
            continue
        i = np.argmax((a[:, :, 2] > 0) == (n == 1), axis=1)
        p, q, r = a[np.arange(len(a))[:, None], (i[:, None]+np.arange(3)) % 3].transpose(1, 0, 2)
        def edge(v):
            return p+(v-p)*(p[:, 2]/(p[:, 2]-v[:, 2]))[:, None]
        corner = _mass(np.stack([p, edge(q), edge(r)], axis=1))
        out += corner if n == 1 else _mass(a)-corner
    return out


def _product(spec, i, board):
    source = spec.get('_master')
    result = np.zeros(3)
    if source is not None:
        v, f = source
        side = 1-2*i
        if spec['axis'] == 'X':
            p = v[:, [1, 2, 0]].astype(float)
        else:
            p = v[:, [0, 2, 1]].astype(float)
            p[:, 0] *= -1
        p[:, 2] -= float(spec.get('offset', 0.))
        p *= [side, 1., side]
        for j in range(0, len(f), 64000):
            result += _above(p[f[j:j+64000]])
    else:
        # Export recheck: the original model might no longer exist. The
        # positive board relief is a proxy (also contains its lip and keys).
        result = _above(board)
        if 'halves' in spec and result[0] > 0:
            result *= float(spec['halves'][i])/result[0]
    if not np.isfinite(result).all() or result[0] <= 0:
        raise ValueError('Cannot locate the center of gravity when filled. Check the parting plane and original model.')
    return result


def _landing(t, z, step, name):
    if abs(float(t[:, :, 2].max()) - z) > _EPS:
        raise ValueError(name+' '+'· support height mismatch. Regenerate with the current settings.')
    q = t[(np.abs(t[:, :, 2]-z) <= _EPS).all(1), :, :2]
    area = .5*_cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0])
    q, area = q[area > 0], float(area[area > 0].sum())
    if area <= max(1., 4*step*step):
        raise ValueError(name+' '+'· too little support area. Reduce the inlet diameter or change the split axis.')
    # The exposed landing can have gaps at a port. Only actual triangles
    # count towards the bearing area. Their convex hull bounds static support.
    pts = np.unique(q.reshape(-1, 2), axis=0).tolist()
    def half(items):
        h = []
        for p in items:
            while len(h) > 1:
                a, b = h[-2], h[-1]
                if (b[0]-a[0])*(p[1]-a[1]) > (b[1]-a[1])*(p[0]-a[0]):
                    break
                h.pop()
            h.append(p)
        return h[:-1]
    hull = np.array(half(pts)+half(pts[::-1]))
    if len(hull) < 3:
        raise ValueError(name+' '+'· support surface too narrow. Move the parting plane.')
    edges = np.roll(hull, -1, 0)-hull
    return area, hull, edges/np.linalg.norm(edges, axis=1)[:, None]


def _margin(land, m, step, name):
    if m[0] <= 0 or not np.isfinite(m).all():
        raise ValueError(name+' '+'· invalid volume. Cannot check support.')
    d = float(_cross(land[2], m[1:]/m[0]-land[1]).min())
    if d <= max(.01, .5*step):
        raise ValueError(name+' '+'· center of gravity near or beyond the support edge. Change the split axis or reduce the inlet diameter.')
    return d


def _overlap(tri, bounds):
    """Area within a rectangle by four half-plane clips in the XY plane."""
    pts = tri
    for i, x in enumerate(bounds):
        q = []
        axis = i//2
        if not pts:
            return 0.
        a = pts[-1]
        for b in pts:
            da, db = a[axis]-x, b[axis]-x
            if (da < 0.) != (db < 0.):
                u = da/(da-db)
                q.append((a[0]+u*(b[0]-a[0]), a[1]+u*(b[1]-a[1])))
            if (db >= 0. and i % 2 == 0) or (db <= 0. and i % 2 == 1):
                q.append(b)
            a = b
        pts = q
    return abs(sum(p[0]*pts[k-1][1]-p[1]*pts[k-1][0] for k, p in enumerate(pts)))*.5


def _index(t):
    # Reuse XY bounds for all rectangular checks and port tests on this mesh.
    a, b, c = t[:, 0, :2], t[:, 1, :2], t[:, 2, :2]
    return t, np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)


def _region(index, lo, hi):
    t, lower, upper = index
    use = ((lower[:, 0] < hi[0]) & (upper[:, 0] > lo[0]) &
           (lower[:, 1] < hi[1]) & (upper[:, 1] > lo[1]))
    return t[use]


def _pads(index, bounds, bottom, top, name):
    # Every point of the grip rectangle must be covered on both planes.
    # No other surface is allowed to cut through its interior.
    lo, hi = np.array(bounds[::2]), np.array(bounds[1::2])
    q = _region(index, lo, hi)
    areas = np.zeros(3)
    a = _cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0])
    ids = np.full(len(q), 2)
    ids[(a < 0) & (abs(q[:, :, 2]-bottom) <= _EPS).all(1)] = 0
    ids[(a > 0) & (abs(q[:, :, 2]-top) <= _EPS).all(1)] = 1
    for k, face in zip(ids, q[:, :, :2].tolist()):
        areas[k] += _overlap(face, bounds)
    if np.max(abs(areas-[np.prod(hi-lo), np.prod(hi-lo), 0.])) > _EPS*(hi-lo).sum():
        raise ValueError(name+' '+'· poor tab contact or misaligned plate and cover. Change the split axis or disable clamp tabs.')


def _bore(cover, gel, ports, name, bearing):
    if not len(ports):
        raise ValueError(name+' '+'· no inlet. Check the split axis.')
    for i, (x, y, r, z) in enumerate(ports):
        label = name+' '+('vent %d' % i if i else 'inlet')
        xy = np.array([x, y])
        q = _region(cover, xy-r-.01, xy+r+.01)
        a = q[:, :, :2]-xy
        d = np.roll(a, -1, 1)-a
        side = _cross(a, d)
        # The closest projected triangle point is on an edge, unless a
        # triangle contains the centre. Include vertical faces and slivers.
        inside = (side > 0).all(1) | (side < 0).all(1)
        u = -(a*d).sum(2)/np.maximum((d*d).sum(2), 1.e-30)
        dist = np.linalg.norm(a+d*np.clip(u, 0., 1.)[:, :, None], axis=2)
        sides = 32 if i else 64
        clear = r*np.cos(np.pi/sides)
        if not len(q) or inside.any() or dist.min() < clear-_EPS:
            raise ValueError(label+' '+'· blocked above. Change the split axis or adjust the inlet diameter.')
        # Verify a real bore wall on every side, not just empty space.
        rim = q[abs(np.linalg.norm(a, axis=2)-r) <= _EPS]
        if len(rim) < 4 or (np.ptp(rim[:, :2], axis=0) < 1.95*r).any():
            raise ValueError(label+' '+'· incomplete rim. Adjust the inlet diameter or shell thickness.')
        # A clear hole must also have enough lip height to pour up to
        # the entire landing. Use each corner of the actual polygonal bore.
        angle = np.arctan2(rim[:, 1]-y, rim[:, 0]-x)
        corners = np.rint((angle-angle[0])*sides/(2*np.pi)).astype(int) % sides
        upper = np.full(sides, -np.inf)
        np.maximum.at(upper, corners, rim[:, 2])
        # Low backup holes must retain the full fill height too, even if
        # the silicone rests inside a hard case instead of on its own feet.
        required=max(z,ports[0][3],bearing if bearing is not None else 0.)
        if upper.min() <= required+_EPS:
            raise ValueError(label+' '+'· rim too low to fill the mold. Thicken the shell or change the split axis.')
        # The ray down the open bore must actually reach the silicone.
        g = _region(gel, xy-_EPS, xy+_EPS)
        p = g[:, :, :2]-xy
        b = _cross(p, np.roll(p, -1, 1))
        hit = ((b >= -1.e-9).all(1) & (b.sum(1) > 1.e-10))
        if not hit.any():
            raise ValueError(label+' '+'· no opening into the silicone cavity. Move the parting plane.')
        weights = np.roll(b[hit], -1, axis=1)
        h = float(((weights*g[hit, :, 2]).sum(1)/weights.sum(1)).max())
        if abs(h-z) > .01:
            raise ValueError(label+' '+'· cavity height mismatch. Adjust the parting plane.')
        if not i and bearing is not None and h >= bearing-_EPS:
            raise ValueError(label+' '+'· not below the support plane. Reduce the inlet diameter or change the split axis.')



def _surface_span(tri, height, step, source, axis, side, ribs):
    """Approximate the largest in-plane distance from the part projection
    to the actual trimmed rubber contact. No stiffness or load assumption.
    Check shared edges on real flat triangles, not their convex hull.
    """
    face=tri[(np.abs(tri[:,:,2]-height)<=_EPS).all(1),:,:2]
    verts,ids=np.unique(face.reshape(-1,2),axis=0,return_inverse=True)
    if ribs:
        ids=ids.reshape(-1,3)
        # Shared edges identify contiguous top surfaces. Touching corners
        # alone are not a continuous rib.
        edges=np.minimum(ids,np.roll(ids,1,axis=1))*len(verts)+np.maximum(ids,np.roll(ids,1,axis=1))
        order=edges.ravel().argsort()
        e=edges.ravel()[order]
        left=np.flatnonzero(e[1:]==e[:-1])
        parents=np.arange(len(ids))
        a,b=order[left]//3,order[left+1]//3
        while len(a):
            a,b=parents[a],parents[b]
            keep=a!=b
            a,b=a[keep],b[keep]
            np.minimum.at(parents,np.maximum(a,b),np.minimum(a,b))
            while not np.array_equal(parents[parents],parents):
                parents=parents[parents]
        if np.any(parents!=parents[0]):
            raise ValueError('The rib tops are disconnected. Adjust the rib counts or reduce the inlet diameter.')
    if source is None:return None
    from . import choose
    v,f=source
    xy=v[:,[1 if axis=='X' else 0,2]]*[side if axis=='X' else -side,1.]
    o=verts[0]+np.floor((xy.min(0)-verts[0])/step)*step
    ij=np.rint((verts-o)/step).astype(int)
    # The common lip is convex and includes key and logo allowances. Derive
    # it from all of the finished rubber rather than an estimated radius.
    all_xy=tri[:,:,:2].reshape(-1,2)
    extremes=np.unique(all_xy,axis=0).tolist()
    def chain(q):
        hull=[]
        for c in q:
            while len(hull)>1:
                a,b=hull[-2:]
                if (b[0]-a[0])*(c[1]-a[1])>(b[1]-a[1])*(c[0]-a[0]):break
                hull.pop()
            hull.append(c)
        return hull[:-1]
    outline=np.array(chain(extremes)+chain(extremes[::-1]))
    probes=choose.projection(xy,f,o,step)
    core,whole=choose.reach(probes,ij,(outline-o)/step)
    return step*core,step*whole

def audit(parts, spec):
    """Return small, JSON-ready dimensions or raise an actionable ValueError."""
    lugs = json.loads(spec.get('lugs', '[]'))
    cfg = json.loads(spec.get('clip_plan') or '{}')
    ports = json.loads(spec['wrap_ports'])
    foot = bool(spec.get('wrap_foot', False))
    case = bool(spec.get('shell_feet',False))
    step = float(spec.get('wrap_step', .5))
    if len(parts) != 2 or len(ports) != 2:
        raise ValueError('Missing master plate or inlet data. Regenerate both halves.')
    distances=[]
    results = []
    for i, (board, rubber, shell) in enumerate(parts):
        side, name = 1-2*i, 'AB'[i]+' side'
        b, g, c = [v[f] for v, f in map(data_arrays, (board, rubber, shell))]
        cover_index = _index(c)
        if lugs:
            board_index = _index(b)
        for lug in lugs:
            floor = float(spec['floor'])
            x = side*lug['tip']
            u = x-side*lug['dir']*lug['grip']
            y, w = lug['y'], .5*lug['flat_width']
            box = (min(x, u)+_EPS, max(x, u)-_EPS, y-w+_EPS, y+w-_EPS)
            if box[1] <= box[0] or box[3] <= box[2]:
                raise ValueError(name+' '+'· tabs too narrow. Change the split axis.')
            _pads(board_index, box, -floor, 0., name+' '+'Base')
            _pads(cover_index, box, 0., lug['jaw']-floor, name+' '+'rigid shell')
            if cfg and not cfg.get('warning'):
                _clip_path(board_index,cover_index,side,lug,cfg,floor,name)
        height = float(spec['depth'][i]) if foot else None
        _bore(cover_index, _index(g), ports[i], name, None if case else height)
        if foot:
            rub = None if case else _landing(g, height, step, name+' '+'silicone')
            cap = _landing(c, float(spec['cover_depth'][i]), step, name+' '+'rigid shell')
            if case and spec.get('joined_support'):_surface_span(c,float(spec['cover_depth'][i]),step,None,spec['axis'],side,1)
            reach=None if case else _surface_span(g,height,step,spec.get('_master'),spec['axis'],side,spec.get('rib_rows',0))
            if reach is not None:distances.append(reach)
            results.append((rub, cap, _mass(g), _mass(c), _product(spec, i, b)))
    empty, full = [], []
    for i, (rub, cap, gel, shell, product) in enumerate(results):
        name = 'AB'[i]+' side'
        _, _, other, jacket, fill = results[1-i]
        # Reflection across the center of the tray maps the opposing part
        # into the tested base frame. Test upright halves and closed pairs.
        mirror = np.array([1., -1., 1.])
        for land, base, twin in ((rub, gel, other), (cap, shell+gel, other+jacket)):
            if land is None:continue
            empty.append(_margin(land, base, step, name))
            full.append(_margin(land, base+product, step, name))
            empty.append(_margin(land, base+mirror*twin, step, name))
            full.append(_margin(land, base+product+mirror*(twin+fill), step, name))
        empty.append(_margin(cap, shell, step, name+' '+'rigid shell'))
    return dict(max_reach=max((x[0] for x in distances),default=None),max_sheet=max((x[1] for x in distances),default=None),min_margin=min(empty+full, default=None),
                min_area=min((q[0][0] for q in results if q[0] is not None), default=None),
                min_cover_area=min((q[1][0] for q in results), default=None),
                empty_margin=min(empty, default=None), full_margin=min(full, default=None),
                grip=min((float(e['grip']) for e in lugs), default=None),
                jaw=max((float(e['jaw']) for e in lugs), default=None),
                ports=sum(map(len, ports)), estimated_fill=foot and spec.get('_master') is None)

def _clip_path(board,cover,side,lug,cfg,floor,name):
    """Final geometry, not the nominal profile. Check both stacks. The
    lower shell in the closed stack is a reflection of its checked partner.
    The board lip can stop the back of a clip before it grips the cover."""
    from .clipfit import band, _cut
    sign=side*lug['dir']
    y=lug['y'];half=.5*cfg['width']
    deep=cfg['depth'];t=lug['jaw']-floor
    if max(t+floor,2*t)+cfg['clearance']>cfg['opening']+.0001:
        raise ValueError(name+' '+'· clip opening too small')
    tip=lug['dir']*lug['tip']
    projected=[]
    for index in (board,cover):
        x=sign*(tip-deep-2.)
        q=_region(index,(-np.inf if sign<0 else x,y-half-1.1),
                        (x if sign<0 else np.inf,y+half+1.1)).copy()
        q[:,:,0]*=sign
        projected.append(q)
    ends=[float(band(q,1,y-half,y+half)[:,:,0].max()) for q in projected]
    near=ends[1]-deep
    far=max(ends)-deep
    if tip-far<min(6.,deep*.65)-.01:
        raise ValueError(name+' '+'· outer edge blocks the clip spine, reducing jaw contact')
    # Verify actual insertion reach over the full width including both
    # possible front edges. Flat pads must be flush at the mating plane.
    box=(*sorted((sign*(near+_EPS),sign*(tip-_EPS))),y-half+_EPS,y+half-_EPS)
    _pads(board,box,-floor,0.,name+' '+'master plate clip position')
    _pads(cover,box,0.,t,name+' '+'shell clip position')
    for q,stop in zip(projected,ends):
        if float(band(q,1,y-half-.20,y+half+.20)[:,:,0].max())>stop+.45:
            raise ValueError(name+' '+'· clip spine hits the outer edge')
        q=band(q,1,y-half-1.1,y+half+1.1)
        q=_cut(q,0,near-.94,1)
        if q.size and (q[:,:,2].min()<-floor-_EPS or q[:,:,2].max()>t+_EPS):
            raise ValueError(name+' '+'· jaws would hit the shell during insertion')
