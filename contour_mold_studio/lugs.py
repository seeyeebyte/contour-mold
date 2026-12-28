# SPDX-License-Identifier: GPL-3.0-or-later
"""Matched grip pads on a cover and its board, in local tray millimetres."""
import math
import numpy as np


def _edge(poly, sign, ys):
    """Outermost X at each Y in coordinates pointing out of the chosen side."""
    x, y = poly.T
    xx, yy = np.roll(poly, -1, axis=0).T
    u = ys[:, None]
    use = ((y <= u) & (yy > u)) | ((y > u) & (yy <= u))
    t = np.divide(u-y, yy-y, where=use, out=np.zeros(use.shape))
    return np.where(use, sign*(x+t*(xx-x)), -np.inf).max(axis=1)


def _choose(flange, plate, gates, width, center, target):
    """Keep paired jaws at equal Y. Avoid the top runner and steep corners."""
    ys = center+np.linspace(-width*.5, width*.5, 7)
    score = abs(center-target)*.42
    for direction in (-1, 1):
        f = _edge(flange, direction, ys)
        p = _edge(plate, direction, ys)
        if not np.isfinite(f).all() or not np.isfinite(p).all():
            return math.inf
        if np.any(f+_edge(flange,-direction,ys) < 11.):
            return math.inf
        for x, low, high, r in gates:
            if high+r >= ys[0] and low-r <= ys[-1] and direction*x+r+2. > f.min()-3.:
                return math.inf
        # Prefer an even overhang on both sides, without pulling the two
        # stations together on an oblique model.
        score += .17*np.ptp(p)+.16*np.max(p-f)+.07*(np.max(plate[:, 0]*direction)-p.mean())
    return score


def _profile(flange, plate, direction, y, width, thickness, floor,depth=None):
    # The outer pad is rounded in plan but its two clamping faces stay flat.
    r = min(2.1, width*.16)
    half = width*.5
    ang = np.linspace(0., np.pi*.5, 8)
    left = -half+r*(1.-np.cos(ang))
    middle = np.linspace(-half+r,half-r,max(3,math.ceil((width-2*r)/2.6)+1))
    relative = np.r_[left[:-1],middle,-left[-2::-1]]
    ys = y+relative
    xf = _edge(flange,direction,ys)
    xp = _edge(plate,direction,ys)
    # A chord between two boundary samples can pass inside a convex polygon.
    # Lift the bridge across that entire chord, including the actual corners.
    roots = xf-2.65
    corners = plate[(plate[:, 1] > ys[0]) & (plate[:, 1] < ys[-1])]
    excess = np.zeros_like(xp)
    if len(corners):
        k = np.searchsorted(ys,corners[:, 1])
        delta = direction*corners[:, 0] - np.interp(corners[:, 1],ys,xp)
        np.maximum.at(excess,k,delta)
        np.maximum.at(excess,k-1,delta)
    far = float(np.max(direction*plate[:, 0]))
    bridge = xp+excess+.32
    start = bridge+1.35
    tip = max(float(start.max())+12.25,far+11.8) if depth is None else float(start.max()+depth+1.15)
    outline = tip-r+np.sqrt(np.maximum(0.,r*r-np.maximum(np.abs(relative)-half+r,0.)**2))
    rows = np.c_[ys,roots,bridge,start,outline]
    return dict(dir=int(direction),y=float(y),width=float(width),tip=float(direction*tip),
                jaw=float(floor+thickness),grip=float(tip-start.max()),
                flat_width=float(width-2*r),rows=rows.tolist())


def gauge(land,wall,floor):
    return min(5.4,land+wall-.32,max(3.35,10.5-floor))

def plan(flange,plate,land,wall,floor,gates,cfg=None):
    """Plan A-side tabs. B is reflected by attach. All fields are JSON values."""
    flange=np.asarray(flange,dtype=float)
    plate=np.asarray(plate,dtype=float)
    gates=np.asarray(gates if gates is not None else [],dtype=float).reshape(-1,4)
    lower,upper=float(flange[:,1].min()),float(flange[:,1].max())
    height=upper-lower
    if height<=12.:
        raise ValueError('Master plate too small for clamp tabs.')
    thickness=gauge(land,wall,floor)
    split=(lower+upper)*.5
    gap=min(9.,max(4.,height*.075))
    edge=min(5.,max(2.,height*.053))
    capacity=(height-gap)*.5-edge
    if cfg and not cfg.get('warning'):
        # Retain every usable original pad. The matching ear prints as
        # one piece, so don't change its geometry just to mark the bite.
        def mark(rows):
            for lug in rows:
                lug['flat_width']=cfg['width']
                lug['grip']=cfg['depth']-.1
                lug['entry']=lug['dir']*lug['tip']-cfg['depth']
                lug['tip']-=.1*lug['dir']
            return rows
        try:original=plan(flange,plate,land,wall,floor,gates)
        except ValueError:original=[]
        if original and all(lug['flat_width']>=cfg['width']+1.05 and
                            lug['grip']>=cfg['depth']+1.1 for lug in original):
            return mark(original)
        w=cfg['width']+5.3
        if w<=height-2.*edge:
            total=2 if w<=capacity else 1
            for count in range(total,0,-1):
                centers=[]
                for pos in range(count):
                    near=.5*(gap+w) if count==2 else -(height-w)*.5+edge
                    far=(height-w)*.5-edge
                    sign=(-1,1)[pos] if count==2 else 1
                    choices=split+sign*np.linspace(near,far,27)
                    target=split+sign*height*.219 if count==2 else split
                    costs=[_choose(flange,plate,gates,w,c,target) for c in choices]
                    if min(costs)==math.inf:break
                    centers.append(choices[int(np.argmin(costs))])
                if len(centers)!=count:continue
                out=[_profile(flange,plate,d,y,w,thickness,floor,cfg['depth'])
                     for y in centers for d in (-1,1)]
                cfg['added']=len(out)
                return mark(out)
        cfg['warning']='A full clip will not fit on the tab. Choose a narrower clip.'
    widths=[w for w in (25.,24.,22.,20.,18.,16.,14.,12.) if w<=capacity]
    for width in widths:
        centers=[]
        for sign in (-1,1):
            near=(gap+width)*.5
            far=(height-width)*.5-edge
            choices=split+sign*np.linspace(near,far,13)
            target=split+sign*height*.219
            costs=[_choose(flange,plate,gates,width,c,target) for c in choices]
            if min(costs)==math.inf:
                break
            centers.append(choices[int(np.argmin(costs))])
        if len(centers)==2:
            return [_profile(flange,plate,d,y,width,thickness,floor)
                    for y in centers for d in (-1,1)]
    # On a very small plate, use one opposing pair rather than merging tabs.
    width=min(22.,height-2*edge)
    if width>=9. and np.isfinite(_choose(flange,plate,gates,width,split,split)):
        return [_profile(flange,plate,d,split,width,thickness,floor) for d in (-1,1)]
    raise ValueError('Tabs too close to the sprue. Adjust the sprue or split axis.')


def _pads(lugs,side,cover,wall,floor,root_shift=0.):
    """Skin a row grid. The cover crosses the raised seat on a short bridge.

    At the exposed end the two pads meet on z=0. The ledge is left intact.
    The cover pad and the board both have flat contact with their print bed.
    """
    from . import from_arrays
    vertices=[]
    faces=[]
    for lug in lugs:
        rows=np.asarray(lug['rows'],float)
        if root_shift:
            # Only the buried edge moves. The exposed grip, bridge, height
            # and rim clearance are shared by every attempt and both halves.
            rows=rows.copy()
            rows[:,1]+=root_shift
        n=len(rows)
        sign=side*lug['dir']
        top=lug['jaw']-floor if cover else 0.
        lift=min(.95,.4*wall)+.26
        low=[lift,lift,0.,0.] if cover else [-floor]*4
        start=len(vertices)
        for z in (low,[top]*4):
            for row in rows:
                vertices.extend((sign*u,row[0],h) for u,h in zip(row[1:],z))
        def quad(a,b,c,d):
            if sign<0:
                b,d=d,b
            faces.extend(((a,b,c),(a,c,d)))
        upper=4*n
        for j in range(n-1):
            for i in range(3):
                a=start+4*j+i
                quad(a,a+4,a+5,a+1)
                b=a+upper
                quad(b,b+1,b+5,b+4)
        edge=list(range(4))+list(range(7,4*n,4))+list(range(4*n-2,4*n-5,-1))+list(range(4*n-8,0,-4))
        for i,j in zip(edge,edge[1:]+edge[:1]):
            a,b=start+i,start+j
            quad(a,b,b+upper,a+upper)
    return from_arrays('Clamp tab tool',np.asarray(vertices,float),np.asarray(faces,np.int32))


def _board_prisms(lugs,side,floor):
    """Use the same board footprint with no intermediate coplanar grid edges."""
    from .split import _mm_prisms
    contours=[]
    for lug in lugs:
        rows=np.asarray(lug['rows'],float)
        xy=np.vstack((rows[:,[4,0]],rows[::-1,[1,0]]))
        if side*lug['dir']<0:
            xy=xy[::-1]*[-1.,1.]
        contours.append(xy)
    return _mm_prisms(contours,-floor,0.)


def _join(mesh,cover,lugs,side,wall,floor):
    """Retry only a rejected union, without regenerating either tray."""
    import bpy
    from . import release_tmp
    from .split import _mm_boolean
    from .wrap import _valid
    label='Cover clamp tabs' if cover else 'Master plate clamp tabs'
    shifts=(0.,.41,-.53) if cover else (0.,.41,-.53,None)
    for attempt,shift in enumerate(shifts):
        tool=(_board_prisms(lugs,side,floor) if shift is None
              else _pads(lugs,side,cover,wall,floor,shift))
        try:
            joined=_mm_boolean(mesh,tool,'UNION')
        finally:
            release_tmp(tool)
        # _valid may replace and release the input during planar edge repair.
        # Scope cleanup to this validation and leave existing meshes alone.
        previous=set(bpy.data.meshes)
        previous.discard(joined)
        try:
            return _valid(joined,label)[0]
        except Exception as exc:
            for temp in set(bpy.data.meshes)-previous:
                release_tmp(temp)
            if not isinstance(exc,ValueError) or attempt==len(shifts)-1:
                raise


def attach(board,shell,plan,side,land,wall,floor):
    """Return the joined board and cover. Replace both only on full success."""
    if not plan:
        return board,shell
    from . import release_tmp
    results=[]
    try:
        for mesh,cover in ((board,False),(shell,True)):
            results.append(_join(mesh,cover,plan,side,wall,floor))
    except Exception:
        for mesh in results:
            release_tmp(mesh)
        raise
    release_tmp(board)
    release_tmp(shell)
    return tuple(results)
