# SPDX-License-Identifier: GPL-3.0-or-later
"""Paired continuous flanges, defined in the common parting plane (mm)."""
import numpy as np
from .lugs import _edge

def outline(base, reach):
    # Minkowski sum with a flattened ellipse. Long uncluttered sides with
    # continuous transitions into the ends rather than discrete clip pads.
    e=np.roll(base,-1,0)-base
    n=e[:,::-1]*[1.,-1.]/np.linalg.norm(e,axis=1)[:,None]
    b=(n*base).sum(1)+np.linalg.norm(n*[reach,2.8],axis=1)
    return np.linalg.solve(np.stack((n,np.roll(n,-1,0)),axis=1),
            np.stack([b,np.roll(b,-1)],axis=1)[:,:,None])[:,:,0]

def stations(base,rim,gates,floor,t):
    # Certify rectangular areas on actual mating faces, even on tapered models.
    low,high=base[:,1].min(),base[:,1].max()
    h=high-low
    pairs=[]
    for sign in (-1,1):
        candidates=[]
        for width in (20.,16.,12.,9.,6.):
            if width>=h-4:continue
            for y in np.linspace(low+width*.5+1.,high-width*.5-1.,57):
                y0,y1=y-width*.5,y+width*.5
                tip=min(_edge(rim,sign,np.array([y0,y1])))-.20
                # The innermost obstruction is the furthest vertex on the
                # root of the lip within the jaw's height interval.
                mid=base[(base[:,1]>=y0)&(base[:,1]<=y1),1]
                root=max(_edge(base,sign,np.r_[y0,mid,y1]))+.20
                depth=min(12.,tip-root)
                if depth<7.0:continue
                if any(y1>=start-r and sign*x+r+.3>tip-depth for x,start,end,r in gates):continue
                candidates.append(dict(dir=sign,y=float(y),tip=float(tip*sign),
                   width=width,flat_width=width,grip=float(depth),jaw=float(floor+t)))
        if not candidates:raise ValueError('Continuous flange has insufficient flat area. Extend it or change the split axis.')
        count=max(2,min(8,int(np.ceil(h/72.))))
        for target in np.linspace(low+h*.26,high-h*.26,count):
            eligible=[e for e in candidates if all(q['dir']!=sign or
                       abs(q['y']-e['y'])>(q['width']+e['width'])*.5+1. for q in pairs)]
            if not eligible:continue
            pairs.append(max(eligible,key=lambda e:.65*e['width']+e['grip']-abs(e['y']-target)*.55))
    return pairs

def bridge(a,b,fa,fb,n,rim,t,extended=False):
    # Stitch the stepped return directly to the two cap boundary rings.
    # No unions along coincident planes on the clamp surfaces.
    m=len(a)-1; p=len(b)-1
    a=a[:-1].copy()
    a[-n:,2]=t
    size=len(rim)
    v=np.vstack([a,b[:-1],np.c_[rim,np.full(size,t)],np.c_[rim,np.zeros(size)]])
    f=[fa[:-n],fb[:-n,::-1]+m]
    if extended:
        f.append(_strip(a[-n:,:2],rim,m-n,m+p))
        f.append(_strip(b[-n-1:-1,:2],rim,m+p-n,m+p+size)[:,::-1])
        x=m+p+np.arange(size);y=x+size
        j=np.roll(x,-1);k=np.roll(y,-1)
        f.extend([np.c_[j,x,y],np.c_[j,y,k]])
        return v,np.vstack(f)
    i=np.arange(n)
    for start,end in [(m-n,m+p),(m+p,m+p+n),(m+p+n,m+p-n)]:
        x=start+i;y=end+i
        j=np.roll(x,-1);k=np.roll(y,-1)
        f.extend([np.c_[j,x,y],np.c_[j,y,k]])
    return v,np.vstack(f)

def _strip(inner,outer,idx0,idx1):
    """Triangulate a planar annulus with unmatched ring counts. Boundaries
    are constrained to preserve the exact common edge with each side wall."""
    from mathutils.geometry import delaunay_2d_cdt
    pts=np.vstack([inner,outer])
    ids=np.r_[np.arange(len(inner))+idx0,np.arange(len(outer))+idx1]
    a=np.arange(len(inner));b=np.arange(len(outer))+len(inner)
    edges=np.vstack([np.c_[a,np.roll(a,-1)],np.c_[b,np.roll(b,-1)]])
    xy,_,faces,source,_,_=delaunay_2d_cdt(pts.tolist(),edges.tolist(),[],0,.000006,True)
    if len(xy)!=len(pts) or any(len(group)!=1 for group in source):
        raise ValueError('Flange outlines overlap. Change the clip size.')
    tri=np.array([group[0] for group in source])[np.asarray(faces)]
    x,y=pts[tri].mean(1).T
    def inside(poly):
        x0,y0=poly.T;x1,y1=np.roll(poly,-1,axis=0).T
        height=y[:,None]
        slopes=np.divide(x1-x0,y1-y0,out=np.zeros_like(x1),where=y1!=y0)
        crosses=((y0>height)!=(y1>height)) & (x[:,None]<x0+(height-y0)*slopes)
        return np.logical_xor.reduce(crosses,axis=1)
    return ids[tri[inside(outer)&~inside(inner)]]
