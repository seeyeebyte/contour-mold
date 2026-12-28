# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare actual two-sided height fields before cutting solids.

Minimise estimated volume subject to two horizontal coverage goals. These
are adjustable layout targets, not allowable stresses or material ratings.
"""
import math
import numpy as np
from . import arc
from . import ribs, releasecheck, wrap_keys


def _shape(q):
    # Use the convex land, including the registration and logo allowance.
    # For each x-column the inside of a convex polygon is one interval.
    return np.maximum(2,np.ceil(q.max(0)).astype(int)+2)


def _mask(border,dims):
    x,y=np.ogrid[:dims[0],:dims[1]]
    lo=np.full_like(x,-np.inf,dtype=float)
    hi=np.full_like(x,np.inf,dtype=float)
    for a,b in zip(border,np.roll(border,-1,axis=0)):
        u,v=b-a
        if abs(u)<1.e-11:continue
        z=a[1]+(x-a[0])*(v/u)
        if u>0:np.maximum(lo,z,out=lo)
        else:np.minimum(hi,z,out=hi)
    mask=(x>=border[:,0].min())&(x<=border[:,0].max())&(y>=lo)&(y<=hi)
    mask[tuple(np.rint(border).astype(int).T)]=True
    return mask


def projection(xy,f,o,step):
    uv=(xy-o)/step
    dims=_shape(uv)
    hit=np.zeros(dims,bool)
    hit[tuple(np.rint(uv).astype(int).T)]=True
    for idx,_ in releasecheck._intersections(uv,xy[:,1],f,dims):
        hit.ravel()[idx]=True
    return np.argwhere(hit)


def reach(hits,plane,border):
    """All inputs on the same raster. Test the part plus the entire lip."""
    # The skirt can extend past the original raster margin.
    lo=np.floor(border.min(0)).astype(int)-1
    lo=np.minimum(lo,np.minimum(hits.min(0),plane.min(0)))
    border=border-lo
    hits=hits-lo
    pts=plane-lo
    dims=np.maximum(_shape(border),np.maximum(hits.max(0),pts.max(0))+1)
    a,b=np.ogrid[:dims[0],:dims[1]]
    d=np.full(dims,np.inf)
    for row in np.unique(pts[:,0]):
        x=pts[pts[:,0]==row,1]
        dy=((b-x[:,None])**2).min(0)
        np.minimum(d,(a-row)**2+dy[None,:],out=d)
    return math.sqrt(float(d[tuple(hits.T)].max())),math.sqrt(float(d[_mask(border,dims)].max()))


def _choices(seed,short,dense=True):
    # Tuples are vertical count, horizontal count, perimeter, inset in mm.
    a,b=seed
    options=[(1,1,False,0.),(1,1,True,0.),(2,2,False,0.),
             (1,2,False,0.),(2,1,False,0.),(a,b,False,0.),
             (max(1,a-1),max(1,b-1),True,0.),
             (a,min(8,b+1),False,0.),(min(8,a+1),b,False,0.),
             (min(8,a+1),min(8,b+1),False,0.),(a,b,True,0.)]
    # Try inset perimeters too. Keeping the bead away from the thin outboard
    # ledge can save material around the full circumference.
    setback=float(min(16,max(1,round(short*.09))))
    for gap in (round(.7*setback,1),setback):
        options.extend([(1,1,True,gap),(max(1,a-1),max(1,b-1),True,gap)])
    if short>110.:
        for fraction in (.08,.10,.12):
            options.append((1,1,True,min(30.,float(round(fraction*short)))))
    if not dense:
        # A crossed perimeter has four open bays. Never stack a dense
        # waffle on it unless the operator explicitly requests that option.
        options=[q for q in options if max(q[:2]) <= (1 if q[2] else 2)]
    return list(dict.fromkeys(options))


def _edge(h,o,step,land):
    mask=h>land+.001
    idx=np.flatnonzero(mask.any(1))
    left=mask[idx].argmax(1)
    right=mask.shape[1]-1-mask[idx,::-1].argmax(1)
    tips=np.vstack((np.c_[idx,left],np.c_[idx,right]))
    return o+step*np.vstack((tips+[-1,-1],tips+[1,-1],tips+[-1,1],tips+[1,1]))


def plan(bases,plates,f,step,gel,wall,land,s,gates,seed,volume):
    from . import wrap
    # One horizontal coverage goal for both the part and the whole sheet.
    target=float(s.wrap_target) or min(36.,max(10.,gel*4.))
    prepared=[]
    for base,v in zip(bases,plates):
        h,peak,o,k,r=base
        prepared.append((projection(v[:,:2],f,o,step),{}))
    options=[]
    dense=bool(getattr(s,'wrap_dense',False))
    port_floor=max(base[4] for base in bases)+1.1*step+min(1.65,wall*.55)/1.65
    for cols,rows,halo,inset in _choices(seed,float(np.ptp(plates[0][:,:2],axis=0).min()),dense):
        amount=-volume
        outline=[]
        faces=[]
        try:
            for (base,v,aux,sign) in zip(bases,plates,prepared,(1,-1)):
                raw,peak,o,k,r=base
                trial=raw.copy()
                ribs.add(trial,peak,o,step,v,k,r,wall,land,gel,(cols,rows),halo,aux[1],inset)
                top=trial>trial.max()-.00006
                # Only count points that participate in a real bearing patch.
                quads=top[1:,1:]&top[:-1,:-1]&top[1:,:-1]&top[:-1,1:]
                if not quads.any():raise ValueError('No continuous contact with the table')
                corners=np.zeros_like(top)
                for a,b in ((0,0),(1,0),(0,1),(1,1)):
                    corners[a:a+quads.shape[0],b:b+quads.shape[1]]|=quads
                faces.append((np.argwhere(corners),o,sign,aux[0]))
                amount+=float((trial-land).sum(dtype=float))*step*step
                outline.append(_edge(trial,o,step,land)*[sign,1.])
            ring=wrap.boundary(np.vstack(outline),max(.65,.5*step))
            spec=wrap_keys.plan(ring,float(s.pair_key),float(s.pair_play),s.use_mark,gates,arc.enabled(s))
            rim=spec['seam']
            amount+=land*abs(float(rim[:,0]@np.roll(rim[:,1],-1)-rim[:,1]@np.roll(rim[:,0],-1)))
            if amount<=0:continue
            far=whole=0.
            for pts,o,sign,hit in faces:
                core,all_pts=reach(hit,pts,(rim*[sign,1.]-o)/step)
                far=max(far,step*core)
                whole=max(whole,step*all_pts)
        except ValueError:
            continue
        options.append(dict(cols=int(cols),rows=int(rows),edge=bool(halo),inset=float(inset),
                            part=round(far,2),all_mm=round(whole,2),ml=round(amount/1000.,2)))
    if not options:raise ValueError('No room for ribs. Choose Cross or reduce the inlet diameter.')
    def order(q):
        limit=max(q['part'],q['all_mm'])
        # If no layout meets both, minimise the worst relative miss first.
        # A flat rib cannot enter the pour opening. Do not add ribs to
        # chase the unavoidable radius and taper clearance at the sprue.
        excess=max(0.,limit-max(port_floor,target))
        return (round(excess/step),q['ml'],q['part'],limit)
    options.sort(key=order)
    best=options[0]
    return (best['cols'],best['rows']),best['edge'],best['inset'],target,options
