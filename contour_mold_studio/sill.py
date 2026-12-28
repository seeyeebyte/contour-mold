# SPDX-License-Identifier: GPL-3.0-or-later
"""Integral spill dam at the wet edge of a flat master. Dimensions in mm.

The same profile cuts the shell and forms the outside of the raised bed.
The wetted side comes from the actual pour volume, never a second offset
of the master. The registration lead-in can have print allowance but the
upper scarf and the horizontal lands remain in nominal contact.
"""
import math
import numpy as np

def choose(dims,s,cavity,master_top):
    from . import data_arrays
    X,Y,R,H=dims
    # Keep the first few layers of extremely shallow reliefs exposed.
    target=min(2.4, .68*s.wall, .48*master_top, .21*H)
    height=max(.4,math.floor((target+.0001)*5)/5)
    # Analytic rounded-rectangle distance, conservative over all triangles
    # intersecting the sill. Include cross-feet, port collars and belt ribs.
    v,f=data_arrays(cavity)
    ids=f[(v[f,2].min(axis=1)<=height+.001)]
    p=np.abs(v[np.unique(ids),:2])-[X-R,Y-R]
    clearance=R-float((np.linalg.norm(np.maximum(0.,p),axis=1)+np.minimum(0.,np.max(p,axis=1))).max())
    # Polygonal corner chords reduce the theoretical space by <= R(1-cos(pi/112)).
    safe=clearance-R*(1.-math.cos(math.pi/112))-.02
    top=min(s.wall-.35,safe-.90)
    # Retain a printable vertical guide at the foot and avoid extending
    # beneath the optional indexing keys. Never cut through a thin sidewall.
    toe_min=max(.76,s.wall-2.15)
    top=max(min(top,safe-.74),min(safe-.74,toe_min+.40))
    run=min(.875*height,top-toe_min)
    if run<.18 or safe-top<.73:
        raise ValueError('No room for the retaining lip. Thicken the shell or shorten the foot span.')
    s.lip_height=height
    s.lip_top=float(top)
    s.lip_run=float(run)

def _loft(dims,rings,name):
    import bpy
    from . import shape
    pts=[];faces=[]
    for inset,h in rings:
        xy=shape(dims,inset)
        n=len(xy);start=len(pts)
        pts.extend((x,y,h) for x,y in xy)
        if not start:faces.append(tuple(reversed(range(n))))
        else:
            for j in range(n):
                k=(j+1)%n
                faces.append((start-n+j,start-n+k,start+k,start+j))
    faces.append(tuple(range(len(pts)-n,len(pts))))
    out=bpy.data.meshes.new(name)
    out.from_pydata(pts,[],faces);out.update()
    return out

def profile(s,allowance):
    # The upper cone seats over 100% of its height. A custom clearance
    # relieves only the lower pilot, tapering to zero at its wet end.
    toe=s.lip_top-s.lip_run
    rings=[(toe+allowance,-s.step)]
    if allowance>1.e-5:
        rings.append((toe+allowance,-min(.8,.75*s.step)))
    rings.extend([(toe,0.),(s.lip_top,s.lip_height)])
    return rings

def cutter(dims,s):
    rings=profile(s,0.)
    rings[0]=(rings[0][0],-s.step-3.)
    return _loft(dims,rings,'CM Studio · scarf seat')

def bed(dims,s,cavity):
    from . import _mm_boolean,release_tmp,adaptive,indexkit,connected,check_solid,data_arrays
    rim=[(-s.land,-s.base-s.step),(-s.land,-s.step)]
    blank=_loft(dims,rim+profile(s,s.fit),'CM Studio · raised bed')
    try:
        out=_mm_boolean(blank,cavity,'DIFFERENCE')
    finally:release_tmp(blank)
    out=adaptive.straighten(indexkit._collapse_roundoff(out))
    check_solid(*data_arrays(out),'Integrated retaining lip')
    if not connected(out):raise ValueError('Retaining lip has isolated areas. Adjust sample spacing or foot span.')
    return out

def master_vertices(me,v,dims,s):
    """Don't tint the integral dam as part of the coral master."""
    hi=v[:,2]>.0001
    # Identify the outer continuous edge of the sill from its known
    # coordinate, then walk only connected above-deck edges. No bounding
    # box approximation (which would miscolor concave and shallow parts).
    from . import shape
    seed=shape(dims,s.lip_top)[0]
    delta=np.max(np.abs(v[:,:2]-seed),axis=1)
    collar=(delta<.001)&(np.abs(v[:,2]-s.lip_height)<.001)
    if not collar.any():return hi
    e=np.empty((len(me.edges),2),dtype=np.int32)
    me.edges.foreach_get('vertices',e.ravel())
    valid=hi&(v[:,2]<=s.lip_height+.0001)
    a,b=e[valid[e].all(1)].T
    # Label connected regions with compact numeric arrays, including
    # high-density sculpts. Component links always decrease in index.
    parents=np.arange(len(v),dtype=np.int32)
    while True:
        a,b=parents[a],parents[b]
        keep=a!=b
        if not keep.any():break
        a,b=a[keep],b[keep]
        np.minimum.at(parents,np.maximum(a,b),np.minimum(a,b))
        while True:
            jump=parents[parents]
            if np.array_equal(jump,parents):break
            parents=jump
    return hi&~np.isin(parents,parents[collar])
