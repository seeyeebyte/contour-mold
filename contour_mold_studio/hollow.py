# SPDX-License-Identifier: GPL-3.0-or-later
"""Open-bottom cutter for an already fused, engraved base. Local mm only."""
import math
import numpy as np
from mathutils.bvhtree import BVHTree
from .offset import edges_grid, regularize
from .relief import components
from .adaptive import folded

class CannotHollow(ValueError):
    pass

def _interior(v,f,pitch,phase):
    # Sample *all* solid intervals. A wider chamber can be reached through
    # a narrower neck. Never map an unsupported overhang down into the plate.
    lo=v.min(0);hi=v.max(0)
    ext=hi-lo
    origin=lo-pitch*np.array([3.307+phase,3.193+phase,0.])
    origin[2]=0.
    size=np.ceil(ext/pitch).astype(int)+9
    z=pitch*np.arange(size[2])
    inside=np.zeros(size,bool)
    roof=float(hi[2]+2*pitch)
    bvh=BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)
    for i in range(2,size[0]-2):
        x=float(origin[0]+i*pitch)
        for j in range(2,size[1]-2):
            y=float(origin[1]+j*pitch)
            height=roof;upper=None
            for _ in range(128):
                p,n,_,_=bvh.ray_cast((x,y,height),(0.,0.,-1.))
                if p is None:break
                height=p.z-.0001
                if n.z>0:upper=min(len(z),int(math.ceil(p.z/pitch)))
                elif n.z<0 and upper is not None:
                    lower=max(0,int(math.floor(p.z/pitch))+1)
                    if lower<upper:inside[i,j,lower:upper]=True
                    upper=None
                if height<=-.0001:break
    return inside,origin

def _reachable(mask):
    # A run is a contiguous vertical interval. Horizontal neighbours join
    # where two intervals overlap. Only bottom-accessible runs are retained.
    starts=(mask & ~np.pad(mask[:,:,:-1],((0,0),(0,0),(1,0))))
    count=int(np.sum(starts))
    if not count:return np.zeros_like(mask)
    labels=np.cumsum(starts,dtype=np.int32).reshape(mask.shape)
    del starts
    e=[]
    for axis in (0,1):
        a=mask.swapaxes(0,axis);b=labels.swapaxes(0,axis)
        overlap=a[1:]&a[:-1]
        overlap[:,:,1:] &= ~overlap[:,:,:-1]
        e.append((b[1:][overlap],b[:-1][overlap]))
    i,j=(np.concatenate(p) for p in zip(*e))
    parent=np.arange(count+1,dtype=np.int32)
    while len(i):
        u,w=parent[i],parent[j]
        np.minimum.at(parent,np.maximum(u,w),np.minimum(u,w))
        while True:
            p=parent[parent]
            if np.array_equal(p,parent):break
            parent=p
        active=parent[i]!=parent[j]
        i=i[active];j=j[active]
    keep=np.zeros(len(parent),bool)
    keep[parent[labels[:,:,0][mask[:,:,0]]]]=True
    return mask & keep[parent][labels]

def _clearance(inside,origin,pitch,tree,target):
    # Grid EDT picks a narrow band. Actual distances for this band come
    # from the finished, engraved base, excluding its open underside.
    d=np.where(inside,np.float32(1.e7),np.float32(0.))
    steps=int(math.ceil(target/pitch))+3
    for axis in range(3):
        a=d.swapaxes(0,axis);src=a.copy()
        for i in range(1,min(len(a),steps+1)):
            np.minimum(a[i:],src[:-i]+i*i,out=a[i:])
            np.minimum(a[:-i],src[i:]+i*i,out=a[:-i])
        del a,src
    phi=target-np.sqrt(d)*pitch
    query=np.argwhere(inside & (np.abs(phi)<2.2*pitch))
    for start in range(0,len(query),50000):
        q=query[start:start+50000]
        points=(origin+q*pitch).tolist()
        ds=np.fromiter((tree.find_nearest(p)[3] for p in points),np.float32,len(q))
        phi[tuple(q.T)]=target-ds
    # Limit the interpolation error near discontinuities.
    np.clip(phi,-1.6*pitch,1.6*pitch,out=phi)
    return phi

def _certify(v,f,tree,t):
    # For p=sum(a_i*p_i) and any exterior point q, the excess in the
    # weighted squared distances to q is at most longest_edge^2 / 3.
    # Check the lower bound on every triangle, not only grid/mesh vertices.
    ds=np.fromiter((tree.find_nearest(p)[3] for p in v.tolist()),float,len(v))
    t2=(t+.002)**2
    minimum=float(ds.min())**2
    if ds.min()**2 < t2:raise CannotHollow('The cavity leaves less than the specified wall thickness')
    for k in range(0,len(f),50000):
        ids=f[k:k+50000]
        tri=v[ids]
        span2=np.sum((tri-np.roll(tri,1,axis=1))**2,axis=2).max(1)
        minimum=min(minimum,float((ds[ids].min(1)**2-span2/3).min()))
        if minimum < t2:
            raise CannotHollow('Not enough clearance between the cavity and outer surface')
    return math.sqrt(minimum)

def _taper(phi,pitch):
    """Taper the inner ceiling to reduce long unsupported bridges.
    Work downward so a bottom opening can still lead into a wide belly.
    This is a geometric aid, not a printer-specific support guarantee.
    """
    x,y=np.indices(phi.shape[:2],dtype=np.float32)
    above=None
    for k in range(phi.shape[2]-1,-1,-1):
        layer=phi[:,:,k]
        possible=layer<0
        if not possible.any():
            above=None
            continue
        if above is None:
            limit=np.full_like(layer,np.inf)
        else:
            # Propagate a sloped ceiling through neighbouring samples. An
            # implicit cone avoids a stair-step built up from binary slices.
            limit=above.copy()
            for dx,dy in ((1,0),(0,1),(1,1),(1,-1)):
                cost=math.hypot(dx,dy)*pitch
                for sign in (-1,1):
                    other=np.roll(above,(sign*dx,sign*dy),(0,1))
                    np.minimum(limit,other+cost,out=limit)
            limit-=pitch*.82
        # Start a small bridge at the top of each new lobe. Never seed a
        # cavity outside the eroded master or beyond the selected footprint.
        if above is None or np.any(possible & (limit>pitch)):
            labels,area=components(possible)
            seen=set(np.unique(labels[possible & (limit<0)]))
            for j in np.flatnonzero(area):
                if j in seen:continue
                active=labels==j
                i0,i1=np.where(active)
                q=np.argmin((i0-i0.mean())**2+(i1-i1.mean())**2)
                radius=max(1.20,2.8-pitch)
                dz=np.hypot(x[active]-i0[q],y[active]-i1[q])*pitch-radius
                limit[active]=np.minimum(limit[active],dz)
        np.maximum(layer,limit,out=layer)
        above=layer.copy()
        np.minimum(layer,2.4*pitch,out=layer)

def _tool(inside,origin,pitch,tree,thick,bottom,extra,taper):
    target=math.sqrt((thick+.015)**2+1.48*pitch*pitch)+extra*pitch
    phi=_clearance(inside,origin,pitch,tree,target)
    if taper:_taper(phi,pitch)
    # The aperture must exist through a useful depth of positive material.
    k=min(phi.shape[2]-1,max(1,int(math.ceil(min(thick*.6,1.2)/pitch))))
    mouth=np.all(phi[:,:,:k+1]<0,axis=2)
    labels,areas=components(mouth)
    if not len(areas) or areas.max()*pitch*pitch<max(12.,4*thick**2):
        raise CannotHollow('Usable bottom opening too small')
    mouth &= areas[labels]>=max(9.,8./pitch**2)
    phi[:,:,0][~mouth]=np.maximum(phi[:,:,0][~mouth],pitch*.28)
    # Checkerboards are resolved inward only, never closer to the outside.
    phi[np.abs(phi)<.0003]=.0003
    neg=-phi
    regularize(neg,pitch)
    phi=-neg
    keep=_reachable(phi<0)
    if not keep.any():raise CannotHollow('No safe cavity reaches the bottom')
    phi[(phi<0)&~keep]=pitch
    if keep.sum()*pitch**3 < max(45.,10*thick**3):
        raise CannotHollow('Very little material can be removed')
    # Extend only the safe entrance across the base and past its underside.
    pad=int(math.ceil((-bottom+.42*pitch)/pitch))+2
    body=np.pad(phi,((0,0),(0,0),(pad,0)),mode='edge')
    body[:,:,0]=pitch
    ori=origin.copy();ori[2]-=pad*pitch
    vv,ff=edges_grid(body,ori,pitch)
    vv=vv.astype('f4').astype(float)
    return vv,ff

def carve(base,positive,faces,embed,thick,taper=True):
    """Return a fresh mesh and a status dict, or the unchanged mesh on skip."""
    from . import check_solid,connected,from_arrays,release_tmp,data_arrays,signed_volume
    from .split import _mm_boolean
    from .fill import _slab
    lowest=float(np.min(positive[:,2]))
    h=float(np.ptp(positive[:,2])-embed)
    msg='Master too thin or narrow. Kept solid.'
    if h<thick+1.4 or min(np.ptp(positive[:,:2],axis=0))<2*thick+3.:
        return base,dict(hollow_note=msg)
    v,f=data_arrays(base)
    bottom=v[:,2].min()
    top=f[np.max(v[f,2],axis=1)>bottom+.0001]
    tree=BVHTree.FromPolygons(v.tolist(),top.tolist(),all_triangles=True)
    src=positive.copy();src[:,2]-=lowest+embed
    ext=np.ptp(src,0)
    pitch=max(.19,min(.78,thick*.28,ext.max()*.0075),np.cbrt(np.prod(ext)/3000000.),ext.max()/282.)
    oldvol=signed_volume(v,f)
    for phase,extra in [(0.,0.),(.382,.46),(.671,.91)]:
        tool=result=None
        try:
            inside,origin=_interior(src,faces,pitch,phase)
            pts,tris=_tool(inside,origin,pitch,tree,thick,bottom,extra,taper)
            check_solid(pts,tris,'Inner cavity')
            if folded(pts[tris],tris):raise CannotHollow('Cavity faces fold over')
            nearest=_certify(pts,tris,tree,thick)
            tool=from_arrays('CM Studio · Bottom opening cutter',pts,tris)
            # A checkerboard at a grid corner can create a pinched vertex
            # even when all edges have exactly two incident triangles.
            import bmesh
            bm=bmesh.new()
            try:
                bm.from_mesh(tool)
                if not all(x.is_manifold for x in bm.verts):
                    raise CannotHollow('Cutter has tangential contact')
            finally:bm.free()
            result=_mm_boolean(base,tool,'DIFFERENCE')
            rv,rf=data_arrays(result)
            check_solid(rv,rf,'Hollow master plate')
            if not connected(result):raise CannotHollow('Cavity is disconnected')
            removed=oldvol-signed_volume(rv,rf)
            shifted=pts.copy();shifted[:,2]-=bottom
            expected=float(_slab(shifted,tris,np.array([0.,shifted[:,2].max()+1.]))[-1])
            if removed<20. or abs(removed-expected)>max(.005,expected*.00001):
                raise CannotHollow('Cut does not pass through the base')
            # Every wet-side vertex must survive with exactly its original coordinates.
            skin=v[v[:,2]>bottom+.0001]
            after=rv[rv[:,2]>bottom+.0001]
            def keys(x):return np.ascontiguousarray(x.astype('f4')+np.float32(0.)).view('V12').ravel()
            if not np.isin(keys(skin),keys(after)).all():
                raise CannotHollow('Cut changes the exterior of the master or plate')
            floor=rv[np.abs(rv[:,2]-bottom)<.0001,:2]
            original=v[np.abs(v[:,2]-bottom)<.0001,:2]
            def flatkeys(x):return np.ascontiguousarray(x.astype('f4')+np.float32(0.)).view('V8').ravel()
            hole=floor[~np.isin(flatkeys(floor),flatkeys(original))]
            if len(hole)<3:raise CannotHollow('Bottom opening too small')
            centre=(hole.min(0)+hole.max(0))*.5
            entrance=[float(centre[0]),float(centre[1]),float(bottom),float(np.max(np.ptp(hole,0)))]
            export=rv.copy();export[:,2]-=bottom
            if len(np.unique(keys(export)))!=len(rv):
                raise CannotHollow('Cavity contains overlapping vertices')
            export=export.astype('f4').astype(float)
            for k in range(0,len(rf),50000):
                a,b,c=export[rf[k:k+50000]].transpose(1,0,2)
                if np.any(np.linalg.norm(np.cross(b-a,c-a),axis=1)<1.e-11):
                    raise CannotHollow('Cut contains degenerate faces')
            saved=result;result=None
            saved.name='Base + master · Open bottom'
            release_tmp(base)
            return saved,dict(hollow_removed=float(removed*.001),hollow_min=nearest,
                    hollow_pitch=float(pitch),hollow_wall=float(thick),hollow_entrance=entrance)
        except RuntimeError:
            msg='Could not create a stable cavity'
        except ValueError as exc:
            msg=str(exc)
            if msg in ('Very little material can be removed','Usable bottom opening too small'):break
        finally:
            release_tmp(tool);release_tmp(result)
    return base,dict(hollow_note=msg+'. Kept solid.')
