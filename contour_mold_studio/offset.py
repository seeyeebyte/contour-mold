# SPDX-License-Identifier: GPL-3.0-or-later
"""Euclidean offset of an evaluated triangle mesh. All dimensions in millimetres."""
import math
import numpy as np
from mathutils.bvhtree import BVHTree

def edges_grid(phi,origin,pitch):
    # Dual cells (surface nets). Each sign change generates a manifold quad
    # except checkerboard face ambiguities, which are detected by the caller.
    shape=np.array(phi.shape)
    offset=np.array([shape[1]*shape[2],shape[2],1])
    low=phi<0
    cell=np.full(phi.size,-1,np.int32)
    quads=[];owners=[];pos=[]
    for k in range(3):
        p=list(np.where(np.diff(low,axis=k)))
        base=p[0]*offset[0]+p[1]*offset[1]+p[2]
        i,j=offset[(k+1)%3],offset[(k+2)%3]
        q=base[:,None]+np.array([0,-i,-i-j,-j])
        a=phi.ravel()[base]
        b=phi.ravel()[base+offset[k]]
        point=np.array(p,dtype=float).T
        point[:,k]+=a/(a-b)
        pos.append(point)
        q[a>0]=q[a>0,::-1]
        quads.append(q)
    q=np.concatenate(quads)
    pts=np.concatenate(pos)
    nodes,ix,count=np.unique(q.ravel(),return_inverse=True,return_counts=True)
    indices=ix.reshape(-1,4)
    V=np.array([np.bincount(ix.ravel(),np.repeat(coord,4))/count for coord in pts.T]).T
    # Keep faces within their incident cells and break coplanar ties consistently.
    v=V*pitch+origin
    lengths=np.sum((v[indices[:,:2]]-v[indices[:,2:]])**2,axis=2)
    flip=lengths[:,0]>lengths[:,1]
    indices[flip]=np.roll(indices[flip],1,axis=1)
    f=np.vstack([indices[:,[0,1,2]],indices[:,[0,2,3]]])
    return v,f

def sample_solid(v,f,tree,origin,pitch,counts):
    nx,ny,nz=counts
    a=np.full((nx,ny,nz),1.e7,np.float32)
    # Include vertices so thin fins and narrow tips are not lost between rays.
    seeds=np.clip(np.rint((v-origin)/pitch).astype(int),0,counts-1)
    a[tuple(seeds.T)]=0
    # Solid along the local vertical axis. Keep all depth intervals.
    vmax_x=np.max(np.abs(v[:,0]))
    zmax=origin[2]+nz*pitch
    for i in range(2,nx-2):
        x=float(origin[0]+i*pitch)
        if abs(x)>vmax_x:continue
        for j in range(2,ny-2):
            y=float(origin[1]+j*pitch)
            z=zmax
            top=None
            for _ in range(96):
                hit,n,_,_=tree.ray_cast((x,y,z),(0.,0.,-1.))
                if hit is None:break
                z=hit.z-.0001
                k=max(0,int(round((hit.z-origin[2])/pitch)))
                if n.z>0:top=k
                if top is not None and n.z<0:
                    a[i,j,k:top+1]=0
                    top=None
                a[i,j,k]=0
                if z<origin[2]:break
    return a

def make_field(v,f,s,phase=0.):
    r=s.gel
    mx=np.max(np.abs(v),axis=0)
    ext=np.array([2*(mx[0]+r),2*(mx[1]+r),mx[2]+r])
    pitch=max(float(s.pitch),float(np.cbrt(np.prod(ext)/6200000.)),np.max(ext)/430.)
    if pitch>r*.52:raise ValueError('Size range too large. Increase the silicone gap or scale down the master.')
    guard=max(.045,.16*pitch*pitch/r)
    target=r+guard
    origin=np.array([-mx[0]-r,-mx[1]-r,0.])-pitch*np.array([4.372+phase,4.183+phase,3.812])
    counts=np.ceil(ext/pitch).astype(int)+10
    bvh=BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)
    a=sample_solid(v,f,bvh,origin,pitch,counts)
    if hasattr(s,'auto_cut'):
        solid=a==0.
        # Detect back-facing overhangs of the actual master independently
        # of its outer jacket. Ignore isolated samples along vertical edges.
        tri=v[f]
        u=tri[:,1,:2]-tri[:,0,:2];w=tri[:,2,:2]-tri[:,0,:2]
        down=.5*(u[:,1]*w[:,0]-u[:,0]*w[:,1])
        s.peel=bool(down[(down>0)&(tri[:,:,2].mean(1)>.35)].sum()>3.)
        del tri,u,w,down
    span=int(np.ceil(target/pitch))+3
    for k in (0,1,2):
        m=np.moveaxis(a,k,0)
        old=m.copy()
        for i in range(1,min(len(m),span+1)):
            np.minimum(m[i:],old[:-i]+i*i,out=m[i:])
            np.minimum(m[:-i],old[i:]+i*i,out=m[:-i])
        del old
    # Refine the entire candidate band using nearest points on actual triangles,
    # rather than normals at vertices or a scaled copy of the bounding box.
    field=np.sqrt(a)*pitch-target
    del a,m
    mask=(np.abs(field)<pitch*2.05)
    ids=np.where(mask)
    coords=np.stack(ids,axis=1)*pitch+origin
    ds=np.fromiter((bvh.find_nearest(tuple(p))[3] for p in coords),np.float32,len(coords))
    field[ids]=ds-target
    # The opening is cut exactly at the platform in the final Boolean.
    base=np.searchsorted(origin[2]+pitch*np.arange(counts[2]),0.)
    field[:,:,1:base]=field[:,:,base:base+1]
    field[:,:,0]=pitch*3.
    if hasattr(s,'auto_cut'):
        # On shallow reliefs the silicone back is thicker than the relief.
        # A straight, full-width throat avoids a small radial lip on removal.
        s.lift=bool(s.release or (s.auto_cut and v[:,2].max()<=s.gel))
        if s.auto_cut and not s.lift:
            # Automatic sectors are axis aligned. Sweep each master's cross
            # section back towards its seam. An exterior cell in the sweep
            # blocks a straight lateral extraction. Feet and ports only add
            # clearance, so deciding before those cuts is conservative.
            x,y=[origin[k]+np.arange(counts[k])*pitch for k in range(2)]
            xy=np.meshgrid(x,y,indexing='ij')
            axes=[0,1] if s.seams=='4' else [0 if s.angle==0 else 1]
            for dim in axes:
                for side in (-1,1):
                    ray=slice(None,None,-side)
                    source=solid.swapaxes(dim,0)[ray]
                    shadow=np.logical_or.accumulate(source,axis=0)[ray].swapaxes(dim,0)
                    side_min=np.abs(xy[1-dim]) if s.seams=='4' else 0.
                    sector=side*xy[dim]>=side_min-pitch*.7
                    if np.any(shadow[:,:,base:] & (field[:,:,base:]>-.2*pitch) & sector[:,:,None]):
                        s.lift=True
                        break
                if s.lift:break
        if s.lift and s.auto_feed:s.flare=0.
        del solid
    if s.release or getattr(s,'lift',False):
        region=field[:,:,1:][:,:,::-1]
        np.minimum.accumulate(region,axis=2,out=region)
    field[np.abs(field)<.0002]=.0002
    return field,origin,pitch

def find_peaks(field,origin,pitch,r):
    # Sort the local roof maxima. Consolidate noise within the same flat crest.
    hit=field<0
    top=hit.shape[2]-1-np.argmax(hit[:,:,::-1],axis=2)
    top[~hit.any(2)]=0
    i,j=np.indices(top.shape)
    a=field[i,j,top]
    b=field[i,j,top+1]
    z=origin[2]+pitch*(top+np.clip(a/(a-b+1.e-12),0.,1.))
    z[top==0]=-1000
    m=z.copy()
    for axis in [0,1]:
        old=m.copy()
        for d in range(1,1+max(1,int(2/pitch))):
            x=old.swapaxes(0,axis);y=m.swapaxes(0,axis)
            np.maximum(y[d:],x[:-d],out=y[d:]);np.maximum(y[:-d],x[d:],out=y[:-d])
    where=np.where((z>=m-.00001)&(z>=r*.72))
    candidates=np.c_[origin[0]+where[0]*pitch,origin[1]+where[1]*pitch,z[where]]
    chosen=[]
    # Prefer the centre of broad, equal-height faces.
    for p in candidates[np.lexsort((np.sum(candidates[:,:2]**2,axis=1),-np.round(candidates[:,2],2)))]:
        if len(chosen)>=16:break
        if all(np.linalg.norm(q[:2]-p[:2])>max(5.,r*.95) for q in chosen):
            if any(abs(q[2]-p[2])<.08 and np.all(z[tuple(np.rint((np.linspace(q[:2],p[:2],16)-origin[:2])/pitch).astype(int).T)]>p[2]-.25) for q in chosen):continue
            chosen.append(p)
    return chosen,z


def _diagonal_cells(field,pitch):
    """Resolve point contacts between separate surface fans in a dual cell.
    A pair of opposite corners of one sign with the other six reversed
    leaves all six faces unambiguous but makes a non-manifold vertex.
    """
    # Pack the eight signs in C index order. Opposite corner numbers sum
    # to seven. Visiting only the eight affected sign patterns is cheap.
    signs=(field<0).astype(np.uint8)
    for axis in (2,1,0):
        q=signs.swapaxes(axis,0)
        signs=(q[:-1]|(q[1:]<<(4>>axis))).swapaxes(axis,0)
    affected=np.zeros(256,dtype=bool)
    for i in range(4):
        key=(1<<i)|(1<<(7-i))
        affected[key]=affected[255-key]=True
    cells=np.argwhere(affected[signs])
    for x,y,z in cells:
        block=field[x:x+2,y:y+2,z:z+2]
        v=block.ravel()
        inside=np.flatnonzero(v<0)
        # Earlier fixes may already have changed this cell. Only grow
        # the envelope, and only along the lowest-cost path in this cell.
        if len(inside)==6:
            a,b=np.flatnonzero(v>=0)
            if a+b!=7:continue
            fill=(a if v[a]<=v[b] else b,)
        elif len(inside)==2 and inside.sum()==7:
            a,b=inside
            fill=min(((a^i,b^j) for i in (1,2,4) for j in (1,2,4) if i!=j),
                     key=lambda pair:v[pair[0]]+v[pair[1]])
        else:continue
        for i in fill:block.flat[i]=-pitch*.17
    return len(cells)

def regularize(field,pitch):
    # Eliminate lattice checkerboards before dual contouring. Always grow the
    # available silicone envelope, never cut toward the master.
    for it in range(18):
        count=0
        for axis in range(3):
            p=field.swapaxes(axis,0)
            low=p<0
            a,b,c,d=low[:,:-1,:-1],low[:,1:,:-1],low[:,:-1,1:],low[:,1:,1:]
            hit=(a==d)&(b==c)&(a!=b)
            for i,j,k in np.argwhere(hit):
                section=p[i,j:j+2,k:k+2]
                if not (np.sum(section<0)==2):continue
                pos=np.unravel_index(np.argmin(np.where(section<0,1.e6,section)),(2,2))
                section[pos]=-pitch*.17; count+=1
        # Repair corner contacts only once all face ambiguities are gone.
        # Any cells changed here will also get the full face check above.
        if not count and not _diagonal_cells(field,pitch):break
    return field
