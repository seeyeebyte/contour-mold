# SPDX-License-Identifier: GPL-3.0-or-later
"""Project an evaluated mesh from +Z in mm. Pure NumPy, no scene operations."""
import numpy as np


def project(v, f, step, origin, shape):
    """Vectorized orthographic depth buffer. Keep both windings on open meshes."""
    z = np.full(shape, -np.inf)
    xy = (v[:, :2] - origin) / step
    for i in range(0, len(f), 48000):
        ids = f[i:i+48000]
        tr = xy[ids]
        lo = np.maximum(0, np.ceil(tr.min(1)-1.e-8).astype(np.int32))
        hi = np.minimum(np.array(shape)-1, np.floor(tr.max(1)+1.e-8).astype(np.int32))
        dx, dy = (hi-lo+1).T
        size = np.maximum(0, dx)*np.maximum(0, dy)
        win = np.flatnonzero(size)
        if not len(win):
            continue
        active=win
        # Group projected triangles by their raster footprint to bound memory.
        limits=np.cumsum(size[win],dtype=np.int64)
        start=0
        while start<len(active):
            end=max(start+1,int(limits.searchsorted((limits[start-1] if start else 0)+950000,side="right")))
            win=active[start:end]
            start=end
            a,b,c = tr[win].transpose(1,0,2)
            u,w = (b-a).T
            g,h = (c-a).T
            det = u*h-w*g
            verts = v[ids[win],2]
            weight = size[win]
            q = np.repeat(np.arange(len(win)),weight)
            k = np.arange(len(q)) - (np.cumsum(weight)-weight)[q]
            ix = lo[win,0][q]+k//dy[win][q]
            iy = lo[win,1][q]+k%dy[win][q]
            px = ix-a[q,0]
            py = iy-a[q,1]
            with np.errstate(divide="ignore",invalid="ignore"):
                t = (px*h[q]-py*g[q])/det[q]
                r = (py*u[q]-px*w[q])/det[q]
                ok = (t>=-1.e-7)&(r>=-1.e-7)&(t+r<=1.0000001)&(abs(det[q])>1.e-13)
            if not ok.any():
                continue
            zz = verts[q[ok]]
            heights = zz[:,0]+t[ok]*(zz[:,1]-zz[:,0])+r[ok]*(zz[:,2]-zz[:,0])
            np.maximum.at(z, (ix[ok],iy[ok]), heights)
    return z


def components(a):
    """4-neighbor labelling using row runs, avoiding a Python loop over pixels."""
    row, col = np.where(np.diff(np.pad(a,((0,0),(1,1)))))
    row = row[::2]; starts=col[::2]; ends=col[1::2]
    parent=list(range(len(row)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    j=0
    for i,r in enumerate(row):
        while j<i and (row[j]<r-1 or (row[j]==r-1 and ends[j]<=starts[i])):
            j+=1
        k=j
        while k<i and row[k]==r-1 and starts[k]<ends[i]:
            parent[root(k)]=root(i)
            k+=1
    groups=np.array([root(i) for i in range(len(row))],int)
    lengths=ends-starts
    sizes=np.bincount(groups,weights=lengths)
    labels=np.full_like(a,-1,dtype=np.int32)
    labels[a]=np.repeat(groups,lengths)
    return labels,sizes


def relief(vertices, faces, pitch=.035, min_hole_area=.005, min_back=.10):
    """Return (vertices, triangles) in input space. Inputs are never mutated."""
    v=np.asarray(vertices,float)
    f=np.asarray(faces,np.int32)
    if not (np.isfinite(v).all() and pitch>0 and min_back>0):
        raise ValueError("Expected finite geometry and positive sampling step and backing.")
    size=np.ptp(v[:,:2],axis=0)
    shape=np.ceil(size/pitch).astype(int)+7
    if np.prod(shape)>3500000:
        raise ValueError("Too many samples. Increase the relief spacing.")
    origin=v[:,:2].min(0)+.5*(size-(shape-1)*pitch)
    z=project(v,f,pitch,origin,tuple(shape))
    normal=np.isfinite(z)
    cells=(normal[:-1,:-1].astype(np.uint8)+normal[:-1,1:]+normal[1:,:-1]+normal[1:,1:])>=3
    if not cells.any():
        raise ValueError("No visible front surface. Check the projection direction.")
    outside,areas=components(~cells)
    cells |= (~cells)&(areas[outside]*pitch**2<min_hole_area)
    for _ in range(12):
        a,b,c,d=cells[:-1,:-1],cells[1:,:-1],cells[1:,1:],cells[:-1,1:]
        bad=(a==c)&(b==d)&(a!=b)
        if not bad.any():
            break
        a[bad]=True;b[bad]=True
    else:
        raise ValueError("Projected edges touch at a point. Adjust the relief spacing.")
    labels,area=components(cells)
    if area.sum()-area.max() > 0.005*area.max():
        raise ValueError("The projection has separate islands. Process them individually or choose another direction.")
    cells = labels==area.argmax()
    x,y=np.where(cells)
    stride=shape[1]
    quads=(x*stride+y)[:,None]+np.array([0,stride,stride+1,1])
    used=np.zeros(shape,dtype=bool)
    used.ravel()[quads.ravel()]=True
    # Extend heights at outside corners without smoothing original samples.
    for _ in range(24):
        missing=used&~np.isfinite(z)
        if not missing.any():
            break
        u,w=np.where(missing)
        near=np.array([z[u+i,w+j] for i in (-1,0,1) for j in (-1,0,1) if i or j])
        good=np.isfinite(near)
        z[u,w]=np.where(good,np.where(good,near,0.),0.).sum(0)/np.maximum(1,good.sum(0))
        z[u[~good.any(0)],w[~good.any(0)]]=-np.inf
    if not np.isfinite(z[used]).all():
        raise ValueError("Could not reconstruct the relief boundary.")
    index=np.full(shape,-1,dtype=np.int32)
    n=used.sum()
    index[used]=np.arange(n,dtype=np.int32)
    quads=index.ravel()[quads]
    xy=np.array(np.where(used)).T*pitch+origin
    floor=v[:,2].min()
    h=np.maximum(z[used],floor+min_back)
    a,b,c,d=quads.T
    flip=np.abs(h[a]-h[c])>np.abs(h[b]-h[d])
    quads[flip]=np.roll(quads[flip],1,axis=1)
    top=np.vstack((quads[:,[0,1,2]], quads[:,[0,2,3]]))
    verts=np.vstack((np.c_[xy,h],np.c_[xy,np.full(n,floor)]))
    sides=[]
    for dx,dy,i,j in [(0,-1,0,1),(1,0,1,2),(0,1,2,3),(-1,0,3,0)]:
        at=~cells[x+dx,y+dy]
        old=quads[at]
        k=flip[at].astype(int)
        start,stop=old[np.arange(len(k)),(i+k)%4],old[np.arange(len(k)),(j+k)%4]
        sides.extend([np.c_[stop,start,start+n],np.c_[stop,start+n,stop+n]])
    tris=np.vstack([top,top[:,::-1]+n,*sides]).astype(np.int32)
    return verts,tris
