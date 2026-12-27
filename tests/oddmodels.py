# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic flat-bottomed, oriented millimetre test meshes. NumPy only."""
import numpy as np


def _finish(points,faces):
    v=np.asarray(points,dtype=float).reshape(-1,3)
    f=np.asarray(faces,dtype=np.int32).reshape(-1,3)
    ids,inv=np.unique(f.ravel(),return_inverse=True)
    v=v[ids];f=inv.reshape(-1,3).astype(np.int32)
    t=v[f]
    if np.einsum('ij,ij->',np.cross(t[:,0],t[:,1]),t[:,2])<0:
        f=f[:,::-1].copy()
    return v,f


def _rings(rows):
    v=np.stack(rows)
    nz,nt=v.shape[:2]
    p=[(k*nt+i,k*nt+(i+1)%nt) for k in range(nz-1) for i in range(nt)]
    f=[face for i,j in p for face in ((i,j,j+nt),(i,j+nt,i+nt))]
    # Both caps are star-shaped around their respective ring centre.
    lo=nz*nt;hi=lo+1;t=(nz-1)*nt
    for i in range(nt):
        j=(i+1)%nt
        f.extend([(lo,j,i),(hi,t+i,t+j)])
    return _finish(np.vstack([v.reshape(-1,3),v[0].mean(0),v[-1].mean(0)]),f)


def _plate(x,y,height,keep=None,periodic=False):
    # A sampled top graph, planar bottom and walls along every exposed edge.
    # keep is a cell mask. Omitting interior cells gives true through holes.
    x,y,z=np.broadcast_arrays(x,y,height)
    upper=np.stack((x,y,z),axis=-1).reshape(-1,3)
    n=len(upper);lower=upper.copy();lower[:,2]=0.
    a=np.arange(n,dtype=np.int32).reshape(x.shape)
    nr,nc=x.shape
    boundary={};f=[]
    for i in range(nr-1+int(periodic)):
        for j in range(nc-1):
            if keep is not None and not keep[i,j]:continue
            k=(i+1)%nr
            p,q,r,s=a[i,j],a[k,j],a[k,j+1],a[i,j+1]
            f.extend([(p,q,r),(p,r,s),(n+p,n+r,n+q),(n+p,n+s,n+r)])
            for u,w in ((p,q),(q,r),(r,s),(s,p)):
                if (w,u) in boundary:del boundary[w,u]
                else:boundary[u,w]=True
    for p,q in boundary:
        f.extend([(q,p,n+p),(q,n+p,n+q)])
    return _finish(np.vstack((upper,lower)),f)


def _grid(n,m):
    return np.meshgrid(np.linspace(-1.,1.,n),np.linspace(-1.,1.,m),indexing='ij')


def shapes():
    """Yield English name, float64 vertex array and outward int32 triangles."""
    pi=np.pi
    a=np.arange(96)*(2*pi/96)
    c,s=np.cos(a),np.sin(a)
    z=np.linspace(0.,63.,58)
    r=np.interp(z,[0,2,8,26,37,45,48,57,59,62,63],[14,16,19,20,17,9,7,7,9,9,8])
    rings=[]
    for h,k in zip(z,r):
        phase=h/63.
        radius=k*(1+(.145-.075*phase)*np.cos(7*a-7.3*phase))
        rings.append(np.c_[radius*c+4.6*phase**2,radius*s+2.4*np.sin(pi*phase),np.full_like(a,h)])
    yield 'TwistedBottle',*_rings(rings)

    rings=[]
    # Pronounced overhang with an eccentric mushroom cap and a narrow waist.
    for h,k in [(0,12),(1.6,13),(5,10),(12,6.4),(18,5.5),(21,6.1),
                (22,11),(22.7,21),(24,27),(26,29),(29,28.6),(32,27.3),
                (36,24),(40,18),(42.6,11),(43.6,6),(44,1.6)]:
        r=k*(1+.035*np.sin(5*a+.07*h))
        shift=4.*np.sin(.5*pi*min(h/24.,1.))
        rings.append(np.c_[r*c+shift,r*s-.08*h,np.full_like(a,h)])
    yield 'MushroomUndercut',*_rings(rings)

    u,v=_grid(97,17)
    theta=u*2.34+.22
    w=1.7+9.5*(1.-u*u)**.72*(1.-.32*u)
    radius=27.+w*v+1.2*np.cos(theta*2.7)
    h=2.2+(1.-.72*v*v)*(8.+3.5*np.cos(3*theta)+5.*(u+.2)**2)
    yield 'RippleCrescent',*_plate(radius*np.cos(theta),radius*np.sin(theta),h)

    u,v=_grid(97,17)
    center=15.*np.sin(pi*u)+3.*np.sin(2*pi*u)
    x=center+v*(6.+2.5*np.cos(1.5*pi*u))
    h=3.1+(1.-.65*v*v)*(9.+5.5*np.cos(2.3*pi*u)+8.*u*u+4.*u)
    yield 'BentRibbon',*_plate(x,39.*u,h)

    a=np.linspace(0,2*pi,108,endpoint=False)[:,None]
    w=np.linspace(0.,1.,14)[None,:]
    outer=26.+4.6*np.cos(6*a+.28)+1.3*np.sin(a)
    inner=11.+1.3*np.cos(3*a+.5)
    r=inner+(outer-inner)*w
    h=3.2+(10.+3.1*np.cos(6*a-.34))*np.sin(pi*(.11+.77*w))**1.4
    yield 'HollowBloom',*_plate(r*np.cos(a),r*np.sin(a),h,periodic=True)

    u,v=_grid(145,17)
    y=4.*np.sin(3.3*u)+v*(7.8-.9*u+np.cos(8*u))
    h=3.8+(1.-.78*v*v)*(49.*np.exp(-((u+.64)/.122)**2)+
          11.*np.exp(-((u-.04)/.23)**2)+29.*np.exp(-((u-.62)/.17)**2))
    yield 'UnequalPeaks',*_plate(55.*u,y,h)

    a=np.linspace(0.,2*pi,56,endpoint=False);rings=[]
    for h,k in [(0,4.8),(.35,5.),(1.1,5.1),(2.1,4.7),(3.,3.3),(3.5,1.1)]:
        r=k*(1.+.10*np.cos(5.*a+.1*h))
        rings.append(np.c_[1.15*r*np.cos(a),r*np.sin(a),np.full_like(a,h)])
    yield 'TinyFloret',*_rings(rings)

    # Two smooth through-eyes. Radial interpolation turns a square mesh
    # boundary into a circle and fades back to the surrounding regular grid.
    u,v=_grid(97,49);u=2*u
    ex=np.where(u>=0,1.,-1.)
    a=u-ex;b=v
    r=np.maximum(np.abs(a),np.abs(b))
    weight=np.clip((.88-r)/(.88-10./24.),0.,1.)
    factor=1.-weight*(1.-r/np.maximum(np.hypot(a,b),1.e-10))
    x=19.*(ex+a*factor)*(1.-.20*v**4)
    y=22.*b*factor
    um=.5*(u[1:,1:]+u[:-1,:-1]);vm=.5*(v[1:,1:]+v[:-1,:-1])
    keep=np.maximum(abs(abs(um)-1),abs(vm))>10./24.
    h=3.4+4.2*(1.-v*v)+3.7*np.exp(-((v-.52)/.19)**2)+11.3*np.exp(-((u/.29)**2+((v+.1)/.50)**2))
    yield 'TwoEyeMask',*_plate(x,y,h,keep=keep)
