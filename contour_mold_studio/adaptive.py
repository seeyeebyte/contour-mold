# SPDX-License-Identifier: GPL-3.0-or-later
"""Automatic backing, support and pouring geometry. Local coordinates in mm."""
import math
import numpy as np
from types import SimpleNamespace

def orient(v,f,automatic):
    from . import infer_axis,axis_basis
    # Look also for a tilted planar back. Area votes are independent of how
    # many triangles the sculptor used. A back must support the entire mesh.
    t=v[f]
    n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    a=np.linalg.norm(n,axis=1)
    good=a>1.e-10
    if not good.any():raise ValueError('Master has no valid faces.')
    n=n[good]/a[good,None];a=a[good]
    _,rev=np.unique(np.round(n,3),axis=0,return_inverse=True)
    rev=rev.ravel()
    area=np.bincount(rev,weights=a)
    normal=np.stack([np.bincount(rev,weights=a*x) for x in n.T],axis=1)
    tol=max(.001,min(.016,np.ptp(v,axis=0).max()*.00008))
    try:
        axis=infer_axis(v,f);Q=axis_basis(axis)
    except ValueError:axis=None
    best=0.
    if axis:
        p=v@Q[2];best=a[(p[f[good]].max(axis=1)<=p.min()+tol)].sum()
    for k in np.argsort(-area)[:16]:
        if area[k]<=best*1.002:break
        z=-normal[k]/np.linalg.norm(normal[k])
        proj=v@z
        weight=a[(proj[f[good]].max(axis=1)<=proj.min()+tol)].sum()
        if weight<best*1.002 or weight<.0005*a.sum():continue
        x=np.eye(3)[np.argmin(np.abs(z))]
        x=x-z*np.dot(z,x);x/=np.linalg.norm(x)
        best=weight;Q=np.array([x,np.cross(z,x),z]);axis='Auto Flat Back'
    if not axis:raise ValueError('No flat contact face found. Flatten the back of the master first.')
    return axis,Q

def resolve(s,v):
    from . import PARAMS
    a=SimpleNamespace(**{k:(getattr(s,k,False) if k in ('smart_air','banded','index_feet','index_side') else getattr(s,k,2) if k=='belt_count' else getattr(s,k)) for k in PARAMS})
    x,y,h=np.ptp(v,axis=0)
    short=min(x,y);long=max(x,y)
    if a.auto_cut:
        a.seams='4' if h>=min(17.,short*.46) else '2'
        a.angle=45. if a.seams=='4' else (0. if y>=x else 90.)
        a.custom=False
    if a.auto_feed:
        a.port_mode='CENTER'
        a.port=round(min(38.,max(12.,short*.36+4.8),short+2*a.gel-1.),1)
        a.flare=min(3.,a.port*.095)
    else:a.flare=min(a.flare,a.port*.23) if a.port_mode in ("CENTER","CROSS") else 0.
    if a.auto_feet:
        a.arm=round(min(13.,max(4.5,short*.084+.044*h, .135*h), (short+2*a.gel)*.46),1)
        a.reach=87.
    if a.auto_quality:
        a.pitch=max(.3,min(.78,a.gel*.14,max(x,y,h)*.0078))
    # The full contact footprint and wide opening are solved afresh per positive.
    if a.tabs:
        a.ear_t=min(a.ear_t,(short*.5+a.gel+a.wall+.95)*.48)
    from . import skirt
    skirt.configure(a,x,y,h)
    return a

def spans(s,dims):
    X,Y,R,H=dims
    margin=s.wall+.8
    half=s.arm/2.
    xx=min(X-margin,max(half+.6,(X-margin)*s.reach*.01))
    yy=min(Y-margin,max(half+.6,(Y-margin)*s.reach*.01))
    if half+.1>=min(xx,yy):raise ValueError('Feet too wide. Enable automatic foot sizing.')
    return xx,yy,half

def feet(s,dims,external=False):
    from . import rounded
    xx,yy,r=spans(s,dims)
    w=s.wall+.12 if external else 0.
    return (rounded(xx+w,r+w,.85*r+w,12),rounded(r+w,yy+w,.85*r+w,12))

def near_foot(x,y,delta,s,dims):
    xx,yy,t=spans(s,dims)
    for a,b in ((xx,t),(t,yy)):
        rr=t*.85
        if math.hypot(max(0.,abs(x)-a+rr),max(0.,abs(y)-b+rr))<rr+delta:return True
    return False

def feed(x,y,r,low,H,s):
    import bpy
    from . import circle
    # A low, flared mouth followed by a clear cylindrical throat. The taper
    # opens outward and the default parting seams split it into sectors.
    n=96
    small=r-s.flare
    levels=[(low,small)]
    if s.flare>.01:
        start=H-min(max(2.,s.wall+.15),.46*(H-low))
        levels.extend([(start,small),(H,r)])
    levels.append((H+1.3,r))
    verts=[];faces=[tuple(range(n-1,-1,-1))]
    for h,rad in levels:
        idx=len(verts);verts.extend((float(a),float(b),h) for a,b in circle(x,y,rad,n))
        if idx:
            for j in range(n):
                i=idx+j;k=idx+(j+1)%n
                faces.append((i-n,k-n,k,i))
    faces.append(tuple(range(idx,idx+n)))
    me=bpy.data.meshes.new('CM Studio · wide inlet');me.from_pydata(verts,[],faces);me.update()
    return me

def center(v,f):
    t=v[f];w=np.einsum('ij,ij->i',np.cross(t[:,0],t[:,1]),t[:,2])
    return (t.sum(1)*w[:,None]).sum(0)/(4*w.sum())

def validate_support(gel,cavity,H,s,dims):
    from . import data_arrays
    v,f=data_arrays(gel)
    if abs(v[:,2].max()-H)>2.e-4:raise ValueError('Invalid contact surface on the feet.')
    top=v[f[np.all(abs(v[f,2]-H)<.0001,axis=1)]]
    area=np.cross(top[:,1]-top[:,0],top[:,2]-top[:,0])[:,2].sum()*.5
    x,y,w=spans(s,dims)
    # Analytic inner diamond of the cross excludes the vents and shoulders.
    # Both empty and full first moments must project inside that support.
    cx=center(v,f)[:2];cy=center(*data_arrays(cavity))[:2]
    margin=min((1-abs(p[0])/x-abs(p[1])/y)/math.hypot(1/x,1/y) for p in (cx,cy))
    if margin<=0:raise ValueError('Center of mass falls outside the supports. Increase the foot span.')
    return [float(x*2),float(y*2),float(margin),float(area)]

def straighten(me):
    """Swap a shared diagonal when a boolean leaves three collinear points.
    This changes no vertex positions, contact planes or outside shape."""
    from . import data_arrays,from_arrays,release_tmp
    v,f=data_arrays(me)
    bad=False
    for _ in range(6):
        t=v[f]
        norms=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
        span=np.linalg.norm(t-np.roll(t,1,axis=1),axis=2).max(axis=1)
        flat=np.flatnonzero(norms<np.maximum(2.e-11,span*1.25e-5))
        if not len(flat):break
        bad=True
        for i in flat:
            tri=v[f[i]]
            k=int(np.argmax(np.linalg.norm(tri-np.roll(tri,-1,axis=0),axis=1)))
            a,b,c=np.roll(f[i],-k)
            nb=np.flatnonzero((f==b).any(1)&(f==a).any(1))
            nb=nb[nb!=i]
            if len(nb)!=1:continue
            j=nb[0];d=next(int(n) for n in f[j] if n!=b and n!=a)
            if ((f==d).any(1)&(f==c).any(1)).any():continue
            # Do not turn an already sound skinny hinge into a different surface.
            n1=np.cross(v[d]-v[a],v[c]-v[a])
            n2=np.cross(v[d]-v[c],v[b]-v[c])
            if min(np.linalg.norm(n1),np.linalg.norm(n2))<max(2.e-11,norms[i]*2) or np.dot(n1,n2)<=0:continue
            f[i]=(a,d,c);f[j]=(c,d,b)
    if bad:
        new=from_arrays(me.name+' · repaired',v,f)
        release_tmp(me);me=new
    return me

def shaped_ears(s):
    return s.tabs and s.jacket and s.contour and not s.bolts

def flange(actual,deg,s,dims,wall=None):
    """In each parting plane follow a radial profile of the entire master.
    Sweep it into a printable solid; intersect with the master cavity later."""
    from .split import _mm_vec
    import bpy
    X,Y,R,H=dims
    u=_mm_vec(deg);n=np.array([u[1],-u[0]])
    t=s.ear_t
    # Each local edge sample is dilated in 3D, accounting for seam thickness.
    r=s.gel+s.wall
    end=s.ear
    l=actual[:,:2]@u
    p=np.maximum(0.,np.abs(actual[:,:2]@n)-t)
    good=(p<=r+end)&(l>=-r)
    h=actual[good,2];a=l[good];p=p[good]
    minimum=min(X,Y)*.36
    z=np.linspace(-s.step-.85,H+1.04,int((H+s.step)/1.35)+8)
    prof=[]
    for zz in z:
        rad=(r+end)**2-p*p-(zz-h)**2
        pred=np.max(np.where(rad>0,a+np.sqrt(np.maximum(rad,0.)),0.),initial=0.)
        prof.append(max(minimum,pred,s.port*.5+s.wall+end*.65 if s.port_mode=='CENTER' else minimum))
    prof=np.array(prof)
    # A through clamp land is maintained where the initial flange meets the base.
    from . import shape
    rim=shape(dims)
    along=rim@u;side=rim@n
    sides=np.roll(side,-1)
    hit=(side>=0)!=(sides>=0)
    length=np.max(along[hit]-side[hit]*(np.roll(along,-1)[hit]-along[hit])/(sides[hit]-side[hit]))
    root=length+end*.68
    prof=np.maximum(prof,root-np.maximum(0,z)*.75)
    prof=np.maximum.accumulate(prof[::-1])[::-1]
    for _ in range(3):
        q=np.pad(prof,(1,1),mode='edge');prof=(q[:-2]+2*q[1:-1]+q[2:])*.25
    if wall is not None:
        from . import clipfit
        z,prof=clipfit.adjust(s,deg,z,prof,wall)
    line=np.c_[np.r_[-t*.5,prof,-t*.5],np.r_[z[0],z,z[-1]]]
    verts=[];faces=[];N=len(line)
    for sign in (-1.,1.):
        xy=line[:,:1]*u+sign*t*n
        verts.extend(np.column_stack((xy,line[:,1])).tolist())
    # along-axis x up = n
    faces.extend([tuple(range(N-1,-1,-1)),tuple(range(N,2*N))])
    for i in range(N):
        j=(i+1)%N;faces.append((i,j,j+N,i+N))
    me=bpy.data.meshes.new('CM Studio · contour flange')
    me.from_pydata(verts,[],faces);me.update()
    return me


def folded(t,f):
    """An inverted sliver on a flat split can survive manifold edge counts."""
    n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    a=np.linalg.norm(n,axis=1)
    if np.min(a)<1.e-11:return True
    n/=a[:,None]
    i=f.ravel().astype(np.int64);j=np.roll(f,-1,axis=1).ravel()
    k=np.minimum(i,j)*(int(f.max())+1)+np.maximum(i,j)
    order=k.argsort()//3
    cosine=np.einsum('ij,ij->i',n[order[::2]],n[order[1::2]])
    return bool(np.any(cosine<-.99999998))
