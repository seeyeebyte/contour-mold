# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional side ribs of an independently standing, open-backed silicone mold."""
import math
import numpy as np


def active(s):
    return bool(getattr(s,'banded',False) and s.support and s.jacket)


def configure(a,x,y,h):
    from .split import get_angles
    if not active(a):return
    if a.auto_cut:
        a.seams='4';a.angle=45.;a.custom=False
    angles=get_angles(a)
    if not ((a.seams=='4' and all(abs(t%90.-45.)<.001 for t in angles)) or
            (a.seams=='2' and abs(a.angle-90.*round(a.angle/90.))<.001 and
             abs(abs(angles[1]-angles[0])-180.)<.001)):
        raise ValueError('Ring ribs need outward removal. Choose automatic sections, an axis split or four sections at 45°.')
    if a.release:raise ValueError('Side rings require outward removal. Disable Clear vertical undercuts.')
    width=min(x,y)
    if a.auto_feet:
        a.arm=round(min(6.,max(3.4,.034*width+.019*h)),1)
        a.reach=73.
    # A soft shoulder on each side of the land continues around the actual
    # section. All dimensions below are in mold (not Blender scene) units.
    a.belt_depth=round(min(3.6,max(2.,width*.034)),1)
    a.belt_extra=0.
    a.belt_half=max(1.3,a.arm*.34)
    limit=a.belt_depth+a.belt_half+1.
    if width<16. or h+a.gel < (a.belt_count+1)*limit*1.85:
        raise ValueError('Master too short or narrow. Use fewer rings or plain cross feet.')


def outer(s,extra):
    if not active(s):return
    extra.sweep_axis=s.sweep_axis
    extra.belt_depth=s.belt_depth
    extra.belt_half=s.belt_half
    extra.belt_levels=s.belt_levels
    extra.belt_extra=s.wall+.25


def dilate(layer,r):
    # Translate the zero isocontour within this section only. A 3D distance
    # subtraction would also thicken horizontal surfaces, even forming loose
    # slivers above them. Bilinear sampling retains fractional-mm shoulders.
    if r<.0001:return layer
    out=layer.copy()
    p=int(math.ceil(r))+1
    src=np.pad(layer,p,mode='edge')
    n,m=layer.shape
    for t in np.arange(24)*(math.pi/12.):
        x=r*math.cos(t);y=r*math.sin(t)
        i=math.floor(x);j=math.floor(y)
        u=x-i;v=y-j;i+=p;j+=p
        q=(src[i:i+n,j:j+m]*((1-u)*(1-v))+src[i+1:i+n+1,j:j+m]*(u*(1-v))+
           src[i:i+n,j+1:j+m+1]*((1-u)*v)+src[i+1:i+n+1,j+1:j+m+1]*(u*v))
        np.minimum(out,q,out=out)
    return out


def apply(field,ori,pitch,s):
    if not getattr(s,'belt_depth',0.):return field,ori
    z=ori[2]+np.arange(field.shape[2])*pitch
    if not s.belt_extra:
        # Space levels across the broad body, not isolated ears or the crest
        # of a tall sculpt. A short part still needs separate shoulders.
        s.lift=False
        area=np.count_nonzero(field<0,axis=(0,1))
        height=z[area>=area.max()*.52][-1]
        stop=z[area>0][-1]
        edge=s.belt_half+s.belt_depth+max(pitch,1.)
        step=max(2*edge,(height-2*edge)/max(s.belt_count,1))
        if s.belt_count==1:
            levels=[max(edge,height*.5)]
        else:
            span=(s.belt_count-1)*step
            start=max(edge,(height-span)*.5)
            levels=np.linspace(start,start+span,s.belt_count).tolist()
        if levels[-1]+edge>stop:
            raise ValueError('Not enough height for ring ribs. Use fewer rings or plain cross feet.')
        s.belt_levels=levels
    # The outside has both the same XY reach and a vertically expanded land:
    # for all |dz| <= wall its support covers every inner translation.
    depth=s.belt_depth+(.2 if s.belt_extra else 0.)
    pad=int(math.ceil(depth/pitch))+1
    field=np.pad(field,((pad,pad),(pad,pad),(0,0)),mode='edge')
    ori=ori-pitch*np.array([pad,pad,0.])
    d=np.min(abs(z[:,None]-s.belt_levels),axis=1)
    raise_by=depth-np.maximum(0.,d-s.belt_half-s.belt_extra)
    for k in np.flatnonzero((raise_by>0)&(z>0)):
        field[:,:,k]=dilate(field[:,:,k],raise_by[k]/pitch)
    field[abs(field)<.0002]=.0002
    return field,ori


def foot(s,dims,k,poly,lo,hi,outer=False):
    """Trim the four broad sails to a common, smaller support footprint.
    The slope runs from the lower sidewall up to the open scraping plane.
    The exterior follows an earlier section to preserve the inclined cover.
    """
    from .split import _mm_prisms
    if not active(s):return _mm_prisms([poly],lo,hi)
    import bpy
    from . import rounded
    from .adaptive import spans
    h=dims[3]
    toe=spans(s,dims)[k]
    root=dims[k]-s.wall-.8
    r=s.arm*.5
    w=s.wall+.12 if outer else 0.
    first=min(h*.42,s.belt_levels[-1]+s.belt_half)
    last=h-max(1.,min(h*.08,5.))
    levels=np.linspace(first,last,21)+w
    verts=[];faces=[];n=len(poly)
    for z in [lo,*[x for x in levels if x<hi-.1],hi]:
        t=max(0.,min(1.,(z-w-first)/(last-first)))
        length=root+(toe-root)*t*t*(3.-2.*t)
        a,b=(length,r) if k==0 else (r,length)
        ring=rounded(a+w,b+w,.85*r+w,12)
        i=len(verts)
        verts.extend((float(x),float(y),float(z)) for x,y in ring)
        if i:
            for j in range(n):
                v=i+j;q=i+(j+1)%n
                faces.append((v-n,q-n,q,v))
        else:faces.append(tuple(range(n-1,-1,-1)))
    faces.append(tuple(range(i,i+n)))
    mesh=bpy.data.meshes.new('CM Studio · side support')
    mesh.from_pydata(verts,[],faces);mesh.update()
    return mesh


def audit(cavity,pieces,dirs,dims,pitch):
    """Check lateral pull against the finished fill, including the master.
    Compare the rearmost hard shell and foremost occupied point along each
    ray. This is a rigid translation test, not a silicone deformation model.
    """
    from . import data_arrays
    from .releasecheck import _intersections
    v,f=data_arrays(cavity)
    step=max(.23,min(.48,pitch*.55),max(dims[0]*2,dims[1]*2,dims[3])/480.)
    out=[];cache={}
    for piece,d in zip(pieces,dirs):
        k=int(np.argmax(np.abs(d[:2])));sign=np.sign(d[k])
        axes=[1-k,2]
        offset=np.array((-dims[1-k]+.173*step,.371*step))
        shape=np.ceil(np.array([dims[1-k]*2,dims[3]])/step).astype(int)
        if k not in cache:
            front=np.full(shape.prod(),-np.inf)
            rear=np.full(shape.prod(),np.inf)
            for keys,values in _intersections((v[:,axes]-offset)/step,v[:,k],f,shape):
                np.maximum.at(front,keys,values)
                np.minimum.at(rear,keys,values)
            cache[k]=(front,-rear)
        front=cache[k][int(sign<0)]
        a,b=data_arrays(piece)
        inside=np.full(shape.prod(),np.inf)
        for keys,values in _intersections((a[:,axes]-offset)/step,sign*a[:,k],b,shape):
            np.minimum.at(inside,keys,values)
        hit=front>inside+.08
        out.append(round(float(hit.sum()*step**2),2))
    return out


def sweep(field,ori,pitch,s):
    """Choose a low-waste, outward pull. Keep the two end sectors when
    the profile is convex. Separate head/tail bulges need a transverse split.
    """
    if not getattr(s,'belt_depth',0.):return
    if not s.belt_extra:
        s.sweep_axis=None
        if s.auto_cut:
            costs=[];quad=0
            for k in range(2):
                x=ori[k]+np.arange(field.shape[k])*pitch
                y=ori[1-k]+np.arange(field.shape[1-k])*pitch
                cost=0
                for d in (-1,1):
                    a=field.swapaxes(0,k)[d*x>=0][::d]
                    # Start at the outside and pull shadow back to the seam.
                    miss=np.logical_and(np.logical_or.accumulate(a[::-1]<0,axis=0)[::-1],a>.025)
                    cost+=int(miss.sum())
                    mask=(d*x[d*x>=0][::d,None])>=abs(y[None,:])
                    quad+=int(np.count_nonzero(miss&mask[:,:,None]))
                costs.append(cost)
            if quad*pitch**3>1. and min(costs)<quad*1.5:
                s.sweep_axis=int(np.argmin(costs))
                s.seams='2';s.angle=90.*s.sweep_axis
            else:
                s.seams='4';s.angle=45.
        elif s.seams=='2':s.sweep_axis=int(round(s.angle/90.))%2
    k=s.sweep_axis
    if k is None:return
    a=field.swapaxes(0,k)
    x=(ori[k]+np.arange(len(a))*pitch).astype('f')
    for d in (-1,1):
        ray=a[::d]
        q=np.minimum.accumulate(ray[::-1],axis=0)[::-1]
        np.maximum(q,(-x[::d]*d-1.6*pitch)[:,None,None],out=q)
        np.minimum(ray,q,out=ray)
    field[abs(field)<.0002]=.0002
