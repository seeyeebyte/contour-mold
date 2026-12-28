# SPDX-License-Identifier: GPL-3.0-or-later
"""Short independent webs on the silicone, or bearing webs on the rigid shell.
All coordinates are in mm. No changes to the master, split plane, keys or logo.
"""
import numpy as np
from . import wrap,airpath

def fins(z,origin,step,shape,bore,r,peak,land,count,phase,case):
    # Independent flat webs ending short of the inlet. Flared roots and
    # no returns so the casting can be lifted out along +Z.
    mid=(shape[:,:2].min(0)+shape[:,:2].max(0))*.5
    half=np.ptp(shape[:,:2],0)*.5
    rise=max(1.20,min(2.0,step*2.6)) if case else min(1.10,step*1.7)
    height=peak+rise
    width=max(2.9,4.55*step,min(10.,(height-land)*(.066 if case else .085)))
    x,y=np.ogrid[:z.shape[0],:z.shape[1]]
    x=x*step+origin[0];y=y*step+origin[1]
    boregap=np.hypot(x-bore[0],y-bore[1])-r
    tips=[]
    search=[]
    for spin in np.deg2rad([0,15,-15,30,-30,45]):
        cost=0.; paths=[]
        for a in np.arange(count)*2*np.pi/count+np.deg2rad(phase)+spin:
            u=np.array([np.cos(a),np.sin(a)])
            u=u*np.clip((half+2.)/np.mean(half+2.),.42,1.7)
            u/=np.linalg.norm(u)
            along=(x-mid[0])*u[0]+(y-mid[1])*u[1]
            across=abs((x-mid[0])*u[1]-(y-mid[1])*u[0])
            length=float(1./np.linalg.norm(u/(half+2.)))
            # Intersect the ray with the actual shoulder rather than the
            # bounding box. Leave useful bearing on either side of the centre.
            active=(across<width*.5)&(z>land+.6)&(along>0)
            if not active.any():break
            end=min(float(along[active].max())-step*1.3,length*.94)
            start=max(.18*length,width*.87)
            required=max(2.5,width*.93)
            # Even on tiny objects allow a toe on the solid landing.
            valid=(along>start)&(across<.72*step)&(boregap>=2.5)&(z>land+.33)
            if not valid.any():continue
            need=float(along[valid].min())+required+2.*step
            if need>end and need<length+min(7.,r*.8+2.):end=need
            end=max(end,start+required+step)
            dist=np.maximum.reduce([start-along,along-end,across-width*.5,1.55+step-boregap])
            top=(dist<-.44*step)
            if not np.any(top) or np.ptp(along[top])<required-.8*step:break
            cost+=float(np.maximum(0,height-z[top]).sum()*step*step)
            # Penalize a shorter, off-centre support line.
            cost+=max(0.,length*.67-along[top].max())*width*8.
            paths.append((dist,along))
        if len(paths)==count:
            search.append((cost*(1.+.06*abs(spin)),paths))
    if not search:raise ValueError('Fins intersect the inlet. Reduce the inlet diameter or choose Cross.')
    paths=min(search,key=lambda q:q[0])[1]
    for dist,along in paths:
        draft=max(.038,min(.12,2.8*step/max(height-land,1.)))
        web=height-np.maximum(0.,dist)/draft
        web=np.minimum(web,peak+np.maximum(0.,boregap-step)*2.)
        # A diagonal tip can occupy just one isolated lattice vertex at
        # the throat cutout. Clip only that free tip to the best adjacent
        # level so that both possible triangulations provide an air route.
        beside=np.maximum.reduce([np.roll(web,j,axis=i) for i in (0,1) for j in (-1,1)])
        web=np.where((web>peak)&(web>beside),beside,web)
        np.maximum(z,web,out=z)
        safe=(dist<=-1.1*step)&(z>=height-.0001)&(boregap>2.25)
        if not safe.any():raise ValueError('Fins have too little table contact. Reduce the inlet diameter.')
        pos=np.unravel_index(np.where(safe,along-.95*dist,-np.inf).argmax(),z.shape)
        tips.append([*(origin+step*np.array(pos)),min(1.,width*.25),float(z[pos])])
    if np.any(z[[0,-1],:]>land+.001) or np.any(z[:,[0,-1]]>land+.001):
        raise ValueError('Fins extend beyond the sampling area. Reduce the inlet diameter.')
    return tips


def _crest_points(d,origin,step,height):
    """Trace smooth shoulder boundaries on grid edges without moving the shell."""
    points=[]
    for axis in (0,1):
        aa=d[:-1,:] if not axis else d[:,:-1]
        bb=d[1:,:] if not axis else d[:,1:]
        ij=np.argwhere((aa<0)!=(bb<0))
        a=aa[tuple(ij.T)]
        t=a/(a-bb[tuple(ij.T)])
        keep=(t>.025)&(t<.975)
        ij=ij[keep].astype(float)
        ij[:,axis]+=t[keep]
        points.append(ij)
    add=np.vstack(points)
    return np.c_[origin+step*add,np.full(len(add),height)]

def connected(z,origin,step,shape,bore,r,land,count,phase,ports):
    """One planar support on the hard jacket. The exact inlet is bored later."""
    half=np.ptp(shape[:,:2],axis=0)*.5
    mid=(shape[:,:2].min(0)+shape[:,:2].max(0))*.5
    height=float(z.max())+max(1.2,min(2.,step*2.6))
    width=max(2.65,3.65*step,min(8.,(height-land)*.055))
    radius=width*.5
    collar=r+max(2.1,min(4.,.90*width))
    x,y=np.ogrid[:z.shape[0],:z.shape[1]]
    x=x*step+origin[0];y=y*step+origin[1]
    cap=np.hypot(x-bore[0],y-bore[1])-collar
    # Center small offsets on the throat and move a far-off throat onto
    # its nearest supporting spoke. Always preserve a broad support polygon.
    v=bore-mid
    ratio=np.linalg.norm(v/(half+2.))
    center=bore if ratio<=.24 else mid
    def tube(a,b):
        u=b-a
        q=np.clip(((x-a[0])*u[0]+(y-a[1])*u[1])/max(1.e-12,u@u),0.,1.)
        return np.hypot(x-a[0]-q*u[0],y-a[1]-q*u[1])-radius
    draft=max(.045,min(.125,2.5*step/max(height-land,1.)))
    best=None
    for spin in np.deg2rad([0,15,-15,30,-30,45]):
        dist=cap.copy()
        near=np.inf
        score=0.
        for angle in np.deg2rad(phase)+spin+np.arange(count)*2*np.pi/count:
            u=(half+2.)*np.array([np.cos(angle),np.sin(angle)])
            u/=np.linalg.norm(u)
            along=(x-mid[0])*u[0]+(y-mid[1])*u[1]
            cross=np.abs((x-mid[0])*u[1]-(y-mid[1])*u[0])
            length=1./np.linalg.norm(u/(half+2.))
            mask=(z>land+.65)&(cross<=radius)&(along>0)
            if not mask.any():break
            # Keep the terminal radius on the high shoulder, ending early
            # on tall objects where a full-height blade would waste plastic.
            end=min(float(along[mask].max())-radius,length*.90)
            target=.63*length
            active=mask&(z>land+(height-land)*.45)
            if active.any():end=min(end,max(target,float(along[active].max())-.5*radius))
            end=max(end,min(collar+radius+1.,length+1.))
            score+=max(0.,target-end)*width*8.
            tip=mid+u*end
            dist=np.minimum(dist,tube(center,tip))
            a=tip-center
            b=center+a*np.clip((bore-center)@a/max(a@a,1.e-9),0.,1.)
            miss=np.linalg.norm(b-bore)
            if miss<near:near=miss;hinge=b
        else:
            if near>collar-radius*.8:
                dist=np.minimum(dist,tube(hinge,bore))
            # Avoid a second vent intersecting a thin web or splitting it.
            for xx,yy,rr,_ in ports[1:]:
                ij=tuple(np.rint((np.array([xx,yy])-origin)/step).astype(int))
                if dist[ij]<rr+2.:score+=width*length*(height-land)*.8
            zz=np.maximum(z,height-np.maximum(0.,dist)/draft)
            score+=float((zz-z).sum())*step*step
            score*=1.+.12*abs(spin)
            score+=max(0.,near-collar+radius)*width*(height-land)*1.5
            if best is None or score<best[0]:best=(score,dist,zz)
    if best is None:raise ValueError('Cannot place connected supports. Adjust the split or inlet.')
    _,dist,zz=best
    if np.any(zz[[0,-1],:]>land+.001) or np.any(zz[:,[0,-1]]>land+.001):
        raise ValueError('Connected supports extend beyond the sampling area. Reduce the inlet diameter.')
    return np.vstack([wrap._rim(zz,origin,step,land),_crest_points(dist,origin,step,height)])

def roof(base,p,gel,wall,land,step,s):
    h,peak,xy,k,r=base
    h=h.copy();mid=xy+k*step
    case=s.wrap_pattern=='CASE'
    count=int(s.fin_count)
    tips=[] if case else fins(h,xy,step,p,mid,r,peak,land,count,s.fin_turn,False)
    ports,potential,stats=airpath.split_plan(h,xy,step,k,r,land,gel,wall,s.wrap_bleed,tips)
    seeds=h.copy();seeds[seeds<=land+.0001]=-1.e5
    out=np.maximum(wrap.inflate(seeds,wall,step),land+wall)
    if case:
        outside=connected(out,xy,step,p,mid,r,land+wall,count,s.fin_turn,ports)
    else:outside=wrap._rim(out,xy,step,land+wall)
    return (wrap._rim(h,xy,step,land),outside,ports,potential),stats
