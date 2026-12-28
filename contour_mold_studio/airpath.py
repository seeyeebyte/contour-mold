# SPDX-License-Identifier: GPL-3.0-or-later
"""Gravity fill in the local +Z direction, all dimensions in mm.

The spill level of a roof sample is the highest minimum height along a
path to ANY actual opening. This estimates geometric head only. It cannot
predict viscosity, surface tension, air underneath a master, or pouring rate.
"""
import numpy as np
from heapq import heappop, heappush, heapify

TOL=.50

def disk(shape, ij, radius, step):
    x,y=np.ogrid[:shape[0],:shape[1]]
    return (x-ij[0])**2+(y-ij[1])**2<=(radius/step)**2

def flood(z, outlet, land):
    # 4-neighbour paths do not jump across opposed diagonal corners.
    # Padding prevents accidental row wrap and accepts nonzero map edges.
    good=z>land+.001
    hit=outlet & good
    if not hit.any():return np.maximum(0.,z-land)
    h=np.pad(z,1,constant_values=land).ravel()
    width=z.shape[1]+2
    seen=np.pad(~good|hit,1,constant_values=True).ravel()
    q=[(-float(h[k]),int(k)) for k in np.flatnonzero(np.pad(hit,1))]
    heapify(q)
    depth=np.zeros(len(h),float)
    while q:
        minus,u=heappop(q)
        for k in (u-width,u+width,u-1,u+1):
            if not seen[k]:
                seen[k]=True
                level=min(-minus,float(h[k]))
                depth[k]=h[k]-level
                heappush(q,(-level,k))
    depth[~seen]=h[~seen]-land
    return depth.reshape(-1,width)[1:-1,1:-1]

def link(z,step,outlet,land,gel,tol=.36,allow=None):
    """Grow only the rubber back, connecting a crest to a higher drained route.
    Never tunnel into a master, jump across a gap or join remote low valleys."""
    initial=z.copy()
    depth=flood(z,outlet,land)
    first=float(depth.max())
    done=np.zeros(z.shape,bool)
    paths=[]
    ii,jj=np.ogrid[:z.shape[0],:z.shape[1]]
    max_raise=min(9.,gel*2.25)
    # The horizontal top is at least 3.8 samples wide. Sloping sides release
    # along the mold-opening direction and avoid a knife edge in the jacket.
    half=max(1.17,1.9*step)
    for _ in range(20):
        d=np.where(done,0.,depth)
        if d.max()<=tol:break
        p=np.array(np.unravel_index(d.argmax(),z.shape))
        h=float(z[tuple(p)])
        targets=np.argwhere((z-depth>=h-.0001)&(depth<.02))
        best=None
        if len(targets):
            distances=np.linalg.norm(targets-p,axis=1)
            ids=distances.argsort()
            # Try both nearby targets and farther points along a different arm.
            for t in targets[np.r_[ids[:210:3],ids[210::max(1,len(ids)//48)]]]:
                u=t-p
                length=np.linalg.norm(u)*step
                if length>max(50.,gel*7.) or length<.1:continue
                x,y=np.rint(np.linspace(p,t,2+int(length/step*2))).astype(int).T
                if np.min(z[x,y])<land+.5 or (h-initial[x,y]).max()>max_raise:continue
                if allow is not None and not np.all(allow[x,y]|outlet[x,y]):continue
                cost=np.maximum(0.,h-z[x,y]).sum()*step+.23*length
                if best is None or cost<best[0]:best=cost,t
        if best is None:
            done |= (ii-p[0])**2+(jj-p[1])**2<=(max(3.,half*2)/step)**2
            continue
        t=best[1];u=t-p
        along=((ii-p[0])*u[0]+(jj-p[1])*u[1])/np.dot(u,u)
        a=np.clip(along,0.,1.)
        dist=np.hypot(ii-p[0]-u[0]*a,jj-p[1]-u[1]*a)*step
        lift=min(.65,float(z[tuple(t)]-h))
        proposed=h+lift*a-2.1*np.maximum(0.,dist-half)
        take=(initial>land+.45)&~outlet
        if outlet[tuple(t)]:
            # Do not push a drafted ramp out through the opposite edge
            # of a narrow open slot and accidentally create a new peak.
            take &= along<=1.

        if allow is not None:take &= allow
        trial=np.where(take,np.maximum(z,np.minimum(proposed,initial+max_raise)),z)
        after=flood(trial,outlet,land)
        if after[tuple(p)]<max(.15,d[tuple(p)]*.35) and not np.any(after>np.maximum(depth+.015,tol)):
            z[:]=trial
            paths.append([p.tolist(),t.tolist()])
            depth=after
        else:
            done|=(ii-p[0])**2+(jj-p[1])**2<=(max(3.,half*2)/step)**2
    return paths,first,depth

def drill(z,step,outlet,land,valid,radius,spacing,limit,prefer=(),tol=TOL):
    """One bore per unresolved high region. Rerun the flood after every
    choice, then delete a bore if the others already drain its region."""
    start=outlet.copy()
    depth=flood(z,start,land)
    current=start.copy()
    picks=[]
    prefer=[(int(i),int(j),float(r)) for i,j,r in prefer]
    while float(depth.max())>tol and len(picks)<limit:
        candidates=np.where(valid & (depth>tol),depth,-1.)
        if candidates.max()<0:break
        p=np.unravel_index(candidates.argmax(),z.shape)
        r=radius
        for i,j,rad in prefer:
            if valid[i,j] and depth[i,j]>=candidates[p]-.015:
                p=(i,j);r=rad;break
        # Use the true polygon's inscribed disk for the opening.
        hole=disk(z.shape,p,r*.994,step)
        picks.append((p,float(r),hole))
        current|=hole
        depth=flood(z,current,land)
        valid=valid & ~disk(z.shape,p,max(spacing,2*r+1.2),step)
    if len(picks)>1:
        for j in range(len(picks)-1,-1,-1):
            test=start.copy()
            for i,(_,_,hole) in enumerate(picks):
                if i!=j:test|=hole
            alt=flood(z,test,land)
            if np.all(alt<=np.maximum(depth,tol)+.00001):
                picks.pop(j);depth=alt
    return [(p,r) for p,r,_ in picks],float(depth.max())

def add_relief(phi,origin,step,ij,top,base=None):
    # Add new material only over the topmost surface, preserving air below a
    # return. In a vertically swept outside jacket extend it to the plate.
    x,y=ij
    if len(x)==0:return
    for i in range(0,len(x),4096):
        sel=slice(i,i+4096)
        a,b=x[sel],y[sel]
        z=origin[2]+step*np.arange(phi.shape[2])[None,:]
        q=z-top[sel,None]
        if base is not None:q=np.maximum(q,base[sel,None]-z-1.5*step)
        q[:,0]=step*3.
        phi[a,b]=np.minimum(phi[a,b],q)
    phi[abs(phi)<.0002]=.0002

def outer(phi,origin,step,s):
    # Grow the external offset around every raised cell. The inner and
    # outer SDF lattices generally differ in phase, spacing and resolution.
    from .wrap import inflate
    xy,top,wall=s.air_pad
    p=np.rint((xy-origin[:2])/step).astype(int)
    a=np.full(phi.shape[:2],-1.e5,np.float32)
    np.maximum.at(a,tuple(p.T),top)
    z=inflate(a,wall+.16,step)
    # Surface nets require a completely empty outside layer.
    z[:2]=z[-2:]=z[:,:2]=z[:,-2:]=-1.e5
    z=np.minimum(z,origin[2]+(phi.shape[2]-2.3)*step)
    ids=np.where(z>0)
    add_relief(phi,origin,step,ids,z[ids])

def flat_outlets(roof,xy,step,s,dims,port):
    from .adaptive import spans
    x,y,r,_=port
    a,b=np.ogrid[:roof.shape[0],:roof.shape[1]]
    X=xy[0]+a*step;Y=xy[1]+b*step
    q=(X-x)**2+(Y-y)**2<=((r-s.flare)*.998)**2
    if s.support:
        xx,yy,w=spans(s,dims);rr=w*.85
        for u,v in ((xx,w),(w,yy)):
            q|=np.maximum(0,abs(X)-u+rr)**2+np.maximum(0,abs(Y)-v+rr)**2<=(rr*.998)**2
    return q

def sculpt(phi,roof,origin,step,s,dims,port):
    z=np.maximum(0.,roof.astype(float))
    mask=flat_outlets(z,origin[:2],step,s,dims,port)
    # Support slots are open at the same height as the pour mouth.
    z[mask]=dims[3]
    original=z.copy()
    allow=roof>max(step*1.7,.65)
    paths,first,_=link(z,step,mask,0.,s.gel,allow=allow)
    # Continue the ramp underneath the slot by two cells BEFORE meshing.
    # Stopping on the last closed cell leaves a downward lip as surface
    # nets average across the edge, immediately before the real outlet.
    z[mask]=np.maximum(roof[mask],0.)
    original[mask]=z[mask]
    for start,end in paths:
        if not mask[tuple(end)]:continue
        u=np.array(end)-start
        u=u/np.linalg.norm(u)
        ii,jj=np.ogrid[:z.shape[0],:z.shape[1]]
        along=(ii-end[0])*u[0]+(jj-end[1])*u[1]
        side=abs((ii-end[0])*u[1]-(jj-end[1])*u[0])
        block=mask & (abs(along)<2.8) & (side*step<max(1.25,step*2.2))
        height=min(dims[3]-s.wall-.01,float(z[tuple(start)])+.74)
        z[block]=np.maximum(z[block],height)
    ids=np.where(z>original+.0001)
    s.air_pad=None
    s.air_main=port
    s.air_paths=[[(origin[:2]+step*np.array(x)).tolist() for x in pair] for pair in paths]
    s.air_before=first
    if len(ids[0]):
        top=z[ids]
        add_relief(phi,origin,step,ids,top,original[ids])
        s.air_pad=(np.array(ids).T*step+origin[:2],top,float(s.wall))

def surface(mesh,dims,pitch):
    from . import data_arrays,releasecheck
    # Measure the actual triangulated geometry on an independent, finer grid.
    step=max(.16,min(.34,pitch*.47),max(dims[:2])/230.)
    xy=-np.array(dims[:2])-step*np.array([1.173,1.391])
    shape=np.ceil(-2*xy/step).astype(int)+2
    z=np.zeros(tuple(shape),float)
    v,f=data_arrays(mesh)
    for keys,values in releasecheck._intersections((v[:,:2]-xy)/step,v[:,2],f,shape):
        np.maximum.at(z.ravel(),keys,values)
    return z,xy,step

def flat_bores(mesh,dims,pitch,s,ports):
    from .split import get_angles,_mm_vec
    z,xy,step=surface(mesh,dims,pitch)
    mask=z>=dims[3]-.0002
    if not mask.any():raise ValueError('No silicone inlet found. Adjust the inlet diameter.')
    i,j=np.ogrid[:z.shape[0],:z.shape[1]]
    x=xy[0]+i*step;y=xy[1]+j*step
    r=float(s.vent)/2
    main=ports[0]
    safe=(z>max(.6,r*.65))&~mask & (np.hypot(x-main[0],y-main[1])>main[2]+r+1.)
    if s.support:
        from .adaptive import spans
        xx,yy,w=spans(s,dims)
        for a,b in ((xx,w),(w,yy)):
            safe &= np.hypot(np.maximum(0,abs(x)-a+.85*w),np.maximum(0,abs(y)-b+.85*w))>r+.85*w+.72
    # Keep a web of plastic beside every seam. Never snap an automatic
    # vent onto a seam or through a bolt hole to satisfy the hole quota.
    for angle in get_angles(s):
        u,v=_mm_vec(angle)
        safe &= (x*u+y*v<0)|(abs(x*v-y*u)>r+1.)
    # No weak perforated edge at the seating ledge.
    safe &= (abs(x)+r+1.<dims[0]-s.wall)&(abs(y)+r+1.<dims[1]-s.wall)
    for a,b in ((r,0),(-r,0),(0,r),(0,-r)):
        safe &= np.roll(z,(round(a/step),round(b/step)),axis=(0,1))>.6
    bores,_=drill(z,step,mask,0.,safe,r,s.vent_gap,s.vent_count)
    for p,rad in bores:
        pos=xy+step*np.array(p)
        bottom=max(.08,float(z[p])-min(2.,.6*s.gel))
        ports.append((float(pos[0]),float(pos[1]),rad,bottom))
    return z,xy,step

def verify(mesh,dims,pitch,s,ports):
    z,xy,step=surface(mesh,dims,pitch)
    mask=z>=dims[3]-.0003
    if not mask.any():raise ValueError('No clear silicone inlet found. Check the shell.')
    for x,y,r,_ in ports:
        p=tuple(np.rint(([x,y]-xy)/step).astype(int))
        if not mask[p] and not np.any(mask & disk(mask.shape,p,r*.8,step)):
            raise ValueError('A vent does not pass through the shell. Check its diameter or position.')
    d=flood(z,mask,0.)
    p=np.unravel_index(d.argmax(),z.shape)
    s.air_result=dict(auto=bool(s.smart_air and s.vents),paths=getattr(s,'air_paths',[]),
        before=float(getattr(s,'air_before',0.)),drop=float(d[p]),tol=TOL,step=float(step),
        xy=(xy+step*np.array(p)).tolist(),count=len(ports)-1)

def split_plan(h,xy,step,k,r,land,gel,wall,enabled,tips):
    """Select only necessary exits after all silicone-side features exist.
    A fin top can be above the inlet: never cut down a standing surface."""
    mask=disk(h.shape,k,r*.998,step)
    peak=float(h[tuple(k)])
    tol=min(.5,max(.18,(float(h.max())-peak)*.55)) if tips else TOL
    ports=[[*map(float,xy+k*step),float(r),peak]]
    ii,jj=np.ogrid[:h.shape[0],:h.shape[1]]
    safe=(h>land+.25)&(np.hypot(ii-k[0],jj-k[1])*step>=r+2.5)
    sites=[(*np.rint((np.array([x,y])-xy)/step).astype(int),rad)
           for x,y,rad,_ in tips]
    distance=max(4.2,wall+1.15)
    limit=min(24,max(7,4+len(tips)))
    first=[]
    if enabled and sites:
        # Regions above the inlet cannot drain uphill to it. Secure just one
        # escape per isolated bearing crest, then route the lower shoulders to
        # any of these openings before even considering a second group.
        first,_=drill(h,step,mask,land,safe & (h>peak+tol),.95,distance,limit,sites,tol)
        for p,rad in first:
            mask |= disk(h.shape,p,rad*.994,step)
            safe &= ~disk(h.shape,p,distance,step)
    paths,_,depth=link(h,step,mask,land,gel,tol=min(.36,tol),allow=h<=peak+.001)
    missed=float(depth.max())
    picks=[]
    if enabled and missed>tol:
        picks,missed=drill(h,step,mask,land,safe,.95,distance,limit-len(first),sites,tol)
    for p,rad in first+picks:
        ports.append([*map(float,xy+step*np.asarray(p)),float(rad),float(h[p])])
    potential=len(ports)-1+int(missed>tol)
    return np.array(ports),potential,[len(paths),missed,tol]
