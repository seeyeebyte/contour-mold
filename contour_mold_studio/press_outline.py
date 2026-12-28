# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared offset for two open trays. Only the outside edge is sampled.
All coordinates are mm in the split plane of A. B reflects X exactly.
"""
import math
import numpy as np


def _edt(on, pitch):
    # Exact squared Euclidean distance to a pixel in on. Two separable
    # passes, with the first axis chosen to keep the arrays small.
    if on.shape[0] > on.shape[1]:
        return _edt(on.T,pitch).T
    x, y = np.ogrid[:on.shape[0],:on.shape[1]]
    left = y-np.maximum.accumulate(np.where(on,y,-100000),axis=1)
    right = np.minimum.accumulate(np.where(on,y,100000)[:,::-1],axis=1)[:,::-1]-y
    q = np.square(np.minimum(left,right),dtype=np.float32)
    d = np.full_like(q,1.e12)
    cost = np.empty_like(q)
    for k in np.flatnonzero(on.any(1)):
        np.add(q[k],((x-k)**2).astype('f'),out=cost)
        np.minimum(d,cost,out=d)
    return np.sqrt(d)*pitch


def _area(p):
    return .5*float(p[:,0]@np.roll(p[:,1],-1)-p[:,1]@np.roll(p[:,0],-1))


def _resample(poly, count):
    q=np.vstack((poly,poly[0]))
    t=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
    samples=np.arange(count)*t[-1]/count
    return np.stack([np.interp(samples,t,x) for x in q.T],axis=1)


def _loop(phi, iso, origin, pitch):
    # March only cells with a sign change. Integer edge ids are shared
    # exactly by neighboring cells. Trace the outer loop, filling holes.
    z=phi-iso
    b=z<0
    if b[0].any() or b[-1].any() or b[:,0].any() or b[:,-1].any():
        raise ValueError('Projection near the boundary. Check dimensions.')
    m=b[:-1,:-1]
    flips=(m!=b[1:,:-1])|(m!=b[1:,1:])|(m!=b[:-1,1:])
    starts={};pts={};stride=z.shape[1]
    for i,j in zip(*np.where(flips)):
        i,j=int(i),int(j)
        a,b1,c,d=z[i,j],z[i+1,j],z[i+1,j+1],z[i,j+1]
        e=2*(i*stride+j)
        # A CCW cell has its interior to the left. Follow the boundary
        # from a negative-to-positive crossing to a positive-to-negative.
        exits=[];enters=[]
        for v,w,index,x,y,dx,dy in (
                (a,b1,e,i,j,1,0),(b1,c,e+2*stride+1,i+1,j,0,1),
                (c,d,e+2,i+1,j+1,-1,0),(d,a,e+1,i,j+1,0,-1)):
            if (v<0)==(w<0):continue
            f=float(v/(v-w))
            pts[index]=(x+dx*f,y+dy*f)
            (enters if v<0 else exits).append(index)
        if len(enters)==2 and (a<0)==(a+b1+c+d>=0):
            exits.reverse()
        starts.update(zip(enters,exits))
    loops=[]
    while starts:
        first=idx=next(iter(starts));q=[]
        while idx in starts:
            q.append(pts[idx]);idx=starts.pop(idx)
        if idx!=first:raise ValueError('Fitted outline is not closed')
        if len(q)>=3:loops.append(np.asarray(q)*pitch+origin)
    if not loops:raise ValueError('Master projection too narrow')
    return max(loops,key=_area)


def _simplify(p,limit):
    # Drop near-collinear samples on long flat runs. Keep bend vertices to
    # sub-nozzle precision and avoid thin coplanar triangles in solid cuts.
    pts=np.vstack((p,p[0]))
    n=len(p)
    keep={0,n//2}
    todo=[(0,n//2),(n//2,n)]
    while todo:
        a,b=todo.pop()
        if b-a<2:continue
        u=pts[b]-pts[a];v=pts[a+1:b]-pts[a]
        t=np.clip((v@u)/max(1.e-14,u@u),0.,1.)
        d=np.linalg.norm(v-t[:,None]*u,axis=1)
        at=int(d.argmax())
        if d[at]>limit:
            k=a+1+at
            keep.add(k);todo.extend(((a,k),(k,b)))
    return p[sorted(keep)]


def _smooth(poly,pitch,space):
    length=np.linalg.norm(np.diff(np.vstack((poly,poly[0])),axis=0),axis=1).sum()
    n=max(80,int(math.ceil(length/space)))
    p=_resample(poly,n*3)
    sigma=max(1.,min(5.,.32*3/space))
    r=math.ceil(3.*sigma)
    w=np.exp(-.5*(np.arange(-r,r+1)/sigma)**2)
    p=sum(g*np.roll(p,i,axis=0) for i,g in enumerate(w/w.sum(),-r))
    return _simplify(_resample(p,n),.022)


def _gap(points,poly):
    # Nearest point on each segment, not merely the distance to its vertices.
    out=[]
    d=np.roll(poly,-1,axis=0)-poly
    s=(d*d).sum(1)
    if s.min()<1.e-12:raise ValueError('Fitted edge contains coincident vertices')
    for i in range(0,len(points),128):
        v=points[i:i+128,None,:]-poly
        t=np.clip(np.einsum('nki,ki->nk',v,d)/s,0.,1.)
        w=v-t[:,:,None]*d
        out.append(np.sqrt(np.einsum('nki,nki->nk',w,w).min(1)))
    return np.concatenate(out)


def _place(path, count, r, play, logo, gates):
    # Sample equal arc intervals with variable starting phase. Choose a
    # distributed set, giving the low edge and any channels a clear strip.
    p=_resample(path, max(320,64*count))
    ok=np.ones(len(p),bool)
    if logo:
        gap=np.maximum(0.,abs(p-np.array(logo[:2]))-np.array(logo[2:])*.5)
        ok &= np.linalg.norm(gap,axis=1) > r+play+1.32
    for x,y,t,rr in gates:
        gap=np.hypot(p[:,0]-x,np.maximum(0.,y-p[:,1]))
        ok &= gap > r+play+rr+1.4
    hit=np.flatnonzero(ok)
    if len(hit)<count:return None
    q=p[hit]
    # Far apart on the perimeter and in Euclidean space prevents several
    # pads bunching together across narrow concavities.
    best=None
    for i in range(min(64,len(hit))):
        ids=np.floor((np.arange(count)+i/min(64,len(hit)))*len(hit)/count).astype(int)
        a=q[ids]
        d=np.linalg.norm(a[:,None]-a,axis=2)
        np.fill_diagonal(d,np.inf)
        if d.min()<2*(r+play)+1.65:continue
        distance=np.linalg.norm(a-np.roll(a,1,axis=0),axis=1)
        score=d.min()-.22*distance.max()-.003*np.sum(np.linalg.norm(a,axis=1))
        if best is None or score>best[0]:best=score,a
    if best is None:return None
    a=best[1]
    return np.roll(a,-int(np.argmax(a[:,1])),axis=0)


def plan(v,f,s,spec):
    from . import wrap
    xy=v[:,:2];gel=float(s.pair_skin);wall=float(s.pair_board)
    size=float(s.pair_key);play=float(s.pair_play);count=int(s.pair_count)
    extent=np.ptp(xy,axis=0)
    # A rounded closing blends the pad reinforcements into the actual
    # projected shape and bridges narrow recesses without using a convex hull.
    close=max(wall+2.8,min(13.,max(5.,extent.min()*.16)))
    margin=max(gel,size+7.,14.)+close+wall+6.
    pitch=max(.115,extent.max()/530.,(extent.max()+2.*margin)/920.)
    origin=xy.min(0)-margin
    dims=np.ceil((extent+2.*margin)/pitch).astype(int)+2
    mask=wrap._top(np.c_[xy,np.ones(len(xy))],f,origin,pitch,dims)>0.
    dist=_edt(mask,pitch)
    x,y=np.ogrid[:dims[0],:dims[1]]
    x=x*pitch+origin[0];y=y*pitch+origin[1]
    logo=None
    if s.use_mark:
        width=min(float(s.mark_width),24.,max(13.,extent[0]*.83))
        from . import arc
        angle=arc.amount(width,extent[0]) if arc.enabled(s) else 0.
        height=max(2.35,width*(.15+.24*angle)+.15)
        # Under the very lowest projection. Prefer a horizontal position
        # near the base of the model, even for an offset/tapered silhouette.
        low=xy[xy[:,1]<=xy[:,1].min()+max(1.,.055*extent[1]),0]
        cx=float(np.clip(np.median(low),-extent[0]*.16,extent[0]*.16))
        cy=float(xy[:,1].min()-1.32-height*.5)
        logo=(cx,cy,width,height)
    keyset=None
    # Leave enough room for the taper, socket play and a solid land.
    r=.5*size
    for _ in range(12):
        center=max(r+play+1.5+pitch,gel*.58)
        path=_loop(dist,center,origin,pitch)
        keyset=_place(path,count,r,play,logo,spec["gates"])
        if keyset is not None:break
        r*=.9
        if r<1.48:break
    if keyset is None:raise ValueError('The perimeter cannot fit all keys. Reduce the count or pin diameter.')
    h=min(.67*r,gel*.61,2.85)
    radii=np.full(count,r)
    radii[0]*=.89
    keys=np.c_[keyset,radii,np.full(count,h)]
    # An outer expansion followed by an erosion forms smooth tangent
    # transitions, so only the region near each key needs extra silicone.
    field=dist.astype(float)-gel-1.35*pitch
    for px,py,rr,_ in keys:
        delta=np.hypot(x-px,y-py)-rr-play-1.50
        np.minimum(field,delta,out=field)
    if logo:
        cx,cy,w,hbox=logo
        rise=.65*angle*np.minimum(abs(x-cx),w*.50)**2/w
        delta=np.hypot(np.maximum(abs(x-cx)-w*.5,0.),np.maximum(np.maximum(y-cy,cy+rise-y)-hbox*.5,0.))-1.48
        np.minimum(field,delta,out=field)
    outer=_edt(field>close,pitch)
    space=max(.40,pitch*2.4)
    def line(level):
        return _smooth(_loop(-outer,-level,origin,pitch),pitch,space)
    seam=line(close-.35*pitch)
    if s.pair_detach and not len(spec['gates']):spec['inset']=line(close-.35*pitch+.58)
    rim=line(close-wall-1.13*pitch)
    if _area(seam)<=0 or _area(rim)<=_area(seam):raise ValueError('Invalid orientation of the outer contour')
    if np.min(_gap(keyset,seam)-radii-play)<1.12:raise ValueError('Socket too close to the edge. Adjust the key count.')
    if np.min(_gap(rim,seam))<wall-.09:raise ValueError('Part of the rim is too thin. Increase wall thickness.')
    X,Y=np.max(abs(seam),axis=0)
    for gate in spec['gates']:gate[2]=max(gate[2],Y+1.)
    spec.update(X=float(X),Y=float(Y),keys=keys,rails=[0.]*count,
                seam=seam,rim=rim,contour=True,logo_pos=logo,
                press_diameter=2*r,press_count=count)
