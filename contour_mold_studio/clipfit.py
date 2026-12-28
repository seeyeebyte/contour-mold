# SPDX-License-Identifier: GPL-3.0-or-later
"""Analytic clip envelopes. Width runs along a seam, depth from the tip inwards.
All dimensions are in mm. Presets are examples, not vendor specifications.
"""
import math
import json
import numpy as np
from .split import _mm_vec, get_angles

# The opening is the working open gap. Keep clearance to the actual stack.
PRESETS={'S15':(15.,6.,6.),'S19':(19.,8.,8.),'S25':(25.,11.,10.),
         'S32':(32.,13.,12.),'S41':(41.,18.,14.)}
SIZES=[('AUTO','Auto by thickness','Select the smallest clip with 0.6 mm of spare opening')]+[
    (k,'%d mm  ·  Opens to %g mm'%(w,g),'Estimated throat depth %g mm. Actual clips vary. Choose Custom to enter measured dimensions.'%d)
    for k,(w,g,d) in PRESETS.items()]+[('CUSTOM','Custom','Enter the jaw width, maximum opening and throat depth')]
KEYS=('clip_auto','clip_size','clip_width','clip_open','clip_depth')
CLEARANCE=.6
def preset(stack,wrap=False):
    return next((k for k,(_,op,_) in PRESETS.items()
                 if op+.0001>=stack+CLEARANCE and (not wrap or k!='S15')),None)

def config(s,jaw,wrap=False):
    pre='wrap_' if wrap else ''
    code=getattr(s,pre+'clip_size','AUTO')
    clearance=CLEARANCE
    if code=='AUTO':code=preset(jaw,wrap) or 'S41'
    if code=='CUSTOM':
        w,op,d=[float(getattr(s,pre+'clip_'+k)) for k in ('width','open','depth')]
    else:
        w,op,d=PRESETS[code]
    return dict(width=w,opening=op,depth=d,clearance=clearance,name=('Custom ' if code=='CUSTOM' else '')+'%g mm'%w)

def size(b,s,wrap=False):
    pre='wrap_' if wrap else ''
    b.prop(s,pre+'clip_size')
    if getattr(s,pre+'clip_size')=='CUSTOM':
        for k in ('width','open','depth'):b.prop(s,pre+'clip_'+k)

def controls(b,s,wrap=False,compact=False):
    pre='wrap_' if wrap else ''
    b.prop(s,pre+'clip_auto')
    if not getattr(s,pre+'clip_auto'):return
    if not compact:b.prop(s,pre+'clip_size')
    code=getattr(s,pre+'clip_size')
    if code=='CUSTOM' and not compact:
        for k in ('width','open','depth'):b.prop(s,pre+'clip_'+k)
    elif code in PRESETS:
        b.label(text='Estimated throat depth %g mm. Choose Custom to override.'%PRESETS[code][2])
    if not wrap:
        b.label(text='Side clips allow 0.6 mm. Test the base for leaks.')

# Local coordinates are (outwards, across the seam, height above the table).
def basis(a):
    x,y=_mm_vec(a)
    return np.array([[x,y,0.],[-y,x,0.],[0.,0.,1.]])
def rotation(deg):
    a=math.radians(deg)
    c,h=math.cos(a),math.sin(a)
    return np.array([[c,h],[-h,c]])
def allowed(s):
    return s.clip_auto and s.tabs and not s.bolts

def start(s):
    s.clip_plans={}
    s.clip_warnings={}
    s.clip_cfg=config(s,s.ear_t*2)
    if allowed(s):
        from . import jaw
        jaw.require(s)
        # A shallow, split shell may fit the jaw opening but not its width.
        # In AUTO only, try the printable short sample on the real ear planes.
        # _region and verify still check the entire envelope of every station.
        usable=s.clip_height-s.step-(1.1 if s.land>.01 else 0.)-.55-.4-.32-1.2
        if (getattr(s,'clip_size','AUTO')=='AUTO' and
                s.clip_cfg['width']>usable and s.clip_height>=9.2 and
                4.8-.0001<=s.ear_t*2<=8.-CLEARANCE+.0001):
            s.clip_cfg.update(width=8.,opening=8.,depth=6.,name='8 mm narrow clip',short_trial=True)
        if s.clip_cfg['width']+1.2>s.clip_height:
            s.clip_warnings['all']='Tabs too short. Use a narrower clip or bolts.'

def _cut(t,axis,k,d):
    # Exact triangle clipping. Testing vertices alone misses a sidewall
    # crossing the entire jaw without any of its vertices inside.
    if not len(t):return t
    ok=(t[:,:,axis]-k)*d>=0
    n=ok.sum(1)
    out=[t[n==3]]
    for g in (1,2):
        m=n==g
        if not m.any():continue
        q=t[m];sel=ok[m]
        shift=np.argmax(sel if g==1 else ~sel,axis=1)
        x,y,z=q[np.arange(len(q))[:,None],(np.arange(3)[None,:]+shift[:,None])%3].transpose(1,0,2)
        u=x+(y-x)*((k-x[:,axis])/(y[:,axis]-x[:,axis]))[:,None]
        v=x+(z-x)*((k-x[:,axis])/(z[:,axis]-x[:,axis]))[:,None]
        if g==1:out.append(np.stack([x,u,v],axis=1))
        else:out.extend((np.stack([y,z,u],axis=1),np.stack([z,v,u],axis=1)))
    return np.concatenate(out)

def band(t,axis,lo,hi):
    return _cut(_cut(t,axis,lo,1),axis,hi,-1)

def local(parts,s,a):
    from . import data_arrays
    out=[]
    B=basis(a);cfg=s.clip_cfg
    half=max(s.ear_t+5.7,.5*cfg['opening']+4.6)
    for mesh in parts:
        v,f=data_arrays(mesh)
        w=v@B.T;w[:,2]+=s.step+s.base
        u=w[:,1][f]
        keep=((u.min(1)<=half)&(u.max(1)>=-half)&(w[:,0][f].max(1)>0.))
        if keep.any():out.append(band(w[f[keep]],1,-half,half))
    return np.concatenate(out)

def _support(t,centers,radius):
    # Interval max of all projected triangles. Use small conservative
    # slabs for location search only. Recheck exact planes on the result.
    h=.24
    a=float(np.min(centers)-radius-1)
    n=math.ceil((np.max(centers)+radius+1-a)/h)+2
    y=t[:,:,1];x=t[:,:,0]
    q=np.full(n,-np.inf)
    for k in range(3):
        x1,x2=x[:,k-1],x[:,k];y1,y2=y[:,k-1],y[:,k]
        i1=np.floor((y1-a)/h).astype(int)
        good=(i1>=0)&(i1<n)
        np.maximum.at(q,i1[good],x1[good])
        good=y2>y1+1e-9
        # Both directions are needed for a descending silhouette edge.
        for sign in (1,-1):
            if sign<0:
                good=y2<y1-1e-9
                x1,x2=x2,x1;y1,y2=y2,y1
            l=np.maximum(0,np.ceil((y1[good]-a)/h).astype(int))
            u=np.minimum(n-1,np.floor((y2[good]-a)/h).astype(int))
            count=np.maximum(0,u-l+1)
            if not count.sum():continue
            ix=np.repeat(np.arange(len(count)),count)
            j=(l+count-count.cumsum())[ix]+np.arange(len(ix))
            val=x1[good][ix]+((x2[good]-x1[good])/(y2[good]-y1[good]))[ix]*(a+h*j-y1[good][ix])
            np.maximum.at(q,j,val)
            np.maximum.at(q,np.maximum(0,j-1),val)
    return np.array([np.max(q[int((p-radius-a)/h):int((p+radius-a)/h)+1]) for p in centers])

def _max(t,lo,hi):
    q=t[(t[:,:,1].max(1)>=lo)&(t[:,:,1].min(1)<=hi)]
    if not len(q):return -1.e5
    return float(band(q,1,lo,hi)[:,:,0].max())

def _region(z,r,s,a,wall,straight):
    cfg=s.clip_cfg;w=cfg['width'];d=cfg['depth']
    half=w*.5+.60
    bottom=s.base;top=s.clip_height+bottom
    mid=bottom+.38*s.clip_height
    ts=local([wall],s,a)[:,:,[0,2]]
    # The separate horizontal landing flange is added after the shaped
    # ears. Keep the whole swept jaw above its top and the tabletop.
    floor=s.step+s.base+(1.1 if s.land>.01 else 0.)+.55
    z0=np.linspace(bottom,top,min(125,max(20,int(s.clip_height/1.35)+1)))
    # Exact midpoint of the upright jaw interval. In shallow shells
    # the valid window can be narrower than the coarse sampling grid.
    low=floor+half+.4
    high=top-half-.32
    if high>=low:z0=np.unique(np.r_[z0,(low+high)*.5])
    root=np.c_[np.interp(z0,z,r),z0]
    pts=np.c_[r,z]
    avail=[];grow=[]
    for angle in ([0] if straight else [0,5,10,15,20,25,30,35,40,45]):
        Q=rotation(angle);c,h=Q[0]
        edge=pts@Q.T
        if (np.diff(edge[:,1])<=0).any():continue
        centers=(root@Q.T)[:,1]
        proj=ts@Q.T
        block=_support(proj,centers,half+.5)
        if straight:
            # A straight jaw starts on the plan hull. The shell itself
            # can recede under that hull, leaving empty space at the root.
            block=np.maximum(block,float(r.max())-s.ear)
        for vc,b in zip(centers,block):
            if not np.isfinite(b):continue
            lo=vc-half;hi=vc+half
            if lo<edge[0,1] or hi>edge[-1,1]:continue
            R=np.r_[np.interp([lo,hi],edge[:,1],edge[:,0]),edge[(edge[:,1]>lo)&(edge[:,1]<hi),0]]
            end=float(R.max())
            topedge=max(end,b+d+1.45)
            zmid=vc*c+(end-d)*h
            if (lo-.4)*c+(end-d-1.1)*h<floor or hi*c+end*h>top-.32:continue
            score=abs(zmid-mid)*.072+angle*.013
            if end-b>=d+1.12 and end-R.min()<=d*.25-.12:
                avail.append((score+(end-R.min())*.31-.025*min(6.,end-b-d),angle,vc,end))
            elif hi*c+topedge*h<=top-.32:
                # Let the outer contour blend into a short tangent landing.
                # Do not thicken the complete wall or touch the cavity.
                zz0=(lo-.38)*c+topedge*h
                zz1=(hi+.38)*c+topedge*h
                zz=np.unique(np.r_[z,zz0,zz1])
                rz=np.interp(zz,z,r)
                ramp=(topedge-h*np.clip(zz,zz0,zz1))/c
                ramp-=.84*np.maximum(0.,zz0-zz)+1.45*np.maximum(0.,zz-zz1)
                add=np.maximum(0,ramp-rz)
                maximum=float(add.max())
                if maximum>max(15.,d*1.38):continue
                cost=score+maximum*.9+np.dot(np.diff(zz),add[1:]+add[:-1])/(2*w)
                grow.append((cost,angle,vc,topedge,zz0,zz1))
    for modes in (avail,grow):
        for choice in sorted(modes)[:14]:
            _,angle,vc,end=choice[:4]
            Q=rotation(angle);c,h=Q[0]
            if modes is avail:
                zn,rn=z,r
            else:
                low,high=choice[4:]
                # Include the two corners explicitly and keep all other
                # vertices well separated for the boolean and STL round trip.
                zn=np.sort(np.r_[z[(abs(z-low)>.12)&(abs(z-high)>.12)],low,high])
                rn0=np.interp(zn,z,r)
                peak=(end-h*np.clip(zn,low,high))/c
                peak-=.84*np.maximum(0.,low-zn)+1.45*np.maximum(0.,zn-high)
                rn=np.maximum(peak,rn0)
            ext=np.c_[rn,zn]@Q.T
            if (np.diff(ext[:,1])<=1.e-6).any():continue
            lo,hi=vc-half,vc+half
            et=np.r_[np.interp([lo,hi],ext[:,1],ext[:,0]),ext[(ext[:,1]>lo)&(ext[:,1]<hi),0]]
            end=float(et.max());u=end-d
            margin=u-_max(ts@Q.T,lo-.5,hi+.5)
            if margin<1.08 or et.min()-u < .75*d-.0001:continue
            delta=float(np.max(rn-np.interp(zn,z,r)))
            report=dict(angle=float(a),tilt=int(angle),u=u,v=float(vc),radial=float(c*u-h*vc),
                   height=float(h*u+c*vc),added=delta)
            return (zn,rn),report
    return None,None

def adjust(s,deg,z,r,wall,straight=False):
    # z in model coordinates; stations stored relative to the base bottom.
    if not allowed(s) or 'all' in s.clip_warnings:return z,r
    offset=s.step+s.base
    update,rec=_region(z+offset,r,s,deg,wall,straight)
    if rec is None:
        s.clip_warnings[deg]='Not enough room. Use a narrower clip or move the seam.'
        return z,r
    s.clip_plans[deg]=rec
    if rec['added']<1.e-6:return z,r
    return update[0]-offset,update[1]

def _area(t):
    p=t[:,1]-t[:,0];q=t[:,2]-t[:,0]
    return float(np.abs(p[:,0]*q[:,1]-p[:,1]*q[:,0]).sum()*.5)

def _verify(parts,s,rec):
    # Check BOTH final split pieces and the real printed base in the
    # assembled position. A gap anywhere on either pad disqualifies it.
    a=rec['angle'];tilt=rec['tilt'];cfg=s.clip_cfg
    B=rotation(tilt);u,v=rec['u'],rec['v'];w=cfg['width'];d=cfg['depth']
    t=local(parts,s,a)
    lip=t[:,:,1];eps=max(.00008,abs(u)*5.e-7)
    reach=.75*d
    for sign in (-1,1):
        patch=t[(abs(lip-sign*s.ear_t)<eps).all(1)][:,:,[0,2]]@B.T
        contact=band(band(patch,1,v-w*.5,v+w*.5),0,u,u+reach)
        if abs(_area(contact)-w*reach)>max(.001,w*reach*2e-5):
            return 'The jaws lack full contact on both sides'
    outside=np.concatenate([_cut(t,1,sign*(s.ear_t+eps),sign) for sign in (1,-1)])
    clearance=u-_max(outside[:,:,[0,2]]@B.T,v-w*.5-1.1,v+w*.5+1.1)
    if clearance<1.-eps:return 'The shell or base blocks clip insertion'
    back=_max(t[:,:,[0,2]]@B.T,v-w*.5-.25,v+w*.5+.25)
    if back-u>d+.4:return 'The clip spine would hit the outer edge'
    rec['clear']=round(min(clearance,100.),3);rec['bite']=round(reach,3)
    return ''

def _clash(rec,prior,cfg,t):
    # Oriented XY footprint of the opened clip, including the handles.
    def box(obj):
        a=math.radians(obj['tilt']);c=math.cos(a)
        u=basis(obj['angle'])[:2,:2]
        half=max(t+5.7,cfg['opening']*.5+4.6)
        radius=obj['radial']
        r0=radius-(cfg['width']*.5+1.1)*math.sin(a)-1.1
        r1=radius+c*(cfg['depth']+1.15*cfg['width'])+(cfg['width']*.5+1.1)*math.sin(a)
        return np.array([[r0,half],[r1,half],[r1,-half],[r0,-half]])@u,u
    b,ax=box(rec)
    for old in prior:
        q,ax1=box(old)
        for n in np.r_[ax,ax1]:
            x=b@n;y=q@n
            if x.min()>y.max()+.5 or y.min()>x.max()+.5:break
        else:return True
    return False

def verify(base,pieces,s):
    if not allowed(s):return None
    cfg=s.clip_cfg
    ok=[];fail=[]
    for i,a in enumerate(get_angles(s)):
        rec=s.clip_plans.get(a)
        if not rec:
            if 'all' not in s.clip_warnings:fail.append('Clip %d · '%(i+1)+s.clip_warnings.get(a,'No clip position found'))
            continue
        reason=_verify([base]+pieces,s,rec)
        if not reason and _clash(rec,ok,cfg,s.ear_t):reason='Adjacent clip handles may interfere'
        if reason:fail.append('Clip %d · '%(i+1)+reason)
        else:ok.append(dict(rec,index=i+1))
    if 'all' in s.clip_warnings:fail=[s.clip_warnings['all']]
    return json.dumps(dict(cfg=cfg,jaw=2*s.ear_t,stations=ok,issues=fail,total=len(pieces)),ensure_ascii=False)

def straight_tool(shell,s,tabs,angles,low,high):
    from .split import _mm_prisms
    import bpy
    vs=[];fs=[]
    for (poly,_,_),deg in zip(tabs,angles):
        u=_mm_vec(deg);end=float(poly[-1]@u)
        z,r=adjust(s,deg,np.array([low,high]),np.full(2,end),shell,True)
        # Base contour stays identical. Only the two exterior corners move.
        m=len(poly);start=len(vs)
        fs.append(tuple(range(start+m-1,start-1,-1)))
        for j,(a,b) in enumerate(zip(z,r)):
            p=poly.copy();p[-2:]+=(b-end)*u
            vs.extend((float(x),float(y),float(a)) for x,y in p)
            if j:
                for k in range(m):
                    v=start+(j-1)*m+k;w=start+(j-1)*m+(k+1)%m
                    fs.append((v,w,w+m,v+m))
        fs.append(tuple(range(len(vs)-m,len(vs))))
    if not any(x['added']>1e-6 for x in s.clip_plans.values()):
        return _mm_prisms([t[0] for t in tabs],low,high)
    mesh=bpy.data.meshes.new('CM Studio · Local clamp tab')
    mesh.from_pydata(vs,[],fs);mesh.update()
    return mesh
