# SPDX-License-Identifier: GPL-3.0-or-later
"""External alignment features in millimetres. The split feet straddle
seams so no closed vertical dowel traps either withdrawing half."""
import math, json, struct
import numpy as np
from .split import get_angles, _mm_vec, _mm_prisms, _mm_boolean
from . import clipfit
KEYS=('index_feet','index_side')
def guard(s):
    if not any(getattr(s,k,False) for k in KEYS):return
    if s.index_feet or s.index_side:
        angles=get_angles(s)
        gaps=[(b-a)%360 for a,b in zip(angles,angles[1:]+angles[:1])]
        if min(gaps)<89.99 or max(gaps)>180.01:
            raise ValueError('Alignment requires 90° to 180° between adjacent seams. Move the seams or disable alignment.')
    if s.index_feet and (s.land<7.99 or s.step<1.6):
        raise ValueError('Base pins need at least 8 mm of overhang and a 1.6 mm step.')
    if s.index_side:
        if not clipfit.allowed(s) or s.ear_t<2.39:
            raise ValueError('Seam keys require automatic clip checks, tabs at least 2.4 mm thick and no bolt holes.')
        cfg=clipfit.config(s,2*s.ear_t)
        if cfg['width']<9.99 or cfg['depth']<5.99:
            raise ValueError('Seam keys require a jaw width of at least 10 mm and a throat depth of at least 6 mm.')

def _loft(a,b):
    import bpy
    n=len(a)
    v=np.vstack([a,b])
    f=[tuple(range(n-1,-1,-1)),tuple(range(n,n*2))]
    for i in range(n):
        j=(i+1)%n
        f.append((i,j,j+n,i+n))
    if np.dot(np.cross(a[1]-a[0],a[2]-a[0]),b[0]-a[0])<0:f=[tuple(reversed(t)) for t in f]
    me=bpy.data.meshes.new('CM Studio · alignment')
    me.from_pydata(v.tolist(),[],f);me.update()
    return me

def _hit(poly,u):
    n=np.array([-u[1],u[0]])
    s=poly@n;d=poly@u
    mask=(s>=0)!=(np.roll(s,-1)>=0)
    return float((d[mask]-s[mask]*(np.roll(d,-1)-d)[mask]/(np.roll(s,-1)-s)[mask]).max())

def _post(dims,s,a,i,hole=False,z0=-.23):
    from . import shape
    r=3.48 if not i else 4.94
    u=_mm_vec(a);n=np.array([-u[1],u[0]])
    center=u*_hit(shape(dims,-r),u)
    # Four open sloping flanks shared by two opposite sockets. A flat,
    # asymmetric pair prevents accidental 180-degree assembly.
    def section(z):
        ra=2.18-.50*z+(.43 if hole else 0.)
        rb=1.30-.285*z+(.27 if hole else 0.)
        p=np.array([u*ra,n*rb,-u*ra,-n*rb])+center
        return np.c_[p,np.full(4,z-s.step)]
    top=1.36 if hole else 1.12
    return _loft(section(z0),section(top))

def _tooth(s,st,off,hole=False,z0=-.20):
    a=st['angle'];u=_mm_vec(a);n=np.array([u[1],-u[0]])
    cfg=s.clip_cfg
    q=clipfit.rotation(st['tilt'])
    center=np.array([st['u']+cfg['depth']*.38,st['v']+off])
    top=1.12 if hole else .90
    def section(t):
        width=min(2.18,cfg['depth']*.30)-1.07*t+(.28 if hole else 0.)
        ht=2.14-1.06*t+(.27 if hole else 0.)
        r,z=((np.array([[1,1],[-1,1],[-1,-1],[1,-1]])*[width,ht]+center)@q).T
        return np.c_[r[:,None]*u+n*t,z-s.step-s.base]
    return _loft(section(z0),section(top))

def _collapse_roundoff(mesh):
    # Oblique keys cut through the existing triangulation of a planar seam.
    # Collapse only edges shorter than float32 noise on the exported part.
    from . import data_arrays,from_arrays,release_tmp
    v,f=data_arrays(mesh)
    scale=max(1.,float(np.max(abs(v))))
    tol=max(1.e-5,scale*3.6e-7)
    a=f.ravel();b=np.roll(f,1,axis=1).ravel()
    delta=v[a]-v[b]
    tiny=np.einsum('ij,ij->i',delta,delta)<tol*tol
    if not tiny.any():return mesh
    reps=np.arange(len(v))
    for i,j in zip(a[tiny],b[tiny]):
        while reps[i]!=i:i=reps[i]
        while reps[j]!=j:j=reps[j]
        reps[max(i,j)]=min(i,j)
    while np.any(reps!=reps[reps]):reps=reps[reps]
    g=reps[f]
    g=g[(g!=np.roll(g,1,axis=1)).all(1)]
    used,rev=np.unique(g.ravel(),return_inverse=True)
    new=from_arrays('CM Studio · seam',v[used],rev.reshape(-1,3))
    release_tmp(mesh)
    return new

def _checked(me,tools,op,expected):
    from . import signed_volume,data_arrays,release_tmp,check_solid,connected,adaptive,from_arrays
    before=signed_volume(*data_arrays(me))
    vv=[];ff=[];n=0
    for t in tools:
        v,f=data_arrays(t);release_tmp(t)
        vv.append(v);ff.append(f+n);n+=len(v)
    tool=from_arrays('CM Studio · indexing',np.vstack(vv),np.vstack(ff))
    # Solver triangulation of long planar faces perturbs volume at float32
    # precision. Use a dimensional tolerance, still below 0.1 mm^3 on a tray.
    radius=max(20.,abs(np.vstack(vv)).max())
    tol=max(.018,min(.38,radius*radius*.000025),expected*.002)
    try:
        result=_mm_boolean(me,tool,op)
        try:
            result=adaptive.straighten(_collapse_roundoff(result))
            v,f=data_arrays(result)
            check_solid(v,f,'Alignment features')
            delta=(signed_volume(v,f)-before)*(1. if op=='UNION' else -1.)
            if abs(delta-expected)>tol or not connected(result):
                raise ValueError('The alignment feature extends beyond the flange. Widen the flange or move the seam.')
            v[:,2]-=v[:,2].min()
            vp=v.astype(np.float32).astype(float)
            if adaptive.folded(vp[f],f) or len(np.unique(vp,axis=0))!=len(vp):
                raise ValueError('Alignment key too close to the mesh edge. Rotate the seam slightly.')
        except ValueError:
            release_tmp(result)
            raise
        release_tmp(me)
        return result
    finally:release_tmp(tool)

def _volume(me):
    from . import signed_volume,data_arrays,release_tmp
    try:return signed_volume(*data_arrays(me))
    finally:release_tmp(me)

def add_posts(plate,dims,s):
    angles=get_angles(s)
    positive=[_post(dims,s,a,i) for i,a in enumerate(angles)]
    total=sum(_volume(_post(dims,s,a,i,False,0)) for i,a in enumerate(angles))
    return _checked(plate,positive,'UNION',total)

def attach(pieces,dims,s):
    angles=get_angles(s)
    info=dict(posts=0,teeth=0)
    cuts=[[] for a in angles];adds=[[] for a in angles]
    for i,a in enumerate(angles):
        if s.index_feet:
            half=_volume(_post(dims,s,a,i,True,0))*.5
            for k in (i-1,i):cuts[k].append((_post(dims,s,a,i,True),half))
            info['posts']+=1
        if s.index_side:
            st=s.clip_plans.get(a)
            if not st:raise ValueError('A seam lacks flat space for a key. Use a narrower clip or disable seam keys.')
            w=s.clip_cfg['width']
            nr=max(1,min(3,int(w/7.)))
            for off in (np.arange(nr)-(nr-1)*.5)*min(9.,w/nr):
                for hole in (True,False):
                    dst=cuts[i] if hole else adds[i-1]
                    dst.append((_tooth(s,st,off,hole),_volume(_tooth(s,st,off,hole,0))))
                info['teeth']+=1
    for op,group in [('DIFFERENCE',cuts),('UNION',adds)]:
        for i,pairs in enumerate(group):
            if pairs:pieces[i]=_checked(pieces[i],[a for a,b in pairs],op,sum(b for a,b in pairs))
    return json.dumps(info)

def controls(b,s):
    b.prop(s,'index_feet')
    b.prop(s,'index_side')
    if s.index_feet:
        b.prop(s,'fit',text='Step clearance per side (mm)')
        b.label(text='Test the fit. Check for base warping and first-layer spread.')
    if s.index_feet and (s.land<7.99 or s.step<1.6):b.label(text='Overhang ≥ 8 mm · Step ≥ 1.6 mm',icon='ERROR')
    if s.index_side:
        b.label(text='Tapered keys align the seams. Use clips to hold them shut.')
        if not clipfit.allowed(s) or s.ear_t<2.39:
            b.label(text='Use auto placement, no bolts and tabs ≥ 2.4 mm',icon='ERROR')

def spring(gap,depth,height,preload=.20):
    """U profile printed flat, one-piece spring coupon, unloaded dimensions.
    'gap' is the stack, not the working opening of a commercial clip.
    Flat lead and radiused shoulders. Geometry only, not a force prediction."""
    h=gap*.5
    e=h+.41
    p=h-preload*.5
    # Coordinates: +x points out of the seam. Jaw contacts start 1.45 mm
    # inboard of the nose and end just before the two filleted roots.
    d=depth
    root=d+.82
    out=e+1.72
    side=[(0.,e+.19),(1.37,p),(2.61,p),(3.55,e),(root-1.06,e)]
    # Stress relief in the corner at the back.
    side.extend((root-1.06+1.06*math.sin(t),e-1.06+1.06*math.cos(t))
                for t in np.linspace(.0,math.pi/2.,10)[1:])
    ext=[(root+2.27,e-.08)]
    ext.extend((root+.47+1.80*math.cos(t),e-.08+1.80*math.sin(t))
               for t in np.linspace(0.,math.pi/2.,14)[1:])
    ext+=[(1.16,out),(.38,out-.21),(0.,out-.58)]
    xy=np.array(side+[(x,-y) for x,y in reversed(side)]+[(x,-y) for x,y in reversed(ext)]+ext)
    # Round transitions without reducing the straight seating pads.
    pts=[]
    for k,b in enumerate(xy):
        a=xy[k-1]-b;c=xy[(k+1)%len(xy)]-b
        da=np.linalg.norm(a);dc=np.linalg.norm(c)
        l=min(.38*min(da,dc),.29)
        for t in np.linspace(0.,1.,5):
            pts.append(b+((1.-t)**2/da*a+t*t/dc*c)*l)
    return _mm_prisms([np.array(pts)],0.,height)

def can_spring(rec):
    cfg=rec.get('cfg',{})
    return (not rec.get('issues') and rec.get('stations') and 4.79<=rec['jaw']<=8.01
            and cfg['depth']>=6. and cfg['width']>=(8. if cfg.get('short_trial') else 10.))

def spring_stl(rec):
    from . import data_arrays,check_solid,release_tmp
    cfg=rec['cfg']
    # Shorter than the reserved jaw. The nose and roots avoid the shell
    # and do not foul the outer edge of the flange.
    tool=spring(rec['jaw'],cfg['depth'],min(13.,cfg['width']-.8))
    try:
        v,f=data_arrays(tool)
        check_solid(v,f,'Test clip')
        t=v[f]
        n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
        n/=np.linalg.norm(n,axis=1)[:,None]
        data=np.zeros(len(f),dtype=[('n','<f4',(3,)),('p','<f4',(3,3)),('attr','<u2')])
        data['n']=n;data['p']=t
        label='CM-Studio-Uclip-TEST-%.2fmm.stl'%rec['jaw']
        return label,struct.pack('<80sI',b'Contour Mold Studio / spring test / mm',len(f))+data.tobytes()
    finally:release_tmp(tool)
