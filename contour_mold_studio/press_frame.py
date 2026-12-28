# SPDX-License-Identifier: GPL-3.0-or-later
"""Split a press mold into a master plate and a lift-off, open-ended wall.
The registration holes are outside the continuous sealing land. Coordinates
are in A's local mating plane, Z=0. Both components print upright.
"""
import math
import bpy
import numpy as np
from . import pair, adaptive, circle, rounded, data_arrays, signed_volume, release_tmp
from .split import _mm_prisms, _mm_boolean
from .press_outline import _area, _gap, _resample, _loop, _smooth, _edt

LAND=8.
PIN=1.65


def _lip(rim, s):
    # Rasterize the actual outer wall and dilate it for a flat clamp land.
    pitch=max(.115,np.ptp(rim,axis=0).max()/560.)
    o=rim.min(0)-(LAND+3.)
    w,h=np.ceil((rim.max(0)+LAND+3.-o)/pitch).astype(int)
    x,y=np.ogrid[:w,:h]
    src=(rim-o)/pitch
    m=np.zeros((w,h),bool)
    for (a,b),(c,d) in zip(src,np.roll(src,-1,axis=0)):
        if abs(c-a)<1.e-9:continue
        i,j=math.ceil(min(a,c)),math.ceil(max(a,c))
        if i<j:m[i:j]^=y < (b+(x[i:j]-a)*((d-b)/(c-a)))
    dist=_edt(m,pitch)
    def loop(r):return _smooth(_loop(dist,r+pitch*.66,o,pitch),pitch,max(.52,2.7*pitch))
    return loop(LAND),loop(.5*LAND)


def plan(spec,s):
    X,Y,R,W=spec['X'],spec['Y'],spec['radius'],spec['wall']
    if spec.get('contour'):
        rim=spec['rim']
        flange,mid=_lip(rim,s)
    else:
        rim=rounded(X+W,Y+W,R+W)
        flange=rounded(X+W+LAND,Y+W+LAND,R+W+LAND)
        mid=rounded(X+W+LAND*.5,Y+W+LAND*.5,R+W+LAND*.5)
        spec['inset']=rounded(X-.58,Y-.58,R-.58)
    candidates=_resample(mid,180)
    gap=float(s.press_fit)
    keep=(_gap(candidates,flange)>PIN+gap+1.23)&(_gap(candidates,rim)>PIN+gap+1.23)
    pts=candidates[keep]
    if len(pts)<12:raise ValueError('No room to align the rim. Choose Rounded rectangle.')
    # A broad scalene triangle permits only the intended orientation.
    a=pts[np.argmax(pts[:,1]-.24*pts[:,0])]
    b=pts[np.argmax(np.linalg.norm(pts-a,axis=1))]
    d=b-a
    c=pts[np.argmax(np.abs((pts-a)@np.array([-d[1],d[0]])))]
    posts=np.asarray([a,b,c])
    t=min(3.,min(spec['depth'])-.24)
    if t<1.7:raise ValueError('Rim too thin at the bottom. Increase silicone thickness.')
    spec.update(detached=True,flange=flange,posts=posts,post_radius=PIN,post_fit=gap,
                flange_depth=float(t),press_grip=LAND,press_jaw=float(t+spec['floor']),
                print_width=np.ptp(flange,axis=0),press_span=float(np.max(np.abs(flange[:,0]))))


def _volume(mesh,expected,title):
    result=adaptive.straighten(mesh)
    measured=pair._validate(result,title)
    if abs(measured-expected)>max(.008,expected*1.7e-5):
        raise ValueError(title+'Volume check failed. Check the parting plane.')
    return result


def build(spec,side,gel,xy,rim,depth):
    from .wrap import mirror
    flange=mirror(spec['flange'],side)
    inset=mirror(spec['inset'],side)
    floor=spec['floor'];t=spec['flange_depth']
    pins=[circle(side*x,y,PIN,48) for x,y in spec['posts']]
    holes=[circle(side*x,y,PIN+spec['post_fit'],48) for x,y in spec['posts']]
    zpin=t-.30
    # A low shoulder overlaps the base. Its footprint ends just inside the
    # cavity wall. Cutting with the actual silicone preserves the half-master,
    # the mating keys and embossed mark and removes all wall material.
    volume=(_area(flange)*floor+_area(xy)*depth-signed_volume(*data_arrays(gel))
            +sum(_area(p) for p in pins)*zpin)
    # The tool's interior shoulder is cut away completely. Change only
    # that hidden construction edge if coplanar tessellation leaves a
    # sliver. Keep the real split plane, cavity and mark unchanged.
    def shoulders():
        yield inset
        if not spec.get('contour'):
            for d in (.72,.43,.91):
                yield mirror(rounded(spec['X']-d,spec['Y']-d,spec['radius']-d),side)
        else:
            for step in (.07,-.09):
                u=np.roll(inset,-1,axis=0)-np.roll(inset,1,axis=0)
                yield inset+step*(u/np.linalg.norm(u,axis=1)[:,None])[:,::-1]*[-1.,1.]
    for shape in shoulders():
        before=set(bpy.data.meshes)
        try:
            blank=pair._next(_mm_prisms([flange],-floor,0.),
                             _mm_prisms([shape],-.36,depth-.08),'UNION')
            body=_mm_boolean(blank,gel,'DIFFERENCE')
            release_tmp(blank)
            body=pair._next(body,_mm_prisms(pins,-.28,zpin),'UNION')
            body=_volume(body,volume,'Base with master')
            v,f=data_arrays(body)
            v[:,2]-=v[:,2].min()
            v=v.astype('f4').astype(float)
            if len(np.unique(v,axis=0))!=len(v) or adaptive.folded(v[f],f):
                raise ValueError('Base contains a sliver. Adjust the position.')
            break
        except ValueError as exc:
            reason=str(exc)
            for me in set(bpy.data.meshes)-before:release_tmp(me)
    else:
        raise ValueError(reason)
    # Independently mesh the open frame. The wall and foot have a positive
    # overlap. Cut the shared outline once all the way through the foot.
    outer=pair._next(_mm_prisms([flange],0.,t),_mm_prisms([rim],t-.48,depth),'UNION')
    ring=pair._next(outer,_mm_prisms([xy],-.27,depth+.27),'DIFFERENCE')
    ring=pair._next(ring,_mm_prisms(holes,-.32,t+.32),'DIFFERENCE')
    volume=(_area(flange)*t+_area(rim)*(depth-t)-_area(xy)*depth
            -sum(_area(p) for p in holes)*t)
    ring=_volume(ring,volume,'Removable rim')
    return body,ring
