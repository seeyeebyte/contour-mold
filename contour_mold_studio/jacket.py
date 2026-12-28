# SPDX-License-Identifier: GPL-3.0-or-later
import math
import numpy as np
from types import SimpleNamespace
from .split import get_angles, _mm_prisms, _mm_vec

def jacket(actual,f,dims,ports,s):
    from . import offset_body,shape,bool_next,rounded,circle
    # Independent Euclidean offset for the outside, plus a seating land,
    # reinforced split flanges, and collars around all through openings.
    X,Y,R,H=dims
    extra=SimpleNamespace(gel=s.gel+s.wall+.13,release=True,pitch=s.pitch,retry=getattr(s,"retry",0))
    extra.air_pad=getattr(s,"air_pad",None)
    from . import skirt
    skirt.outer(s,extra)
    body,*_=offset_body(actual,f,extra)
    w=s.wall
    reach=math.hypot(X,Y)+5
    stiff=max(s.ear_t if s.tabs else 0.,w+.35)
    # Keep a continuous printed land above the raised scarf.
    cap=max(w+.18,getattr(s,'lip_height',0.)+min(1.6,.67*w))
    lip=_mm_prisms([shape(dims,-1.1)],-s.step-2,cap)
    from .adaptive import flange,shaped_ears
    for theta in ([] if shaped_ears(s) else get_angles(s)):
        d=_mm_vec(theta); normal=np.array([-d[1],d[0]])
        base=np.stack((-d*stiff-normal*stiff,reach*d-normal*stiff,reach*d+normal*stiff,-d*stiff+normal*stiff))
        lip=bool_next(lip,_mm_prisms([base],0.,H+3.),'UNION')
    if s.support:
        from .adaptive import feet
        for k,poly in enumerate(feet(s,dims,True)):
            lip=bool_next(lip,skirt.foot(s,dims,k,poly,-.21-.07*k,H+1.7+.13*k,True),'UNION')
    for i,(x,y,r,z) in enumerate(ports):
        lip=bool_next(lip,_mm_prisms([circle(x,y,r+w+.09,72 if not i else 44)],.3,H+2.2),'UNION')
    body=bool_next(body,lip,'UNION')
    body=bool_next(body,_mm_prisms([shape(dims)],-s.step,H),'INTERSECT')
    if shaped_ears(s):
        ears=[flange(actual,theta,s,dims,body) for theta in get_angles(s)]
        for ear in ears:body=bool_next(body,ear,'UNION')
        reach+=s.ear*2.+5.+max((p['added'] for p in s.clip_plans.values()),default=0.)
        box=np.array([[-reach,-reach],[reach,-reach],[reach,reach],[-reach,reach]])
        body=bool_next(body,_mm_prisms([box],-s.step,H),'INTERSECT')
    return body
