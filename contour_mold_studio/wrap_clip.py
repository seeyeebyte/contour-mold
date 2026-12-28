# SPDX-License-Identifier: GPL-3.0-or-later
"""Choose accessible parallel jaw lands on the XY parting face, in mm."""
import math
import json
import numpy as np
from .lugs import _edge

def summary(b,c):
    ears=json.loads(c.get('lugs','[]'))
    plan=json.loads(c.get('clip_plan') or '{}')
    if not ears:
        b.label(text='No projecting clamp tabs in this set',icon='INFO')
        return
    jaw=max(e['jaw'] for e in ears)
    b.label(text='Grip thickness · Pour %.1f / closed %.1f mm'%(jaw,2*(jaw-c['floor'])))
    if not plan:
        b.label(text='Clip dimensions not checked',icon='INFO')
    elif plan.get('warning'):
        b.label(text=plan['warning'],icon='ERROR')
        b.label(text='Clip check failed. Standard flange retained.')
    else:
        b.label(text='%s clip · %d per half, %d widened'%(plan['name'],len(ears),plan['added']),icon='CHECKMARK')
        b.label(text='Min contact %.1f mm · Force not checked'%min(e['grip'] for e in ears))
        for sign,label in ((-1,'left'),(1,'right')):
            heights=sorted(e['y']-plan['lower'] for e in ears if e['dir']==sign)
            for i in range(0,len(heights),4):
                b.label(text='A %s · %s mm from bottom'%(label,' / '.join('%g'%round(y,1) for y in heights[i:i+4])))
        b.label(text='Measure from the bottom edge to the clip center. Swap left and right for B.')

def setup(s,floor,t,lower):
    from . import clipfit
    jaw=max(floor+t,2*t)
    cfg=clipfit.config(s,jaw,wrap=True)
    cfg.update(added=0,lower=float(lower))
    from .jaw import require
    require(s,wrap=True,actual=(floor,t,None))
    return cfg

def _max_x(poly,sign,low,high):
    mid=poly[(poly[:,1]>=low)&(poly[:,1]<=high),0]*sign
    return float(max(_edge(poly,sign,np.array([low,high])).max(),mid.max(initial=-np.inf)))

def _sites(base,rim,plate,gates,floor,t,cfg):
    """A candidate's inner edge clears the shell for *both* closure modes.
    Its outer edge covers the jaw on both complete faces, accounting for
    the plate's overhanging registration lip and for taper across the width.
    """
    w=cfg['width'];d=cfg['depth']
    half=w*.5
    low,high=base[:,1].min(),base[:,1].max()
    h=high-low
    inset=half+4.7
    if h<2.*inset:return []
    need=min(6.,d*.65)
    count=min(8,max(2,math.ceil(h/72.)),int(h/(2*inset)))
    pairs=[]
    for sign in (-1,1):
        candidates=[]
        for y in np.linspace(low+inset,high-inset,max(61,min(321,math.ceil(h)))):
            y0,y1=y-half-.65,y+half+.65
            root=_max_x(base,sign,y0-.50,y1+.50)
            pmax=_max_x(plate,sign,y0,y1)
            rmax=_max_x(rim,sign,y-half,y+half)
            # Convex outline: minimum is always one of the two endpoints.
            rmin=float(_edge(rim,sign,np.array([y0,y1])).min())
            if not np.isfinite([root,rmin,pmax,rmax]).all():continue
            if any(y1>=start-r and sign*x+r+1.>root for x,start,end,r in gates):continue
            tip=rmin-.1
            grip=tip-(pmax-d)
            entry=rmax-d
            bonus=0.;extension=0.
            if entry<root+1.05 or grip<need+.1:
                # Move only this jaw-width section and its short runouts.
                # Keep an unbroken lip on the master board.
                bonus=max(root+d+1.25,pmax+need-d+.45)
                extension=bonus-rmin
                if extension>max(25.,1.65*d):continue
                tip=bonus-.10
                entry=max(rmax,bonus)-d
                grip=tip+d-max(pmax,bonus+min(1.8,d*.29))
            if grip<need:continue
            candidates.append(dict(dir=sign,y=float(y),tip=sign*float(tip),width=w,
               flat_width=w,grip=float(grip),jaw=float(floor+t),entry=float(entry),
               extension=float(extension),bonus=float(bonus)))
        if not candidates:return []
        # Prefer an existing flat over adding plastic, then prefer an even
        # distribution. Each handle has its own strip along the Y axis.
        for n in range(count,0,-1):
            selected=[]
            for j in range(n):
                target=low+(.5+j)*h/n
                lower=low+inset if not selected else selected[-1]['y']+2*inset
                upper=high-inset-2*inset*(n-1-j)
                choices=[e for e in candidates if lower-.001<=e['y']<=upper+.001 and
                         abs(e['y']-target)<=h/n*.42]
                if not choices:break
                selected.append(min(choices,key=lambda a:(
                    bool(a['bonus']),a['extension']+.14*abs(a['y']-target)-.13*a['grip'])))
            if len(selected)==n:
                if n>1 and h/n<w+20. and max(e['extension'] for e in selected)>w*.48:continue
                pairs.extend(selected);break
        else:return []
    return pairs

def _grow(poly,pads,offset):
    """Exact envelope of the original edge and piecewise linear pads.
    Include every crossing. Independently interpolated curves can cross the
    narrow locating lip, leaving thin vertical fins after the board cut."""
    out=[]
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        sign=1 if b[1]>a[1] else -1
        if abs(b[1]-a[1])<1.e-7:
            out.append(a);continue
        ya,yb=sorted((a[1],b[1]))
        active=[(cy+np.sign(cy-y)*offset,cx+offset) for d,y,cy,cx in pads
                if d==sign and ya<cy[-1]+offset and yb>cy[0]-offset]
        if not active:
            out.append(a);continue
        ys=np.unique(np.concatenate(([ya,yb],*[yy for yy,xx in active])))
        ys=ys[(ys>=ya)&(ys<=yb)]
        def lines(u):
            base=sign*(a[0]+(u-a[1])*(b[0]-a[0])/(b[1]-a[1]))
            return np.vstack([base,*[np.minimum(np.interp(u,yy,xx),
                          np.where((u>=yy[0])&(u<=yy[-1]),np.inf,base))
                          for yy,xx in active]])
        values=lines(ys)
        cuts=[]
        for i in range(len(values)):
            for j in range(i):
                diff=values[i]-values[j]
                cross=np.flatnonzero(diff[1:]*diff[:-1]<0.)
                cuts.extend(ys[cross]-np.diff(ys)[cross]*diff[cross]/np.diff(diff)[cross])
        if cuts:ys=np.unique(np.r_[ys,cuts])
        if sign<0:ys=ys[::-1]
        tallest=sign*lines(ys).max(0)
        for y,x in zip(ys[:-1],tallest[:-1]):
            out.append(np.array([x,y]))
    # Eliminate coplanar segments and vanishing edges before triangulation.
    poly=np.asarray(out)
    while True:
        before,after=np.roll(poly,1,axis=0),np.roll(poly,-1,axis=0)
        chord=after-before;v=poly-before
        dist=np.abs(chord[:,0]*v[:,1]-chord[:,1]*v[:,0])/np.maximum(np.linalg.norm(chord,axis=1),1e-12)
        i=dist.argmin()
        if dist[i]>.0003:break
        poly=np.delete(poly,i,axis=0)
    return poly

def _extend(rim,plate,seat,additions,depth):
    # Construct one pad, then dilate the same pad along both X and Y for
    # its matching recess and plate. This preserves clearance at steep turns.
    lip=min(1.8,depth*.29)
    pads=[]
    for e in additions:
        sign=e['dir'];y=e['y'];u=e['width']*.5
        dy=np.array([u+.85,u+1.50,u+4.35])
        span=np.r_[-dy[::-1],dy]
        end=np.array([-1.,1.])
        root=np.minimum.reduce([_edge(p,sign,y+end*(dy[-1]+offset))-offset
                                for p,offset in ((plate,lip),(seat,.25),(rim,0.))])
        tip=e['bonus']
        if not np.isfinite(root).all():raise ValueError('Not enough clearance at flange corners')
        x=min(tip-1.2,float(root.min())-.6)
        # Interpolation outside the pad must never contribute. Truncate
        # on an edge where each original polygon already covers the pad.
        pads.append((sign,y,y+span,np.array([x,tip-.36,tip,tip,tip-.36,x])))
    r,p,s=_grow(rim,pads,0.),_grow(plate,pads,lip),_grow(seat,pads,.25)
    # A gap can vanish on steep edges even if the designed tabs look
    # clear at their centre. For piecewise linear sides, test all knots.
    for inner,outer,tol in ((r,s,.24),(s,p,lip-.26)):
        yy=np.r_[inner[:,1],outer[:,1]]
        yy=yy[(yy>=inner[:,1].min())&(yy<inner[:,1].max())]
        for sign in (-1,1):
            gap=_edge(outer,sign,yy)-_edge(inner,sign,yy)
            if not np.isfinite(gap).all() or gap.min()<tol:
                raise ValueError('Not enough clearance between the flange and master plate step')
    return r,p,s

def plan(base,rim,plate,seat,gates,floor,t,cfg):
    sites=_sites(base,rim,plate,gates,floor,t,cfg)
    if not sites:
        cfg['warning']='No room for clips. Use a narrower clip or adjust the split.'
        return None
    additions=[e for e in sites if e.pop('extension')>0.]
    cfg['added']=len(additions)
    if additions:
        rim,plate,seat=_extend(rim,plate,seat,additions,cfg['depth'])
    return sites,rim,plate,seat
