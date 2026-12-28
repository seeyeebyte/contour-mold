# SPDX-License-Identifier: GPL-3.0-or-later
"""Co-moulded rib grids for the two blanket halves. Dimensions are mm.
The pitch is a design choice, not a deflection or durometer rating.
"""
import math
import numpy as np


def counts(size, gel, s, depth):
    style=getattr(s,'wrap_pattern','AUTO')
    if style=='RING':return (0,0)
    if style in ('CROSS','HALO'):return (1,1)
    if style=='GRID':return (int(s.wrap_cols),int(s.wrap_rows))
    # A thinner requested skin gives closer spacing. Both halves use the same
    # projected part to set the pitch, even for asymmetric cavities.
    # Deep pieces need thicker ribs. Keep a useful gap between their
    # drafted roots so automatic spacing does not make a near-solid block.
    pitch=max(min(52.,max(28.,gel*6.+19.)),min(90.,.80*depth))
    return tuple(max(1,min(8,math.ceil(float(d+2.*gel)/pitch))) for d in size)


def _clip(v,x,y,reach,soft=False):
    """Signed support planes of the convex footprint; avoid rectangular fins
    sticking out of curved edges. All values relative to the part, not the bore.
    """
    a=np.arange(48)*(2.*math.pi/48.)
    normals=np.column_stack((np.cos(a),np.sin(a)))
    h=np.full(48,-np.inf)
    for k in range(0,len(v),8192):
        h=np.maximum(h,(v[k:k+8192,:2]@normals.T).max(0))
    if soft:
        # Round abrupt changes of direction while staying outside the
        # convex footprint. The rim follows long sides on narrow shapes.
        for t in range(5):
            h=.5*h+.25*(np.roll(h,1)+np.roll(h,-1))/math.cos(2.*math.pi/len(a))
    d=np.full((x.size,y.size),-np.inf)
    for (u,w),limit in zip(normals,h):
        np.maximum(d,u*x+w*y-limit-reach,out=d)
    return d


def _centers(lo,hi,n,width,step):
    pitch=(hi-lo)/n
    if n>1 and pitch<width+max(3.,step*3.):
        raise ValueError('Ribs too close together. Reduce the counts or use automatic spacing.')
    return lo+pitch*(np.arange(n)+.5)


def add(inner,peak,xy,step,v,k,r,wall,land,gel,counts,halo=False,cache=None,inset=0.):
    rise=min(1.65,wall*.55)
    high=peak+rise
    # The flat crown is backed by wider, outward-drafted roots. Limit the
    # height-to-width ratio on tall pieces, even at coarse sampling pitches.
    width=max(4.2,5.2*step,min(16.,(high-land)*.158))
    half=.5*width
    reach=max(2.8,min(gel,8.)+.8)
    lo=v[:,:2].min(0)-reach
    hi=v[:,:2].max(0)+reach
    bore=xy+k*step
    xx,yy=np.ogrid[:inner.shape[0],:inner.shape[1]]
    x=xy[0]+xx*step
    y=xy[1]+yy*step
    # Width of the flat crown is measured in the contact plane.
    cols=_centers(lo[0],hi[0],counts[0],width,step)
    rows=_centers(lo[1],hi[1],counts[1],width,step)
    if halo:
        # Additional ribs divide the distance BETWEEN opposite edge ribs.
        # For one each this always places a true central cross.
        if counts[0]>1:cols=np.linspace(lo[0]+half+inset,hi[0]-half-inset,counts[0]+2)[1:-1]
        if counts[1]>1:rows=np.linspace(lo[1]+half+inset,hi[1]-half-inset,counts[1]+2)[1:-1]
        if any((hi[t]-lo[t]-width-2.*inset)/(counts[t]+1)<width+max(step*2,1.2) for t in (0,1)):
            raise ValueError('Perimeter support too close to the center ribs. Use fewer ribs or choose Cross.')
    dx=np.minimum.reduce([abs(x-t) for t in cols])
    dy=np.minimum.reduce([abs(y-t) for t in rows])
    if cache is not None and halo in cache:
        outside=cache[halo]
    else:
        outside=_clip(v,x,y,reach,halo)
        if cache is not None:cache[halo]=outside
    if halo and inset:
        if np.any(hi-lo<2.*inset+width*3+3.):raise ValueError('Outer ring inset too far. Reduce the inset.')
        outside=outside+inset
    d=np.maximum(np.minimum(dx,dy)-half,outside)
    if halo:
        # A single outward-drafted edge web joined to the central ribs.
        # Its flat band lies just inside the mould shoulder.
        d=np.minimum(d,np.abs(outside+half+step)-half)
    gap=np.hypot(xx-k[0],yy-k[1])*step-r
    # Where a rib crosses the wide mouth, split it into two short branches
    # and rejoin them beyond the mouth. Leave the trimmed sprue recessed.
    clear=1.1*step+rise/1.65
    if np.any((d<=0.)&(gap<clear+step)):
        d=np.minimum(d,gap-clear-width)
    # Keep even the smallest mould's four arms beyond the inlet. This local
    # expansion matters on tiny pieces when the pour width is set manually.
    if np.any((hi-lo)<2.*(r+clear+width+half)):
        shoulder=r+clear+width+half*1.4
        d=np.minimum(d,np.maximum(np.minimum(dx,dy)-half,
                     np.maximum(abs(x-bore[0]),abs(y-bore[1]))-shoulder))
    draft=max(.065,min(.14,3.6*step/max(high-land,1.)))
    z=high-np.maximum(0.,d)/draft
    z=np.minimum(z,peak+np.maximum(0.,gap-1.1*step)*1.65)
    np.maximum(inner,z,out=inner)
    if np.any(inner[[0,-1],:]>land+.001) or np.any(inner[:,[0,-1]]>land+.001):
        raise ValueError('Back ribs extend beyond the sampling area. Reduce the inlet diameter.')
    # Vent near the ends of level runs. Holes are confined to the hard
    # casting jacket. A light offset avoids tangency to the sampling lattice.
    top=(inner>=high-.0001)
    safe=top & (d<=-min(half*.65,1.1)) & (gap>=max(2.65,clear+1.15))
    tips=[]
    for axis,lines in enumerate((cols,rows)):
        for c in lines:
            run=np.argwhere(safe & (abs((x if axis==0 else y)-c)<.58*step))
            if not len(run):continue
            u=run[:,1-axis]
            for t in (u.argmin(),u.argmax()):
                p=xy+run[t]*step
                if all(np.linalg.norm(p-q[:2])>max(4.6,wall+.8) for q in tips):
                    tips.append(np.array([*p,.95,float(inner[tuple(run[t])])]))
    if halo:
        # Let air escape at the far corners of the connected outside web.
        band=np.argwhere(safe & (abs(outside+half+step)<=min(half*.5,step)))
        if len(band):
            for sign in ([-1,-1],[-1,1],[1,-1],[1,1]):
                pick=band[np.argmax(band@np.array(sign))]
                p=xy+pick*step
                if all(np.linalg.norm(p-q[:2])>max(7.,wall*2.) for q in tips):
                    tips.append(np.array([*p,.95,float(inner[tuple(pick)])]))
    if not len(tips):
        raise ValueError('No vent clearance at the rib peaks. Adjust the rib counts or reduce the inlet diameter.')
    return tips
