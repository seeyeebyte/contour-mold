# SPDX-License-Identifier: GPL-3.0-or-later
"""Set a line of individual glyphs along the lower edge. All rotations rigid."""
import numpy as np

def enabled(s):
    return bool(getattr(s,'mark_arc',True) and s.mark_source=='TEXT')

def amount(w,span):
    # Angle of the outer glyph in radians. Limit the slope on tiny pieces.
    return min(.63,max(.34,.82*float(w)/max(float(span),.001)))

def curve(art,alpha):
    if not alpha:return art
    output=[]
    for kind,v,f,e in art:
        lo=v.min(0);hi=v.max(0);w,h=hi-lo
        if w<=0. or h<=0.:continue
        # Group the triangles of each character, including disconnected
        # dots and accents. Never warp a filled symbol or break a counter.
        intervals=np.sort(v[f,0],axis=1)[:,[0,-1]]
        parts=[]
        for l,r in intervals[np.argsort(intervals[:,0])]:
            if parts and l<=parts[-1][1]+1.e-8:parts[-1][1]=max(r,parts[-1][1])
            else:parts.append([l,r])
        if len(parts)<2:
            output.append((kind,v,f,e));continue
        centers=np.mean(parts,axis=1)
        idx=np.searchsorted(np.array(parts)[:,1]+1.e-8,v[:,0])
        cx=centers[idx]-(lo[0]+hi[0])/2
        x,y=(v-(lo+hi)*.5).T
        # The source mark is already mirrored. Use a symmetric arc so a
        # single turn of the silicone about Y restores the reading order.
        rad=w/(2*alpha)
        for _ in range(10):
            a=cx/rad
            co,si=np.cos(a),np.sin(a)
            q=np.c_[(rad-y)*si+(x-cx)*co, rad*(1-co)+y*co+(x-cx)*si]
            # On each angular sector keep the glyphs separated at all heights.
            u=np.arctan2(q[:,0],rad-q[:,1])*rad
            spans=np.array([(u[idx==j].min(),u[idx==j].max()) for j in range(len(parts))])
            if np.min(spans[1:,0]-spans[:-1,1])>.001*w:break
            rad*=1.2
        else:q=v.copy()
        q=q-(q.min(0)+q.max(0))*.5
        output.append((kind,q,f,e))
    return output
