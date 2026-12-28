# SPDX-License-Identifier: GPL-3.0-or-later
"""Split silicone blankets, each cast under a removable, reusable jacket.
Tray coordinates: Z=0 is the parting plane; +Z is the direction to lift the
hard shell. A and B use one common gasket outline and mirrored key centres.
All dimensions are in mm. No voxel resampling of the master or cavity faces.
"""
import math
import numpy as np
from . import arc
import bpy
from mathutils.geometry import delaunay_2d_cdt
from . import (from_arrays, data_arrays, check_solid, signed_volume, connected,
               release_tmp, circle, adaptive, releasecheck, pair)
from .split import _mm_prisms, _mm_boolean

def boundary(xy,extra,n=96):
    # Conservative intersection of supporting half-planes, with circular offset.
    t=(np.arange(n)+.139)*2*math.pi/n
    normal=np.c_[np.cos(t),np.sin(t)]
    b=np.full(n,-np.inf)
    for i in range(0,len(xy),16384):
        b=np.maximum(b,(xy[i:i+16384]@normal.T).max(0))
    b+=extra
    a=np.stack([normal,np.roll(normal,-1,0)],axis=1)
    return np.linalg.solve(a,np.c_[b,np.roll(b,-1)][:,:,None])[:,:,0]

def mirror(xy,side):
    return xy if side==1 else xy[::-1]*[-1.,1.]

def _top(v,f,origin,step,dims):
    """Outermost height in each viewing ray plus samples of sharp/edge features."""
    xy=(v[:,:2]-origin)/step
    h=np.full(tuple(dims),-1.e5,np.float32)
    for i,z in releasecheck._intersections(xy,v[:,2],f,dims):
        np.maximum.at(h.ravel(),i,z)
    # Boundaries and thin creases must survive even if no sample falls on a face.
    # On a regular surface the triangle extremum in a cell is at a vertex,
    # a grid point, or the intersection of an edge and a cell edge.
    p=np.rint(xy).astype(int)
    np.maximum.at(h,(p[:,0],p[:,1]),v[:,2])
    for k in (0,1):
        for i in range(0,len(f),10000):
            u=f[i:i+10000]
            a=u.ravel();b=np.roll(u,-1,axis=1).ravel()
            ok=(xy[a,k]<xy[b,k])
            a,b=a[ok],b[ok]
            start=np.floor(xy[a,k]).astype(int)+1
            count=np.maximum(0,np.ceil(xy[b,k]).astype(int)-start)
            if not count.sum():continue
            j=np.repeat(np.arange(len(a)),count)
            t=(start+count-np.cumsum(count))[j]+np.arange(len(j))
            a,b=a[j],b[j]
            q=(t-xy[a,k])/(xy[b,k]-xy[a,k])
            w=xy[a,1-k]+q*(xy[b,1-k]-xy[a,1-k])
            z=v[a,2]+q*(v[b,2]-v[a,2])
            np.maximum.at(h if k==0 else h.T,(t,np.rint(w).astype(int)),z)
    h[h < -.001]=-1.e5
    return h

def inflate(h,r,step):
    """Parallel surface of a column envelope using a rolling spherical cap.
    XY guard accounts for raster sampling and triangular interpolation.
    Discontinuous overhangs are swept to the parting plane for jacket release.
    """
    active=np.argwhere(h>-1.e4)
    if not len(active):raise ValueError('One side of the parting plane is empty. Reduce the offset.')
    ans=np.full_like(h,-1.e5)
    guard=1.70
    width=math.ceil(r/step+guard)
    for i in range(-width,width+1):
        span=max(abs(i)-guard,0.)*step
        if span>=r:continue
        src=slice(max(-i,0),min(h.shape[0],h.shape[0]-i))
        dst=slice(max(i,0),min(h.shape[0],h.shape[0]+i))
        m=int(math.sqrt(max(0.,r*r-span*span))/step+guard)
        for j in range(-m,m+1):
            delta=math.sqrt(max(0.,r*r-span**2-(max(0.,abs(j)-guard)*step)**2))
            col=slice(max(-j,0),min(h.shape[1],h.shape[1]-j))
            block=ans[dst,max(j,0):min(h.shape[1],h.shape[1]+j)]
            np.maximum(block,h[src,col]+delta,out=block)
    return ans

def _rim(roof,xy,pitch,inner):
    # Uniform pitch at the shoulder. Keep one ring of flat points so Delaunay
    # cannot bridge an empty area with a high face or create an inward hook.
    mask=roof>inner+.001
    if mask.any():
        q=np.pad(mask,1)
        mask=np.logical_or.reduce([q[i:i+mask.shape[0],j:j+mask.shape[1]]
                                   for i in range(3) for j in range(3)])
    idx=np.argwhere(mask)
    return np.c_[xy+idx*pitch,roof[tuple(idx.T)]]

def cap(points,ring,height,low):
    n=len(ring)
    pts=np.vstack((np.c_[ring,np.full(n,height)],points))
    # Convex landing flange is the outer hull. Build the roof in one piece
    # to avoid cuts through long, almost coplanar triangles.
    xy,_,faces,ids,_,_=delaunay_2d_cdt(pts[:,:2].tolist(),[],[],0,.000006,True)
    if len(xy)!=len(pts):raise ValueError('Overlapping top surface samples. Adjust the spacing slightly.')
    idx=np.fromiter((g[0] for g in ids),int,len(ids))
    tri=idx[np.asarray(faces,int)]
    j=np.arange(n);k=np.roll(j,-1);a=len(pts)
    vertices=np.vstack((pts,np.c_[ring,np.full(n,low)],[*ring.mean(0),low]))
    tri=np.vstack((tri,np.c_[j+a,k+a,k],np.c_[j+a,k,j],np.c_[k+a,j+a,np.full(n,n+a)]))
    check_solid(vertices,tri,'Fitted top surface')
    return vertices,tri

def _foot(inner,peak,xy,step,v,k,r,wall,land,gel):
    """Cast a broad, drafted, level annulus into the rubber itself.

    The supporting plane sits above the trimmed inlet by less than the
    rigid wall. This leaves positive head at the inlet during pouring.
    The jacket's parallel offset of this annulus supports it in the same
    inverted position. The master and the mating surface are untouched.
    """
    size=np.ptp(v[:,:2],axis=0)
    width=max(4.2,step*5,min(15.,max(size.min()*.065,(peak-land)*.21)))
    nominal=np.maximum(.265*size+min(gel,6.)*.65,r+max(width*.5+1.9,wall+2.2+max(.6,step)))
    port=xy+k*step
    centre=(v[:,:2].max(0)+v[:,:2].min(0))*.5
    # Restrict the bias towards off-axis pour holes, so the rim still
    # straddles the centre. Clip only the arc beneath an eccentric opening.
    shift=(port-centre)*.40
    shift/=max(1.,np.linalg.norm(shift/nominal)/.32)
    centre+=shift
    ii,jj=np.ogrid[:inner.shape[0],:inner.shape[1]]
    x=xy[0]+ii*step-centre[0];y=xy[1]+jj*step-centre[1]
    rx,ry=nominal
    t=np.sqrt((x/rx)**2+(y/ry)**2)
    # Signed distance, linearised about the ellipse. Cap the scale near
    # the centre to keep the relief open in very elongated silhouettes.
    q=np.hypot(x/(rx*rx),y/(ry*ry))
    dist=np.abs(t-1.)*np.maximum(min(rx,ry),t/(q+1.e-12))
    rise=min(1.65,wall*.55)
    high=peak+rise
    # A sloping root with a flat crown. Fill from below through the land.
    side=np.maximum(0.,dist-width*.5)
    height=high-side/max(.103,min(.22,2.9*step/max(peak-land,1.)))
    gap=np.hypot(ii-k[0],jj-k[1])*step-r
    height=np.minimum(height,peak+np.maximum(0.,gap-1.1*step)*1.65)
    np.maximum(inner,height,out=inner)
    if np.any(inner[[0,-1],:]>land+.001) or np.any(inner[:,[0,-1]]>land+.001):
        raise ValueError('Support ring extends beyond the sampling area. Adjust the inlet or orientation.')
    # Prefer two drillings on opposing sides of the crest. No raised
    # chimney is required here. All low peaks vent below the bearing plane.
    ok=(inner>=high-.0001)&(gap>wall+2.2)&(dist<width*.22)
    pts=np.argwhere(ok)
    if not len(pts):raise ValueError('Support ring too narrow. Reduce the inlet diameter.')
    candidates=xy+pts*step
    choose=[]
    for sign in (-1.,1.):
        target=centre+np.array([rx*sign,0.])
        i=((candidates-target)**2).sum(1).argmin()
        p=candidates[i]
        if all(np.linalg.norm(p-a[:2])>wall+2.5 for a in choose):
            choose.append(np.array([*p,.95,float(inner[tuple(pts[i])])]))
    return choose

def _base(v,f,gel,wall,inlet,land,step,foot):
    pad=gel+wall+step*9+inlet*.5+4
    if foot:pad+=10.+max(0.,v[:,2].max())*.21
    origin=v[:,:2].min(0)-pad-step*np.array([.4381,.2633])
    dims=np.ceil((v[:,:2].max(0)+pad-origin)/step).astype(int)+2
    h=_top(v,f,origin,step,dims)
    inner=np.maximum(inflate(h,gel,step),land)
    # Broaden the fill neck locally over a high point. A level rim, independent
    # of the product cavity, is reachable from above during both silicone pours.
    peak=float(inner.max())
    choices=np.argwhere(inner>=peak-.0001)
    if peak<=land+.07:raise ValueError('Mold half too shallow. Increase silicone thickness or move the parting plane.')
    k=choices[np.argmin(np.sum((origin+choices*step)**2,axis=1))]
    center=origin+k*step
    ii,jj=np.ogrid[:dims[0],:dims[1]]
    r=inlet*.5
    d=np.sqrt((ii-k[0])**2+(jj-k[1])**2)*step
    # A local inlet plateau opens into the highest part of the cavity.
    ring=d<r+step*1.75+2.0
    inner[ring]=np.maximum(inner[ring],peak-np.maximum(0,d[ring]-r-step*1.75)*1.9)
    return inner,peak,origin,k,r

def _roof(base,v,gel,wall,land,step,vents,foot,grid,halo,inset):
    inner,peak,origin,k,r=base
    center=origin+k*step
    ports=[(*center,r,peak)]
    if foot and grid[0]:
        from . import ribs
        ports.extend(ribs.add(inner,peak,origin,step,v,k,r,wall,land,gel,grid,halo,inset=inset))
    elif foot:
        ports.extend(_foot(inner,peak,origin,step,v,k,r,wall,land,gel))
    from . import airpath
    ports,potential,stats=airpath.split_plan(inner,origin,step,k,r,land,gel,wall,vents,ports[1:])
    # Re-grow the *actual* inner roof for a jacket of its own thickness.
    seeds=inner.copy();seeds[seeds<=land+.0001]=-1.e5
    outer=np.maximum(inflate(seeds,wall,step),land+wall)
    return (_rim(inner,origin,step,land),_rim(outer,origin,step,land+wall),ports,potential),stats

def _valid(me,title):
    # Blender's Boolean solver can return duplicate seam vertices at
    # float32 boundaries. Only weld within 0.000045 mm and revalidate.
    verts,_=data_arrays(me)
    if len(np.unique(np.round(verts,4),axis=0))!=len(verts):
        import bmesh
        bm=bmesh.new()
        try:
            bm.from_mesh(me)
            bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=.000045)
            bm.to_mesh(me);me.update()
        finally:bm.free()
    me=adaptive.straighten(me)
    vol=pair._validate(me,title)
    v,f=data_arrays(me)
    if len(np.unique(v,axis=0))!=len(v) or adaptive.folded(v[f],f):
        raise ValueError(title+' contains a sliver. Adjust the spacing or offset slightly.')
    return me,vol

def _cover(inner,outer,ports,wall,n,rim=None,thick=None,extended=False):
    # Both walls end at exactly z=0. Join their rims by index, avoiding
    # slivers where a cutter would cross the long triangles of a flat land.
    a,fa=outer;b,fb=inner
    i=np.arange(n)+len(a)-1-n
    j=np.roll(i,-1)
    k=i+len(b)-1;l=np.roll(k,-1)
    v=np.vstack((a[:-1],b[:-1]))
    f=np.vstack((fa[:-n],fb[:-n,::-1]+len(a)-1,np.c_[j,i,k],np.c_[j,k,l]))
    if rim is not None:
        from . import rails
        v,f=rails.bridge(a,b,fa,fb,n,rim,thick,extended)
    check_solid(v,f,'rigid shell')
    shell=from_arrays('Fitted rigid shell',v,f)
    peak=ports[0,3]
    bearing=float(b[:,2].max())
    top=bearing+wall
    end=top-min(.9,.40*wall)
    raised=False
    for i,(x,y,r,z) in enumerate(ports):
        if i and z<bearing-.001:
            raised=True
            ring=circle(x+.003,y+.001,r+min(1.65,wall),36)
            # Build risers on the outside of the cover, then re-trim the
            # inner face so no tube can protrude into the silicone cavity.
            tube=_mm_prisms([ring],max(.08,z-.35),end)
            shell=pair._next(shell,tube,'UNION')
    if raised:
        cutter=b.copy()
        cutter[-n-1:,2]=-2.
        trimmed=pair._bool(shell,from_arrays('Pour area',cutter,fb),'DIFFERENCE')
        release_tmp(shell);shell=trimmed
    bores=[circle(x,y,r,64 if not i else 32) for i,(x,y,r,z) in enumerate(ports)]
    shell=pair._next(shell,_mm_prisms(bores,-.25,max(top,float(a[:,2].max()))+2.),'DIFFERENCE')
    return _valid(shell,'Fitted support shell')[0]

def _try_stamp(mesh,spec,s,side):
    from . import wrap_keys
    out,note=wrap_keys.stamp(bpy.context,mesh.copy(),spec,s,side)
    if not note.startswith('Logo skipped') or 'thin faces' not in note.casefold():
        return out,note
    # Some symmetric meshes leave multiple nearly identical equator
    # vertices on the split. Clean a disposable copy with the same tolerance
    # used for final validation. Keep the uncut original on any failure.
    existing=set(bpy.data.meshes)
    try:
        clean,_=_valid(mesh.copy(),'Logo underside')
        clean,report=wrap_keys.stamp(bpy.context,clean,spec,s,side)
        if not report.startswith('Logo skipped'):
            release_tmp(out)
            return clean,report
    except ValueError:
        pass
    for obj in set(bpy.data.meshes)-existing:
        release_tmp(obj)
    return out,note

def _stamp_matrix(v,f,s,side,spec,plate,depth,gates):
    from . import wrap_keys
    # This disposable mold uses the same contact face for the positive tray
    # and its matching negative rubber, including the recessed signature.
    z=float(depth)+5.
    xy=plate
    mat=_mm_prisms([xy],0.,z)
    block=signed_volume(*data_arrays(mat))
    master=from_arrays('Half master',v,f)
    mat=pair._next(mat,master,'DIFFERENCE')
    half=block-signed_volume(*data_arrays(mat))
    if half<.001:raise ValueError('Parting plane misses the original. Move the parting plane.')
    for x,y0,y1,r in gates:
        mat=pair._next(mat,pair._channel(side*x,y0,y1,r),'DIFFERENCE')
    for x,y,r,h in spec['keys']:
        key=pair._cone(side*x,y,r,h,side,s.pair_play)
        mat=pair._next(mat,key,'UNION' if side==1 else 'DIFFERENCE')
    return mat,half

def make(v,f,s):
    from . import jaw
    jaw.require(s,wrap=True)
    # Keep the unmodified, validated rail as a fallback if the local blend
    # or the on-mesh clearance check fails. Never report this fallback as fit.
    touched=[]
    try:return _checked(v,f,s,False,touched)
    except ValueError:
        if not touched:raise
        return _checked(v,f,s,True,[])

def _checked(v,f,s,manual,touched):
    # A changed sampling lattice may resolve submicron tangencies in the
    # disposable covers. Never change the source or the chosen split.
    for jitter in (1.,1.05,.982,1.024):
        old=set(bpy.data.meshes)
        try:
            parts,spec=_make(v,f,s,jitter,manual,touched)
            import json
            from .deskcheck import audit
            spec['audit']=json.dumps(audit(parts,dict(spec,_master=(v,f))))
            return parts,spec
        except ValueError as exc:
            for me in set(bpy.data.meshes)-old:release_tmp(me)
            if jitter==1.024 or not any(t.casefold() in str(exc).casefold() for t in ('sliver','duplicate faces','top surface','rib tops','volume mismatch','disconnected','insufficient flat area','height mismatch','blocked above','height mismatch','cavity height mismatch')):raise

def _make(v,f,s,jitter,manual=False,touched=None):
    from . import wrap_keys
    check_solid(v,f,'3D master')
    axis=s.pair_axis;shift=s.pair_shift
    gel=float(s.pair_skin);wall=float(s.pair_board)
    a=v@pair.basis(axis).T;a[:,2]-=shift
    if min(-a[:,2].min(),a[:,2].max())<.3:raise ValueError('Move the parting plane so the master has thickness on both sides.')
    size=np.ptp(a[:,:2],axis=0)
    step=max(.26,min(.76,float(size.max())/155.),float(size.max())/245.,gel/18,wall/12)*jitter
    inlet=float(s.wrap_inlet) if not s.wrap_auto else round(min(36.,max(12.,float(size.min())*.23)),1)
    platepts=[];roofs=[]
    for side in (1,-1):
        p=a*[side,1.,side]
        p[np.abs(p[:,2])<.000008,2]=0.
        platepts.append(p)
    # Add the signature and pins outside both projections. Re-use one common
    # rim for the two castings, including when the parting plane is off centre.
    land=max(3.5,min(gel,5.),min(2.70,max(1.2,s.pair_key*.335))+s.pair_play+1.)
    gates=[]
    if s.pair_feed:
        gates=pair._feeds(a,f,a[:,1].max()+100,s.pair_runner*.5,s.pair_vents,s.pair_vent*.5)
        land=max(land,max(g[3] for g in gates)+1.12)
    foot=bool(getattr(s,'wrap_foot',True))
    light=foot and s.wrap_pattern in ("FINS","CASE")
    stats=[]
    from . import ribs
    grid=ribs.counts(size,gel,s,float(np.abs(a[:,2]).max())) if foot and not light else (0,0)
    halo=foot and (s.wrap_pattern=='HALO' or (s.wrap_pattern=='GRID' and s.wrap_edge))
    bases=[_base(p,f,gel,wall,inlet,land,step,foot) for p in platepts]
    options=[]
    target=0.
    inset=float(s.wrap_inset) if halo else 0.
    if foot and s.wrap_pattern=='AUTO':
        from . import choose
        grid,halo,inset,target,options=choose.plan(bases,platepts,f,step,gel,wall,land,s,gates,grid,signed_volume(v,f))
    for p,base in zip(platepts,bases):
        if light:
            from . import lean
            profile,score=lean.roof(base,p,gel,wall,land,step,s)
            roofs.append(profile);stats.append(score)
            continue
        profile,score=_roof(base,p,gel,wall,land,step,s.wrap_bleed,foot,grid,halo,inset)
        roofs.append(profile);stats.append(score)
    silhouette=np.vstack([a[:,:2]]+[r[0][:,:2]*[side,1.] for side,r in zip((1,-1),roofs)])
    rim=boundary(silhouette,max(.65,step*.5))
    spec=wrap_keys.plan(rim,float(s.pair_key),float(s.pair_play),s.use_mark,gates,arc.enabled(s))
    skirt=spec['seam']
    land=max(land,float(max(k[3] for k in spec['keys']))+s.pair_play+1.)
    edge=np.roll(skirt,-1,axis=0)-skirt
    norm=edge[:,::-1]*[1.,-1.]/np.linalg.norm(edge,axis=1)[:,None]
    mitre=norm+np.roll(norm,1,axis=0)
    flange=skirt+mitre*((wall+max(6.,4.*step))/(mitre*norm).sum(1))[:,None]
    enabled=getattr(s,'wrap_lugs',True)
    rail=enabled and getattr(s,'wrap_style','RAIL')=='RAIL'
    thick=min(float(getattr(s,'wrap_thick',4.)),land+wall-.35)
    if rail and len(gates):
        # Leave material around an optional product runner. A circular
        # channel tangent to the outside would produce a zero-width edge.
        thick=max(thick,max(float(g[3]) for g in gates)+1.4)
    if rail:
        from . import rails
        outline=rails.outline(flange,float(getattr(s,'wrap_reach',15.)))
    else:outline=flange
    plate=boundary(outline,2.2)
    for g in gates:
        g[2]=plate[:,1].max()+1.
        for k in spec['keys']:
            dx=abs(g[0]-k[0]);dy=max(0.,g[1]-k[1])
            if dx*dx+dy*dy < (g[3]+k[2]+s.pair_play+1.)**2:raise ValueError('Sprue too close to the alignment pins. Reduce the sprue diameter.')
    floor=pair.base_depth(s,max(k[3] for k in spec['keys']))
    clips=[];cfg={};modified=False
    seat=boundary(outline,.25)
    if enabled:
        from . import lugs, wrap_clip
        if getattr(s,'wrap_clip_auto',False):
            t=thick if rail else lugs.gauge(land,wall,floor)
            cfg=wrap_clip.setup(s,floor,t,plate[:,1].min())
            if manual:cfg['warning']='Local widening failed the fit check. Change the clip size or split.'
        if cfg and not cfg.get('warning') and touched is not None:touched.append(1)
        if rail:
            result=None
            if cfg and not cfg.get('warning'):
                result=wrap_clip.plan(flange,outline,plate,seat,gates,floor,thick,cfg)
            if result is None:
                clips=rails.stations(flange,outline,gates,floor,thick)
            else:
                clips,outline,plate,seat=result
                modified=bool(cfg['added'])
        else:
            clips=lugs.plan(flange,plate,land,wall,floor,gates,cfg)
    parts=[];amounts=[];halves=[];notes=[];depth=[];holes=[];potential=[]
    for side,p,(inside,outside,ports,spots) in zip((1,-1),platepts,roofs):
        boardxy=mirror(plate,side)
        mat,half=_stamp_matrix(p,f,s,side,spec,mirror(seat,side),p[:,2].max(),gates)
        halves.append(half)
        inner=cap(inside,mirror(skirt,side),land,0.)
        outer=cap(outside,mirror(flange,side),land+wall,0.)
        shell=_cover(inner,outer,ports,wall,len(skirt),mirror(outline,side) if rail else None,thick,modified)
        rubber=from_arrays('Fitted silicone',*inner)
        rubber=pair._next(rubber,from_arrays('Master',p,f),'DIFFERENCE')
        for x,y0,y1,r in gates:
            # Product channel lies across the tray plane. Allow the printed
            # half-round core to seat flush under the removable jacket.
            rubber=pair._next(rubber,pair._channel(side*x,y0,y1,r),'DIFFERENCE')
            shell=pair._next(shell,pair._channel(side*x,y0,y1,r),'DIFFERENCE')
        if len(gates):shell=_valid(shell,'Rigid shell with casting sprue')[0]
        for x,y,r,h in spec['keys']:
            rubber=pair._next(rubber,pair._cone(side*x,y,r,h,side,s.pair_play),
                               'UNION' if side==1 else 'DIFFERENCE')
        note=''
        if s.use_mark and spec.get('logo_pos'):
            x,y,w,h=spec['logo_pos']
            # Stamp both solids atomically. Tiny offsets avoid a glyph vertex
            # landing exactly on a planar triangulation edge.
            for delta in (0.,.083,-.16):
                trial=dict(spec,logo_pos=(x+delta,y,w,h))
                tmp,report=_try_stamp(mat,trial,s,side)
                note=report
                if report.startswith('Logo skipped'):
                    release_tmp(tmp)
                    continue
                gel_copy,g_note=_try_stamp(rubber,trial,s,side)
                if g_note==report:
                    release_tmp(mat);release_tmp(rubber)
                    mat,rubber=tmp,gel_copy
                    break
                note='Logo skipped · Adjust the logo size.'
                release_tmp(tmp);release_tmp(gel_copy)
        notes.append(note)
        rubber,vol=_valid(rubber,'Fitted silicone mold')
        amounts.append(vol/1000.)
        depth.append(float(data_arrays(rubber)[0][:,2].max()))
        # The shoulder sits on a flat plate and is centered by an outer lip.
        limit=float(p[:,2].max()+3.)
        board=_mm_prisms([boardxy],-floor,min(.95,wall*.4))
        raised=_mm_prisms([mirror(outline,side)],-.3,limit)
        board=pair._next(board,raised,'UNION')
        board=pair._next(board,mat,'DIFFERENCE')
        board=_valid(board,'Half-mold base')[0]
        if clips and not rail:
            board,shell=lugs.attach(board,shell,clips,side,land,wall,floor)
        parts.append((board,rubber,shell))
        holes.append(ports.tolist());potential.append(spots)
    volume=signed_volume(v,f)
    if abs(sum(halves)-volume)>max(.02,volume*.00008):
        raise ValueError('Cavity volume mismatch between halves. Move the parting plane slightly.')
    ext=np.vstack([data_arrays(obj)[0][:,:2] for obj in parts[0][::2]])
    x,y=np.max(np.abs(ext),axis=0)
    import json
    return parts,dict(wrapped=True,joined_support=bool(light and s.wrap_pattern=='CASE'),shell_feet=bool(light and s.wrap_pattern=="CASE"),fin_count=int(s.fin_count) if light else 0,fin_stats=json.dumps(stats),port_clear=(inlet*.5+1.1*step+min(1.65,wall*.55)/1.65 if foot else 0.),rib_report=json.dumps(options),rib_target=target,rib_inset=inset,rib_edge=halo,rib_cols=grid[0],rib_rows=grid[1],X=float(x),Y=float(y),wall=wall,axis=axis,offset=float(shift),
            floor=float(floor),print_width=np.ptp(ext,axis=0),depth=depth,keys=spec['keys'],gates=gates,ml=amounts,halves=halves,
            volume=volume,rail=rail,rail_t=thick,clip_plan=json.dumps(cfg,ensure_ascii=False) if cfg else '',lugs=json.dumps([{k:v for k,v in e.items() if k!="rows"} for e in clips]),
            cover_depth=[float(data_arrays(o[2])[0][:,2].max()) for o in parts],wrap_foot=foot,wrap_ports=json.dumps(holes),wrap_peaks=potential,
            inlet=inlet,wrap_step=step,mark_note=notes[0] if notes[0]==notes[1] else ' / '.join(notes))
