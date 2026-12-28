# SPDX-License-Identifier: GPL-3.0-or-later
"""Derive paired negatives/positives on the wetted face of a mold plate."""
import math
import bpy
import numpy as np

def planar(v,faces):
    # Accept a filled planar object, or the planar top cap of an extrusion.
    if not len(v) or not len(faces):raise ValueError('Use text or a flat logo with filled faces.')
    top=v[:,2].max()
    faces=faces[(v[faces,2].min(1)>=top-max(np.ptp(v[:,2])*1.e-5,1.e-6))]
    if not len(faces):raise ValueError('Use a closed, filled logo parallel to its local XY plane.')
    tri=v[faces,:2].copy()
    span=np.ptp(tri.reshape(-1,2),axis=0)
    if min(span)<1.e-7:raise ValueError('Invalid logo dimensions.')
    tri/=max(span)
    tri[:,:,0]*=-1.    # Mirror once only, on the mold face.
    tri-=(tri.max((0,1))+tri.min((0,1)))*.5
    points,f=np.unique(tri.round(7).reshape(-1,2),return_inverse=True,axis=0)
    f=f.reshape(-1,3).astype(np.int32)
    t=points[f]
    a=np.linalg.det(t[:,1:]-t[:,:1])
    f[a<0]=f[a<0,::-1]
    f=f[np.abs(a)>1.e-14]
    f=np.roll(f,0,axis=0)
    sel=np.unique(np.sort(f,axis=1),axis=0,return_index=True)[1]
    f=f[np.sort(sel)]
    idx,r=np.unique(f.ravel(),return_inverse=True)
    points=points[idx];f=r.reshape(-1,3)
    edge={}
    for row in f:
        for j in range(3):
            a,b=row[j],row[(j+1)%3]
            if (b,a) in edge:del edge[b,a]
            elif (a,b) in edge:raise ValueError('Logo faces overlap. Merge the shapes or use text.')
            else:edge[a,b]=1
    e=np.asarray(list(edge),int)
    if len(e)<3 or len(np.unique(e[:,0]))!=len(e) or len(np.unique(e[:,1]))!=len(e):
        raise ValueError('Close open logo outlines and separate outlines that meet at a single point.')
    return ('custom',points,f,e)

def obtain(ctx,s,obj):
    from . import data_arrays
    tmp=cur=None
    try:
        if s.mark_source=='TEXT':
            name=s.mark_text.strip()
            if not name:raise ValueError('Enter the text to appear on the silicone mold.')
            cur=bpy.data.curves.new('Logo','FONT')
            cur.body=name;cur.size=12;cur.resolution_u=6;cur.fill_mode='FRONT'
            cur.space_character=1.08
            if s.mark_font:cur.font=s.mark_font
            tmp=bpy.data.objects.new('Logo',cur)
            ctx.scene.collection.objects.link(tmp)
            obj=tmp;ctx.view_layer.update()
        if not obj or obj.type not in ('CURVE','FONT','MESH'):raise ValueError('Choose a filled curve, text object or flat mesh for the logo.')
        deps=ctx.evaluated_depsgraph_get()
        ev=obj.evaluated_get(deps);me=ev.to_mesh()
        if not me:raise ValueError('Could not read the logo geometry.')
        try:v,f=data_arrays(me)
        finally:ev.to_mesh_clear()
        v*=np.abs(np.asarray(obj.scale))
        return [planar(v,f)]
    finally:
        if tmp:bpy.data.objects.remove(tmp,do_unlink=True)
        if cur and not cur.users:bpy.data.curves.remove(cur)

def edge_segments(v,f):
    # Identify the exact boundary of the planar annulus on the *silicone*.
    # This excludes the master, the outer seat and any uncovered through-holes.
    low=np.abs(v[:,2])<1.e-5
    use=f[low[f].sum(1)==2]
    if not len(use):raise ValueError('No base surface in contact with silicone.')
    return v[use[low[use]].reshape(-1,2),:2]

def grid(lines,step):
    low=lines.min((0,1))-step*2
    n=np.ceil((lines.max((0,1))-low)/step).astype(int)+3
    a,b=((lines-low)/step).transpose(1,0,2)
    a,b=np.where((a[:,1]<b[:,1])[:,None],a,b),np.where((a[:,1]<b[:,1])[:,None],b,a)
    y0=np.ceil(a[:,1]).astype(int);y1=np.ceil(b[:,1]).astype(int)
    count=y1-y0
    i=np.repeat(np.arange(len(count)),count)
    y=np.arange(len(i))+np.repeat(y0+count-count.cumsum(),count)
    x=np.ceil(a[i,0]+(y-a[i,1])*(b[i,0]-a[i,0])/(b[i,1]-a[i,1])).astype(int)
    hits=np.zeros(n[::-1],dtype=np.int32)
    np.add.at(hits,(y,x),1)
    empty=(hits.cumsum(axis=1,dtype=np.int32)%2==0)
    # Conservatively rasterize every boundary edge, including narrow slivers.
    diff=b-a;count=np.ceil(np.max(np.abs(diff),axis=1)*2).astype(int)+1
    i=np.repeat(np.arange(len(count)),count)
    t=(np.arange(len(i))+np.repeat(count-count.cumsum(),count))/count[i]
    xx,yy=np.rint(a[i]+diff[i]*t[:,None]).astype(int).T
    empty[yy,xx]=True
    summed=np.pad(empty,((1,0),(1,0))).cumsum(axis=0,dtype=np.int32).cumsum(axis=1,dtype=np.int32)
    return summed,low

def find(s,art,gel,dims):
    from . import data_arrays
    v,f=data_arrays(gel);lines=edge_segments(v,f)
    X,Y,R,H=dims;pitch=max(.12,2*max(X,Y)/750.)
    from . import arc
    if arc.enabled(s):art=arc.curve(art,arc.amount(s.mark_width,2*X))
    best=None
    # Prefer one horizontal line near the lower centre; a long side or a
    # compact two-line mark is better than reducing the strokes excessively.
    for deg in (0,90,30,-30,60,-60,15,-15,45,-45,75,-75):
        theta=math.radians(deg)
        rot=np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
        seg=lines@rot
        integral,lo=grid(seg,pitch)
        for k,xy,faces,edges in art:
            w,h=np.ptp(xy,axis=0)
            desired=s.mark_width
            # A fixed minimum size protects the contours on very small items.
            for fraction in (1.,.94,.87,.80,.73,.66,.59,.52,.45,.38,.31,.24):
                width=desired*fraction;height=width*h/w
                if width<min(desired,7.0) or height<min(2.05,desired*h/w):break
                dx,dy=np.ceil((np.array([width,height])+2*(s.mark_margin+pitch))/pitch).astype(int)+1
                if dx>=integral.shape[1] or dy>=integral.shape[0]:continue
                clear=integral[:-dy,:-dx]+integral[dy:,dx:]-integral[:-dy,dx:]-integral[dy:,:-dx]
                iy,ix=np.where(clear==0)
                if not len(ix):continue
                pos=lo+(np.column_stack((ix,iy))+[(dx-1)/2,(dy-1)/2])*pitch
                p=pos@rot.T
                pref=.028*p[:,1]/Y + .046*np.abs(p[:,0])/X
                j=pref.argmin()
                score=fraction-(.035 if deg==90 else (.076 if deg else 0.))-pref[j]
                if best is None or score>best[0]:
                    depth=min(float(s.mark_depth),float(s.base+s.step)-.8)
                    best=(score,k,xy@rot.T*(width/w)+p[j],faces,edges,[*map(float,p[j]),float(deg),float(width),float(height),depth])
                break
        if deg==0 and best and best[0]>.98:break
    return best

def extrude(sol,z0,z1):
    from . import from_arrays,check_solid
    _,k,xy,f,e,meta=sol
    n=len(xy);a,b=e.T
    faces=np.vstack((f[:,::-1],f+n,np.c_[a,b,b+n],np.c_[a,b+n,a+n]))
    v=np.column_stack((np.vstack((xy,xy)),np.repeat([z0,z1],n)))
    me=from_arrays('Logo | plate relief',v,faces.astype(np.int32))
    check_solid(v,faces,'Logo')
    return me

def _weld_coincident(me):
    # Blender can round the two ends of a microscopic edge to the identical
    # float32 coordinate at the foot of a glyph. Collapse exact duplicates
    # only. Never touch the source object, the label contours or its offset.
    from . import data_arrays
    v,f=data_arrays(me)
    if not np.any(np.all(v[f]==v[np.roll(f,1,axis=1)],axis=2)):return
    import bmesh
    bm=bmesh.new()
    try:
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=1.e-7)
        if any(not e.is_manifold or not e.is_contiguous for e in bm.edges):
            raise ValueError('Overlap where the logo meets the surface. Adjust the logo width slightly.')
        bm.to_mesh(me)
        me.update()
    finally:bm.free()

def apply(ctx,s,obj,dims,base,gel):
    from . import data_arrays,check_solid,signed_volume,adaptive,connected,release_tmp,boolean
    art=obtain(ctx,s,obj);sol=find(s,art,gel,dims)
    if sol is None:return base,gel,None,'',0.
    dep=sol[-1][-1]
    cut=extrude(sol,-dep,.07)
    expected=signed_volume(*data_arrays(cut))*dep/(dep+.07)
    if expected<.001:
        release_tmp(cut);raise ValueError('Logo too small.')
    cutter=cut.copy()
    plate=asp=None
    try:
        plate=adaptive.straighten(boolean(base,cut,'DIFFERENCE'))
        asp=adaptive.straighten(boolean(gel,cutter,'UNION'))
        for old,new,sign in ((base,plate,-1),(gel,asp,1)):
            _weld_coincident(new)
            v,f=data_arrays(new)
            check_solid(v,f,'Logo')
            diff=sign*(signed_volume(v,f)-signed_volume(*data_arrays(old)))
            if abs(diff-expected)>max(.0015,expected*.0005) or not connected(new):
                raise ValueError('Logo does not fit flush against the base. Check the artwork.')
        release_tmp(base);release_tmp(gel)
        return plate,asp,sol[-1],sol[1],expected*.001
    except Exception:
        for me in [plate,asp]:
            if me:release_tmp(me)
        raise
