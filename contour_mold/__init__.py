# SPDX-License-Identifier: GPL-3.0-or-later
'Contour Mold | adaptive multi-part silicone housing. All computations in mm.'
import math
import os
import zipfile
import struct
import traceback
from . import adaptive, branding, localmark
from . import i18n
import bpy
import bmesh
import numpy as np
from bpy.props import FloatProperty, BoolProperty, EnumProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup
from mathutils import Matrix, Vector

def data_arrays(me):
    v=np.empty((len(me.vertices),3),np.float32)
    f=np.empty((len(me.loop_triangles),3),np.int32)
    me.vertices.foreach_get('co',v.ravel())
    me.loop_triangles.foreach_get('vertices',f.ravel())
    return v.astype(float),f

def signed_volume(v,f):
    acc=0.
    for j in range(0,len(f),100000):
        t=v[f[j:j+100000]]
        acc+=np.einsum('ij,ij->',np.cross(t[:,0],t[:,1]),t[:,2])
    return acc/6

def axis_basis(axis):
    # world forward direction (the normal from the flat back towards the detail)
    return np.array({'+Z':[[1,0,0],[0,1,0],[0,0,1]], '-Z':[[-1,0,0],[0,1,0],[0,0,-1]],
        '-Y':[[1,0,0],[0,0,1],[0,-1,0]],'+Y':[[-1,0,0],[0,0,1],[0,1,0]],
        '+X':[[0,1,0],[0,0,1],[1,0,0]],'-X':[[0,-1,0],[0,0,1],[-1,0,0]]}[axis],float)

def infer_axis(v,f):
    # Largest coplanar contact area on the six world bounding planes.
    lo=v.min(0); hi=v.max(0)
    tol=max(.003,min(.025,np.max(hi-lo)*.0001))
    areas=np.zeros(6)
    for j in range(0,len(f),120000):
        t=v[f[j:j+120000]]
        a=np.abs(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]))*.5
        areas[:3]+=np.sum(a*(t.max(1)<=lo+tol),axis=0)
        areas[3:]+=np.sum(a*(t.min(1)>=hi-tol),axis=0)
    trial=np.array([2,1,0,5,4,3])
    k=trial[np.argmax(areas[trial])]
    if areas[k]<0.005*np.prod(np.delete(hi-lo,k%3)):
        raise ValueError('No suitable flat back found. Flatten the back or choose the front direction.')
    return ['+X','+Y','+Z','-X','-Y','-Z'][k]

def read_source(ctx,obj,settings):
    ev=obj.evaluated_get(ctx.evaluated_depsgraph_get())
    me=ev.to_mesh()
    try: v,f=data_arrays(me)
    finally: ev.to_mesh_clear()
    if not len(f) or not np.all(np.isfinite(v)):
        raise ValueError('Select a solid mesh with faces.')
    mat=np.array(obj.matrix_world)
    v=v@mat[:3,:3].T+mat[:3,3]
    mm=scale_mm(ctx,settings,np.ptp(v,0).max())
    v*=mm
    if np.max(np.ptp(v,0))>400 or np.min(np.ptp(v,0))<.25:
        raise ValueError('Check units and dimensions. A master can be up to 400 mm across.')
    if len(f)>4000000:
        raise ValueError('Over 4 million triangles. Decimate a copy of the mesh first.')
    if signed_volume(v,f)<0: f=f[:,::-1].copy()
    if settings.relief_mode:
        # Project only the generated copy. Keep the original mesh intact.
        from .relief import relief
        axis='+Z' if settings.up=='AUTO' else settings.up
        q=axis_basis(axis)
        tv=v@q.T
        size=np.ptp(tv[:,:2],axis=0)
        step=max(float(settings.relief_step),math.sqrt(np.prod(size)/680000.),size.max()/1600.)
        v,f=relief(tv,f,pitch=step,min_back=max(.20,float(settings.embed)+.12))
        v=v@q
    elif settings.up=='AUTO':
        try:axis,q=adaptive.orient(v,f,True)
        except ValueError:
            raise ValueError('No flat back found. To keep only the front, face it up and enable Flat-Back Relief.') from None
    else:axis=settings.up;q=axis_basis(axis)
    v=v@q.T
    origin=(v.max(0)+v.min(0))*.5;origin[2]=v[:,2].min()
    v-=origin
    if signed_volume(v,f)<0: f=f[:,::-1].copy()
    return v,f,mm,axis,q,origin

def scale_mm(ctx,s,size):
    fac=round(ctx.scene.unit_settings.scale_length*1000,6)
    if s.unit=='MM': return 1.
    if s.unit=='SCENE': return fac
    return 1. if size>=3 and size*fac>400 else fac

def normalize(me):
    bm=bmesh.new()
    try:
        bm.from_mesh(me)
        bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
        if bm.calc_volume(signed=True)<0:bmesh.ops.reverse_faces(bm,faces=list(bm.faces))
        if any(not e.is_manifold or not e.is_contiguous for e in bm.edges):
            raise ValueError('Open mesh. Check the master or adjust the settings.')
        bm.to_mesh(me)
    finally: bm.free()
    me.update()

def weld_base(ctx,col,plate,v,f,embed):
    """Fuse the positive to the locating platform. Never modify the source."""
    def link(me):
        ob=bpy.data.objects.new(me.name,me);col.objects.link(ob)
        return ob
    v=v.copy()
    # Sink a small amount of the nominal flat back to avoid duplicate coplanar faces.
    v[:,2]-=embed
    tool=bpy.data.meshes.new('Master | temporary')
    tool.from_pydata(v.tolist(),[],f.tolist());tool.update()
    src=link(tool);dst=link(plate)
    try:
        mod=dst.modifiers.new('Fuse master','BOOLEAN');mod.operation='UNION';mod.object=src
        for solver in ['MANIFOLD','EXACT']:
            try: mod.solver=solver
            except TypeError: continue
            ctx.view_layer.update()
            dep=ctx.evaluated_depsgraph_get()
            result=bpy.data.meshes.new_from_object(dst.evaluated_get(dep),depsgraph=dep)
            keep=False
            try:
                if len(result.vertices)<10:continue
                rv,rf=data_arrays(result)
                if abs(rv[:,2].max()-v[:,2].max())>.002 or abs(rv[:,2].min()-min(p.co.z for p in plate.vertices))>.002:continue
                check_solid(rv,rf,'Base')
                # A closed master above a plate without a real union is not valid.
                if not connected(result):continue
                keep=True
                result.name='Base + positive'
                return result
            except ValueError:
                pass
            finally:
                if not keep and not result.users:bpy.data.meshes.remove(result)
        raise ValueError('Could not join the master to the base. Check normals, flatness and embed depth.')
    finally:
        bpy.data.objects.remove(src,do_unlink=True);bpy.data.objects.remove(dst,do_unlink=True)
        if not tool.users:bpy.data.meshes.remove(tool)
        if not plate.users:bpy.data.meshes.remove(plate)

def check_solid(v,f,title):
    if len(f)<4:raise ValueError(title+' has no volume.')
    e=np.empty((len(f)*3,),np.int64)
    for k in range(3):
        i,j=f[:,k],f[:,(k+1)%3]
        e[k::3]=np.minimum(i,j).astype(np.int64)*len(v)+np.maximum(i,j)
        e[k::3]=e[k::3]*2+(i>j)
    e.sort()
    if len(e)%2 or (e[0::2]%2).any() or not np.all(e[0::2]+1==e[1::2]) or (e[2::2]==e[:-2:2]).any():
        raise ValueError(title+' has open edges, duplicate faces or flipped normals. Repair the mesh first.')
    if signed_volume(v,f)<=0:raise ValueError(title+' has invalid volume or flipped normals.')

def connected(me):
    n=len(me.vertices)
    e=np.empty((len(me.edges),2),np.int32)
    me.edges.foreach_get('vertices',e.ravel())
    p=np.arange(n,dtype=np.int32)
    while len(e):
        a,b=p[e[:,0]],p[e[:,1]]
        np.minimum.at(p,np.maximum(a,b),np.minimum(a,b))
        while True:
            q=p[p]
            if np.array_equal(q,p):break
            p=q
        e=e[p[e[:,0]]!=p[e[:,1]]]
    return bool(np.all(p==p[0]))

def material(name,color):
    mat=bpy.data.materials.new('CM | '+name)
    mat.diffuse_color=(*color,1.)
    mat.roughness=.38
    return mat

def color_parts(me,index):
    me.materials.clear()
    if index:
        me.materials.append(material('A · Mint' if index==1 else 'B · Lagoon',
             (.33,.69,.64) if index==1 else (.24,.55,.54)))
    else:
        me.materials.append(material('Apricot',(.89,.70,.50)))
        me.materials.append(material('Master',(.91,.36,.30)))
        v,f=data_arrays(me)
        # Keep coplanar areas of the landing pad separate from the positive.
        hi=v[:,2]>.0001
        ii=np.empty(len(me.loops),np.int32)
        start=np.empty(len(me.polygons),np.int32)
        me.loops.foreach_get('vertex_index',ii)
        me.polygons.foreach_get('loop_start',start)
        ids=np.logical_or.reduceat(hi[ii],start)
        me.polygons.foreach_set('material_index',ids.astype(np.int32))
    me.set_sharp_from_angle(angle=.55)
    me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),bool))
    me.update()


from .offset import make_field,edges_grid,regularize,find_peaks
from .split import _mm_boolean, _mm_prisms,split_shell,get_angles
from bpy.props import IntProperty

def from_arrays(name,pts,tris):
    m=bpy.data.meshes.new(name)
    m.from_pydata(pts.tolist(),[],tris.tolist());m.update()
    return m

def rounded(x,y,r,n=28):
    r=min(r,x-.002,y-.002)
    if min(x,y,r)<=0:raise ValueError('Base too small. Check the dimensions.')
    t=np.tile(np.linspace(0,math.pi/2,n+1),4)+np.repeat(np.arange(4)*math.pi/2,n+1)
    return np.column_stack((np.cos(t)*r+np.repeat([1.,-1.,-1.,1.],n+1)*(x-r),
                            np.sin(t)*r+np.repeat([1.,1.,-1.,-1.],n+1)*(y-r)))

def box_dims(v,s):
    margin=s.gel+s.wall+1.0
    x,y,z=v.max(0)
    X,Y=x+margin,y+margin
    if s.plan=='ROUND':X=Y=np.max(np.linalg.norm(v[:,:2],axis=1))+margin
    # Largest safe corner radius, using the actual projected vertices.
    R=min(X,Y)*.985 if s.plan=='ROUND' else min(s.corner,min(X,Y)-.04)
    R=max(R,s.wall+1.)
    rmin=min(X,Y,s.wall+.5)
    for _ in range(26):
        d=np.maximum(0,np.abs(v[:,:2])-[X-R,Y-R])
        if np.max(np.sum(d*d,axis=1))<=(R-margin+.75)**2 and R>=margin-.75:break
        if R<=margin-.75:break
        R=max(margin-.75,R-1.5)
    return (float(X),float(Y),float(R),float(z+s.gel+s.wall+.25))

def shape(dims,inset=0.):
    X,Y,R,H=dims
    return rounded(X-inset,Y-inset,max(.35,R-inset))

def platform(dims,s):
    outer=shape(dims,-s.land)
    inner=shape(dims,s.wall+s.fit)
    n=len(outer)
    verts=[];faces=[tuple(range(n-1,-1,-1))]
    for p,h in [(outer,-s.base-s.step),(outer,-s.step),(inner,-s.step),(inner,0.)]:
        start=len(verts)
        verts.extend((x,y,h) for x,y in p)
        if start:
            for j in range(n):
                k=(j+1)%n
                faces.append((start-n+j,start-n+k,start+k,start+j))
    faces.append(tuple(range(3*n,4*n)))
    me=bpy.data.meshes.new('CM31 · stepped plate')
    me.from_pydata(verts,[],faces);me.update()
    return me

def circle(x,y,r,n=60):
    t=np.linspace(.0137,2*math.pi+.0137,n,endpoint=False)
    return np.c_[x+r*np.cos(t),y+r*np.sin(t)]

def poly_area(xy):
    return float(np.sum(xy[:,0]*np.roll(xy[:,1],-1)-xy[:,1]*np.roll(xy[:,0],-1))*.5)

def place_ports(peaks,z,origin,pitch,dims,s):
    if not peaks:raise ValueError('No room for an inlet. Check master size and orientation.')
    X,Y,R,H=dims
    rp=s.port*.5
    if s.port_mode=='PEAK':
        center=np.array(peaks[0][:2])
    elif s.port_mode=='MANUAL':
        center=np.array([s.px,s.py])
    else:center=np.array([0.,0.])
    dist=np.maximum(np.abs(center)-[X-R,Y-R],0.)
    if np.linalg.norm(dist)+rp>R-s.wall-.08:
        # Axis-distance cases inside the rectangular core of the rounded plate.
        q=np.abs(center)-[X-R,Y-R]
        sdf=np.linalg.norm(np.maximum(0.,q))+min(max(q),0.)-R
        if sdf+rp> -s.wall:raise ValueError('Inlet too close to the edge. Reduce its diameter or move it toward the center.')
    idx=np.rint((center-origin[:2])/pitch).astype(int)
    if np.any(idx<0) or np.any(idx>=z.shape) or (z[tuple(idx)]<.8 and (not s.support or s.port_mode not in ('CENTER','CROSS'))):
        raise ValueError('Inlet misses the cavity. Choose Highest Point or adjust its coordinates.')
    main=float(z[tuple(idx)])
    # Place cylinders into the upper surface; clearance to the model is
    # maintained since all openings enlarge the cavity and never shrink it.
    ports=[(float(center[0]),float(center[1]),rp,-.67)]
    if s.vents:
        for peak in peaks:
            x,y,h=peak
            r=s.vent*.5
            if np.linalg.norm(peak[:2]-center)<=rp-s.flare+r+1:continue
            if s.support and adaptive.near_foot(x,y,r+.9,s,dims):continue
            if any(np.hypot(x-a,y-b)<max(2*r+2.,s.vent_gap) for a,b,_,_ in ports[1:]):continue
            if len(ports)>s.vent_count:break
            xy=np.array([x,y])
            # Avoid a sliver of plastic where the vent almost kisses a split.
            for deg in get_angles(s):
                u=np.array([math.sin(math.radians(deg)),math.cos(math.radians(deg))])
                snap=u*np.dot(xy,u)
                if np.dot(xy,u)>0 and np.linalg.norm(snap-xy)<r+.95:
                    xy=snap
                    break
            if any(np.hypot(xy[0]-a,xy[1]-b)<r+rr+1.0 for a,b,rr,_ in ports):continue
            if s.support and adaptive.near_foot(*xy,r+.6,s,dims):continue
            ij=np.rint((xy-origin[:2])/pitch).astype(int)
            low=min(z[tuple(ij)],h)-min(2.,s.gel*.6)
            if low<.25:continue
            ports.append((float(xy[0]),float(xy[1]),r,float(low)))
    return ports

def boolean(a,b,op):
    try:
        out=_mm_boolean(a,b,op)
        if not len(out.polygons):
            bpy.data.meshes.remove(out)
            raise ValueError('Boolean operation produced no solid. Check the mesh and settings.')
        return out
    finally:
        if not b.users:bpy.data.meshes.remove(b)

def release_tmp(me):
    if me and not me.users:bpy.data.meshes.remove(me)

def bool_next(me,temp,op):
    result=boolean(me,temp,op)
    release_tmp(me)
    return result

def offset_body(v,f,s):
    for phase in np.roll([0.,.317,.618],-getattr(s,'retry',0)):
        field,ori,pitch=make_field(v,f,s,phase)
        regularize(field,pitch)
        pts,tris=edges_grid(field,ori,pitch)
        try:check_solid(pts,tris,'Contour cavity')
        except ValueError: continue
        me=from_arrays('CM · 3D offset',pts,tris)
        if connected(me):
            peaks,z=find_peaks(field,ori,pitch,s.gel)
            return me,peaks,z,ori,pitch
        release_tmp(me)
    raise ValueError('Disconnected cavity. Clear undercuts, increase resolution or widen the silicone gap.')

def whole(v,f,s):
    actual=v.copy();actual[:,2]-=s.embed
    dims=box_dims(actual,s)
    X,Y,R,H=dims
    me,peaks,roof,origin,pitch=offset_body(actual,f,s)
    ports=place_ports(peaks,roof,origin,pitch,dims,s)
    for i,(x,y,r,low) in enumerate(ports):
        hole=_mm_prisms([circle(x,y,r,32)],float(low),H+1.5) if i else adaptive.feed(x,y,r,low,H,s)
        me=bool_next(me,hole,'UNION')
    if s.support:
        for k,poly in enumerate(adaptive.feet(s,dims)):
            me=bool_next(me,_mm_prisms([poly],-1.11-k*.21,H+1.7+k*.2),'UNION')
    if getattr(s,'jacket',False):
        from .jacket import jacket
        ext=jacket(actual,f,dims,ports,s)
    else:ext=_mm_prisms([shape(dims)],-s.step,H)
    if s.land>.01:
        # Provide a matching pair of horizontal lands, accessible from the
        # outside for binder clips. No change to the silicone offset.
        ring=_mm_prisms([shape(dims,-s.land)],-s.step,min(1.1,s.wall*.5))
        ext=bool_next(ext,ring,'UNION')
    # Extend socket cutter through the full lower seating step.
    socket=_mm_prisms([shape(dims,s.wall)],-s.step-5.,0.)
    ext=bool_next(ext,socket,'DIFFERENCE')
    wall=_mm_boolean(ext,me,'DIFFERENCE')
    release_tmp(ext)
    trim=_mm_prisms([shape(dims)],0.,H)
    cavity=bool_next(me,trim,'INTERSECT')
    for t,name in [(cavity,'Pour cavity'),(wall,'Shell')]:
        check_solid(*data_arrays(t),name)
        if not connected(t):raise ValueError(name+' has disconnected parts. Change the inlet or shell settings.')
    return wall,cavity,dims,ports,pitch,peaks

from . import overlay
import json
PARAMS=('relief_mode','relief_step','use_mark','mark_source','mark_width','mark_depth','mark_margin','mark_text','land','contour','auto_cut','auto_feed','auto_feet','support','auto_quality','flare','reach','up','unit','jacket','bolts','hole','gel','wall','base','step','fit','plan','corner','embed','pitch','release',
        'seams','angle','custom','a2','a3','a4','ear','ear_t','tabs','port_mode','port','arm',
        'px','py','vents','vent','vent_count','vent_gap')
def parameters(s):
    return json.dumps({k:getattr(s,k) for k in PARAMS},sort_keys=True)

def active_set(ctx):
    ob=ctx.active_object
    if ob and ob.get('cm31_role'):
        return next((c for c in ob.users_collection if c.get('cm31_group') and 'actual' in c),None)
    return None

def get_input(ctx):
    c=active_set(ctx)
    if c:return c.get('cm31_source')
    ob=ctx.active_object
    if ob and ob.get('cm31_role'):
        return next((c.get('cm31_source') for c in ob.users_collection if c.get('cm31_group')),None)
    return ob

def piece_list(col):
    roles=['Base']+['Wall-'+chr(65+i) for i in range(col['count'])]+['Cavity']
    result={ob.get('cm31_role'):ob for ob in col.objects}
    if not all(k in result for k in roles):raise ValueError('Parts are missing. Generate a new set.')
    return [result[k] for k in roles]

def add_level(ctx,c,ob):
    if ob.modifiers.get('CM · Fill level'):return
    span=max(c['dims'])*2.5
    t=_mm_prisms([np.array([[-span,-span],[span,-span],[span,span],[-span,span]])],0.,2.*span)
    t.name='CM · Horizontal cut'
    obj=bpy.data.objects.new('Preview only · Do not print',t)
    c.objects.link(obj)
    obj.hide_render=True;obj.hide_set(True)
    obj.display_type='WIRE'
    mod=ob.modifiers.new('CM · Fill level','BOOLEAN')
    mod.operation='DIFFERENCE';mod.solver='MANIFOLD';mod.object=obj

def position_level(ctx,c,ob):
    mod=ob.modifiers.get('CM · Fill level')
    if mod and mod.object:
        h=ctx.scene.cm31.fill
        z=c['H']*h/100. if 0<h<100 else (-2.0 if h==0 else c['H']+.25)
        mod.object.matrix_world=piece_list(c)[0].matrix_world@Matrix.Translation((0.,0.,z))

def update_level(self,ctx):
    c=active_set(ctx)
    if c and c.get('mode')=='POUR':position_level(ctx,c,piece_list(c)[-1])
    redraw(self,ctx)

def set_view(ctx,c,mode,zoom=True):
    parts=piece_list(c)
    base=parts[0];preview=parts[-1]
    if mode=='POUR':add_level(ctx,c,preview)
    for mod in preview.modifiers:
        if mod.name=='CM · Fill level':
            mod.show_viewport=mode=='POUR'
            mod.show_render=mode=='POUR'
    if mode=='STAND' and not c.get('feet'):raise ValueError('This set has no cross feet.')
    ctx.view_layer.update()
    for ob in ctx.selected_objects:ob.select_set(False)
    for i,ob in enumerate(parts):
        if ctx.area and ctx.area.type=='VIEW_3D' and ctx.space_data.local_view:
            ob.local_view_set(ctx.space_data,True)
        inside=i==len(parts)-1
        hide=(inside!=(mode=='GEL')) or (mode=='BASE' and i>0)
        if mode=='POUR':hide=not (i==0 or inside)
        if mode in ('STAND','LOGO'):hide=not inside
        if mode=='CUT':
            # Look from the opposite direction of the first visible wedge.
            if inside:hide=True
            elif i:
                d=ob['direction']
                view=c['cut_dir']
                hide=(d[0]*view[0]+d[1]*view[1])<=0.0001
        ob.hide_set(hide)
        if i>0:
            dx,dy=ob['direction']
            span=c['spread'] if mode in ('OPEN','FLIP') else 0.
            transform=Matrix.Translation((dx*span,dy*span,0.))
            if not inside and mode=='OPEN' and c.get('lift'):
                transform=Matrix.Translation((dx*span*.22,dy*span*.22,c['H']+c['step']+6.))
            if not inside and mode=='FLIP':
                # A turnover around a horizontal axis parallel to the separation ray.
                transform=transform@Matrix.Translation((0,0,c['H']-c['step']))@Matrix.Rotation(math.pi,4,(dx,dy,0))
            ob.matrix_world=base.matrix_world@transform
            if inside and mode in ('STAND','LOGO'):
                M=base.matrix_world.copy()
                M.translation.z=0.
                spin=math.radians(c['logo_meta'][2])-math.pi if mode=='LOGO' else 0.
                ob.matrix_world=M@Matrix.Translation((0,0,c['H']))@Matrix.Rotation(spin,4,'Z')@Matrix.Diagonal(Vector((1.,-1.,-1.,1.)))
        ob.hide_render=hide
        if not hide:ob.select_set(True)
    c['mode']=mode
    if mode=='POUR':position_level(ctx,c,preview)
    ctx.view_layer.objects.active=preview if mode in ('GEL','STAND','LOGO') else base
    ctx.view_layer.update()
    if zoom and ctx.area and ctx.area.type=='VIEW_3D':
        region=next((r for r in ctx.area.regions if r.type=='WINDOW'),None)
        if region:
            if mode in ('CUT','STAND','GEL','LOGO'):
                d=c['cut_dir'];vec=Vector((d[0],d[1],-.23)) if mode=='CUT' else Vector((.42,1.,-1.15))
                if mode=='LOGO':vec=Vector((0.,.16,-1.))
                ctx.space_data.region_3d.view_rotation=vec.to_track_quat('-Z','Y')
                ctx.space_data.region_3d.view_perspective='ORTHO'
            with ctx.temp_override(region=region):
                if mode=='LOGO':
                    x,y,angle,width,height,depth=c['logo_meta']
                    r=ctx.space_data.region_3d
                    r.view_location=preview.matrix_world@Vector((x,y,-depth*.5))
                    r.view_distance=max(width*1.9,height*2.9,18.)/c['factor']
                elif bpy.ops.view3d.view_selected.poll():bpy.ops.view3d.view_selected(use_all_regions=False)

def assembly(ctx,src,s):
    if not src or src.type!='MESH' or src.get('cm31_role'):
        raise ValueError('Select a closed master mesh with a flat back.')
    v,f,unit,axis,q,org=read_source(ctx,src,s)
    check_solid(v,f,'Master')
    if s.embed>=v[:,2].max()*.4:raise ValueError('Reduce the embed depth.')
    settings=s
    s=adaptive.resolve(settings,v)
    get_angles(s)
    # A split exactly through a lattice vertex can degenerate at 32-bit
    # precision. Preserve every user setting and retry on shifted grids.
    for attempt in range(3):
        before=set(bpy.data.meshes)
        s.retry=attempt
        s.flare=adaptive.resolve(settings,v).flare
        try:
            wall,cavity,dims,ports,pitch,peaks=whole(v,f,s)
            X,Y,R,H=dims
            pieces,dirs=split_shell(wall,s,dims)
            release_tmp(wall)
            pieces=[adaptive.straighten(p) for p in pieces]
            for i,p in enumerate(pieces):
                check_solid(*data_arrays(p),'Shell '+chr(65+i))
                if not connected(p):raise ValueError('Disconnected shell section. Clear undercuts or adjust the seam angles.')
            for p in pieces:
                pv,pf=data_arrays(p)
                pv[:,2]-=pv[:,2].min()
                pv=pv.astype(np.float32)
                t=pv[pf].astype(float)
                if adaptive.folded(t,pf) or len(np.unique(pv,axis=0))!=len(pv):
                    raise ValueError('Overlapping faces on a split. Adjust the angle or sampling pitch.')
            break
        except ValueError:
            for me in set(bpy.data.meshes)-before:release_tmp(me)
            if attempt==2:raise
    plate=platform(dims,s)
    plate_v=signed_volume(*data_arrays(plate))
    base=weld_base(ctx,ctx.scene.collection,plate,v,f,s.embed)
    profile=signed_volume(*data_arrays(cavity))
    release_gap=(poly_area(shape(dims,s.wall))-poly_area(shape(dims,s.wall+s.fit)))*s.step
    use=(profile-signed_volume(*data_arrays(base))+plate_v+release_gap)/1000
    if use<=0:raise ValueError('Check the master and its orientation.')
    # Subtract the embedded original, leaving a real negative, including the open face.
    posv=v.copy();posv[:,2]-=s.embed
    posme=from_arrays('CM · Master copy',posv,f)
    gel=adaptive.straighten(boolean(cavity,posme,'DIFFERENCE'))
    check_solid(*data_arrays(gel),'Silicone mold')
    if not connected(gel):raise ValueError('Disconnected silicone volume. Check for enclosed pockets in the master.')
    actual=signed_volume(*data_arrays(gel))*.001
    if abs(actual+release_gap*.001-use)>max(.03,.0005*use):raise ValueError('Silicone volume check failed.')
    meta=None;style='';extra=0.
    if s.use_mark:
        s.mark_font=settings.mark_font
        base,gel,meta,style,extra=branding.apply(ctx,s,settings.mark_object,dims,base,gel)
        use+=extra
    feet=adaptive.validate_support(gel,cavity,H,s,dims) if s.support else None
    center=q.T@org
    group=bpy.data.collections.new('CM · '+str(len(pieces))+' sections · '+src.name[:34])
    ctx.scene.collection.children.link(group)
    group['cm31_group']=True;group['cm31_source']=src
    from .fill import table
    levels=table(*data_arrays(cavity),*data_arrays(base))
    if meta is not None:
        group['logo_meta']=meta;group['logo_style']=style;group['logo_ml']=float(extra)
        levels=[0.]+[x+extra for x in levels[1:]]
    elif s.use_mark:group['logo_skipped']=True
    if s.use_mark and s.mark_source=='OBJECT':group['logo_ob']=settings.mark_object
    if s.use_mark and s.mark_source=='TEXT' and settings.mark_font:group['logo_font']=settings.mark_font
    group['levels']=levels
    group['auto_split']=bool(s.auto_cut)
    group['lift']=bool(s.lift)
    group['peel']=bool(s.peel)
    group['retry']=int(s.retry)
    s.release=s.lift
    group['actual']=parameters(s)
    group['throat']=float(s.port-2*s.flare)
    group['gap']=float(s.gel)
    if feet:group['feet']=feet
    release_tmp(cavity)
    group['params']=parameters(settings);group['axis']=axis;group['count']=len(pieces)
    group['step']=s.step;group['H']=H;group['ml']=use;group['factor']=unit
    group['port_count']=len(ports);group['pitch']=pitch;group['corner']=R
    group['ports']=json.dumps(ports)
    group['dims']=[float(a) for a in dims]
    inspect=np.array(dirs[0])
    if len(dirs)==4:inspect=inspect+np.array(dirs[3])
    inspect/=np.linalg.norm(inspect)
    group['cut_dir']=list(map(float,inspect))
    group['angles']=[float(a) for a in get_angles(s)]
    group['spread']=(max(X,Y)+max(s.land,s.ear)+4.)*(1.58 if len(pieces)>2 else 1.12)
    group['span']=float(group['spread']+math.hypot(X,Y)+s.ear+s.ear_t+s.land+5)
    right=max((src.matrix_world@Vector(p)).x for p in src.bound_box)
    for ob in ctx.scene.objects:
        if ob.get('cm31_role')=='Base':
            c=next((c for c in ob.users_collection if c.get('cm31_group')),None)
            if c:right=max(right,ob.matrix_world.translation.x+c['span']/c['factor'])
    pos=((right*unit+group['span']+12)/unit,center[1]/unit,(s.base+s.step)/unit)
    group['size']=[float(d) for d in np.ptp(v,axis=0)]
    labels=['Base']+['Shell '+chr(65+i) for i in range(len(pieces))]+['Silicone preview · Do not print']
    roles=['Base']+['Wall-'+chr(65+i) for i in range(len(pieces))]+['Cavity']
    for i,(me,dir2) in enumerate(zip([base]+pieces+[gel],[(0.,0.)]+dirs+[(0.,0.)])):
        if i==len(labels)-1:
            me.materials.clear();me.materials.append(material('Silicone',(.96,.65,.20)))
            me.set_sharp_from_angle(angle=.55)
            me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),bool))
        else:color_parts(me,0 if i==0 else (i-1)%2+1)
        ob=bpy.data.objects.new('%02d  '%(i+1)+labels[i],me)
        group.objects.link(ob)
        ob['cm31_role']=roles[i]
        ob['direction']=[float(x) for x in dir2]
        ob.location=pos;ob.scale=(1/unit,)*3
        ob.color=me.materials[0].diffuse_color
        ob['size_mm']=[float(x) for x in np.ptp(data_arrays(me)[0],axis=0)]
    ctx.view_layer.update()
    return group

def build(ctx,s,src):
    before=set(bpy.data.meshes);groups=set(bpy.data.collections);mats=set(bpy.data.materials)
    try:
        return assembly(ctx,src,s)
    except Exception:
        for c in set(bpy.data.collections)-groups:
            if c.get('cm31_group'):
                for ob in list(c.objects):bpy.data.objects.remove(ob,do_unlink=True)
                bpy.data.collections.remove(c)
        for m in set(bpy.data.meshes)-before:
            if not m.users:bpy.data.meshes.remove(m)
        for mat in set(bpy.data.materials)-mats:
            if not mat.users:bpy.data.materials.remove(mat)
        raise

def write_stls(col,path):
    from pathlib import Path
    p=Path(path)
    if p.suffix.lower()!='.zip':p=p.with_suffix('.zip')
    if p.exists():raise ValueError('File already exists. Choose a new name.')
    buffers=[]
    for ob in piece_list(col)[:-1]:
        if ob.type!='MESH' or len(ob.modifiers) or np.max(np.abs(np.asarray(ob.scale)*col['factor']-1.0))>.00002:
            raise ValueError('Scale or modifiers changed. Export this part separately in Blender.')
        v,f=data_arrays(ob.data)
        v[:,2]-=v[:,2].min()
        check_solid(v,f,ob.name)
        t=v[f]
        data=np.zeros(len(f),dtype=[('n','<f4',(3,)),('p','<f4',(3,3)),('attr','<u2')])
        n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);size=np.linalg.norm(n,axis=1)
        if np.min(size)<1e-12:raise ValueError('Zero-area triangle. Adjust the resolution and generate again.')
        data['n']=n/size[:,None];data['p']=t
        buffers.append(('CM-'+ob['cm31_role']+'.stl',struct.pack('<80sI',b'Contour Mold / mm',len(f))+data.tobytes()))
    with zipfile.ZipFile(p,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as zf:
        for name,buf in buffers:zf.writestr(name,buf)

def redraw(self,ctx):
    if ctx and ctx.screen:
        for a in ctx.screen.areas:
            if a.type=='VIEW_3D':a.tag_redraw()

def reset_angles(s,ctx):
    n=int(s.seams)
    for k in range(2,n+1):setattr(s,'a%d'%k,(k-1)*360/n)
    redraw(s,ctx)

class CM31_Options(PropertyGroup):
    unit:EnumProperty(name='Units',items=[('AUTO','Auto','Use scene units. Treat oversized coordinates as millimeters'),('MM','1 unit = 1 mm','For meshes modeled in millimeters'),('SCENE','Scene Units','Convert using the scene unit scale')],update=redraw)
    up:EnumProperty(name='Front',items=[('AUTO','Detect Flat Back','Find the flat face with the largest contact area')]+[(q,q,'The flat back faces the opposite direction') for q in ['+Z','-Z','+Y','-Y','+X','-X']],update=redraw)
    relief_mode:BoolProperty(name='Flat-Back Relief',description='Project visible detail onto a new solid with a flat back. This fills undercuts and can change small holes and side details. Auto looks down from world +Z. The source stays intact',default=False)
    relief_step:FloatProperty(name='Relief spacing (mm)',description='Smaller spacing captures finer detail. Large models use a coarser grid to limit memory use',min=.025,max=.25,default=.035,precision=3)
    use_mark:BoolProperty(name='Engrave logo on base',description='Recess a mirrored logo in the base to create a raised, readable mark on the silicone rim',default=localmark.ENABLED)
    mark_source:EnumProperty(name='Logo source',items=localmark.OPTIONS+[('TEXT','Custom Text','Create a text mark using the selected font'),('OBJECT','Object','Select a filled curve, text object or flat mesh in its local XY plane')],default=localmark.DEFAULT)
    mark_object:PointerProperty(name='Artwork',type=bpy.types.Object,poll=lambda self,o:o.type in ('MESH','CURVE','FONT'))
    mark_text:StringProperty(name='Text',default='',maxlen=80)
    mark_font:PointerProperty(name='Font',type=bpy.types.VectorFont)
    mark_width:FloatProperty(name='Max width (mm)',description='Scale the logo down proportionally to fit',default=35.25,min=5,max=100,precision=2)
    mark_depth:FloatProperty(name='Depth (mm)',default=1.,min=.2,max=1.5,precision=2)
    mark_margin:FloatProperty(name='Margin (mm)',default=.8,min=.35,max=4,precision=2)
    mark_more:BoolProperty(name='Logo Settings',default=False)
    land:FloatProperty(name='Base flange (mm)',description='Extend both the base and the shell for binder clips',default=8,min=0,max=18,precision=1)
    contour:BoolProperty(name='Follow shell contour',default=True,description='Follow the contoured shell. Bolt holes require straight tabs')
    auto_cut:BoolProperty(name='Auto split and tab placement',default=True,update=redraw)
    support:BoolProperty(name='Cast cross-shaped feet',description='Shape the silicone feet with channels in the shell. Fill to the rim and level the top',default=True)
    auto_feet:BoolProperty(name='Auto-size feet',default=True)
    auto_feed:BoolProperty(name='Auto-size and place inlet',default=True)
    auto_quality:BoolProperty(name='Auto resolution',default=True)
    flare:FloatProperty(name='Inlet flare per side',default=3,min=0,max=8,precision=1)
    reach:FloatProperty(name='Foot span %',default=87,min=45,max=97,precision=0)
    gel:FloatProperty(name='Silicone gap (mm)',description='Distance from master to inner wall. Silicone thickens at feet, inlets, vents and cleared undercuts',default=6,min=1.5,max=22,soft_max=12,precision=2,update=redraw)
    jacket:BoolProperty(name='Contour outer shell',description='Follow the inner contours while preserving the base and reinforcements. Disable for a uniform exterior',default=True)
    bolts:BoolProperty(name='Add bolt holes',default=False)
    hole:FloatProperty(name='Bolt hole diameter',default=4.4,min=2,max=9,precision=1)
    wall:FloatProperty(name='Shell thickness (mm)',description='Printed wall thickness and base seat width. Tabs, seams and bolt holes have extra reinforcement',default=4,min=1.5,max=12,precision=2,update=redraw)
    release:BoolProperty(name='Clear vertical undercuts',description='Clear the space below overhangs for upward removal. This can use more silicone',default=False)
    pitch:FloatProperty(name='Sample spacing',description='Smaller spacing captures more detail. Preview shows the actual spacing after limits for large models',min=.25,max=1.2,default=.7,precision=2)
    base:FloatProperty(name='Base thickness',default=2,min=1,max=15,precision=2)
    step:FloatProperty(name='Step height',default=2,min=.5,max=10,precision=2)
    fit:FloatProperty(name='Clearance per side',description='Zero gives a nominal fit. Test assembly after coating',default=0,min=0,max=.4,precision=2)
    embed:FloatProperty(name='Embed depth',default=.035,min=.005,max=.3,precision=3)
    plan:EnumProperty(name='Base shape',items=[('RECT','Rounded Rectangle','A rectangular outline with rounded corners'),('ROUND','Near Circle','A rounded square with a nearly circular profile')],update=redraw)
    corner:FloatProperty(name='Max corner radius',description='Corners shrink automatically to avoid cutting into the master',default=30,min=2,max=120,precision=1,update=redraw)
    tabs:BoolProperty(name='Add paired clamp tabs',description='Add a pair of tabs at each seam. Disable to split without tabs',default=True,update=redraw)
    seams:EnumProperty(name='Sections',items=[('2','2','Two seams'),('3','3','Three seams'),('4','4','Four seams')],default='4',update=reset_angles)
    angle:FloatProperty(name='First seam (°)',description='Rotate all seams clockwise from +Y in top view',default=0,min=-180,max=180,precision=1,update=redraw)
    a2:FloatProperty(name='Seam 2 offset (°)',description='Clockwise angle from the first seam',default=90,min=5,max=355,precision=1,update=redraw)
    a3:FloatProperty(name='Seam 3 offset (°)',description='Clockwise angle from the first seam',default=180,min=5,max=355,precision=1,update=redraw)
    a4:FloatProperty(name='Seam 4 offset (°)',description='Clockwise angle from the first seam',default=270,min=5,max=355,precision=1,update=redraw)
    custom:BoolProperty(name='Adjust individual seams',description='Set angles relative to the first seam. Disable for even spacing',default=False,update=redraw)
    ear:FloatProperty(name='Tab length',default=12,min=4,max=60,precision=1,update=redraw)
    ear_t:FloatProperty(name='Tab thickness per side',default=3.3,min=1.5,max=12,precision=1,update=redraw)
    port_mode:EnumProperty(name='Inlet',items=[('PEAK','Highest Point','Place a round inlet above the highest point'),('CENTER','Center','Place a round inlet above the center of the master'),('MANUAL','Custom Position','Use the center of the master bounding box as the origin'),('CROSS','Central Opening','Connect to the channels for the cross feet')],default='CENTER')
    port:FloatProperty(name='Inlet diameter',default=30,min=3,max=65,precision=1)
    px:FloatProperty(name='Inlet X',default=0,min=-200,max=200,precision=1)
    py:FloatProperty(name='Inlet Y',default=0,min=-200,max=200,precision=1)
    arm:FloatProperty(name='Foot arm width',default=10,min=3,max=32,precision=1)
    vents:BoolProperty(name='Vent local high points',description='Add vents at local peaks. Check for air pockets in the intended pouring orientation',default=True)
    vent:FloatProperty(name='Vent diameter',default=2.4,min=1,max=6,precision=1)
    vent_count:IntProperty(name='Max vents',default=6,min=1,max=14)
    vent_gap:FloatProperty(name='Min vent spacing',default=10,min=3,max=50,precision=1)
    guide:BoolProperty(name='Show tab guide',description='Preview approximate positions in the lower left. Check final positions on the generated shell',default=False,options={'SKIP_SAVE'},update=redraw)
    more:BoolProperty(name='Base and Resolution',default=False)
    holes:BoolProperty(name='Vents',default=False)
    fill:IntProperty(name='Fill level %',min=0,max=100,default=60,update=update_level)
    show:EnumProperty(name='Initial view',items=[('CUT','Check Gap','Show the rear shell and base'),('STAND','Flip & Stand','Inspect the silicone mold resting on its feet'),('FLIP','Inspect Cavity','Inspection view only. Actual removal paths may differ'),('OPEN','Exploded View',''),('CLOSE','Close',''),('GEL','Silicone','')],default='CUT')

class CM31_OT_setup(Operator):
    bl_idname='cm31.layout_preset'
    bl_label='Arrange Clamp Tabs'
    bl_options={'UNDO'}
    mode:StringProperty()
    def execute(self,ctx):
        s=ctx.scene.cm31
        if self.mode=='RELOAD':
            c=active_set(ctx)
            if not c:return {'CANCELLED'}
            ps=json.loads(c['params'])
            for key in PARAMS:
                if key in ps:setattr(s,key,ps[key])
            if 'use_mark' not in ps:s.use_mark=False
            if 'relief_mode' not in ps:s.relief_mode=False
            if c.get('logo_ob'):s.mark_object=c['logo_ob']
            if c.get('logo_font'):s.mark_font=c['logo_font']
        else:
            n,deg=self.mode.split('/')
            s.auto_cut=False;s.seams=n;s.angle=float(deg);s.custom=False;s.tabs=True
            reset_angles(s,ctx)
        return {'FINISHED'}

class CM31_OT_build(Operator):
    bl_idname='cm31.build'
    bl_label='Contour Mold · Generate Mold Box'
    bl_description='Build a new set with a 3D offset. Keep the master and previous sets'
    bl_options={'REGISTER','UNDO'}
    @classmethod
    def poll(cls,ctx):return ctx.mode=='OBJECT' and ctx.active_object is not None
    def execute(self,ctx):
        s=ctx.scene.cm31
        if ctx.window:ctx.window.cursor_set('WAIT')
        try:
            c=build(ctx,s,get_input(ctx))
            set_view(ctx,c,'CUT' if s.show=='STAND' and not s.support else s.show)
            s.guide=False
            if c.get('logo_skipped'):
                self.report({'WARNING'},i18n.tr('No room for a logo on the silicone rim. Logo skipped to preserve mold size.'))
                return {'FINISHED'}
            self.report({'INFO'},i18n.tr('%d sections  ·  ~%.1f mL silicone  ·  Vents %d'%(c['count'],c['ml'],c['port_count']-1)))
            return {'FINISHED'}
        except Exception as e:
            traceback.print_exc()
            self.report({'ERROR'},i18n.tr(str(e)))
            return {'CANCELLED'}
        finally:
            if ctx.window:ctx.window.cursor_set('DEFAULT')

class CM31_OT_display(Operator):
    bl_idname='cm31.display'
    bl_label='Inspect Mold Box'
    bl_description='Inspect the parts in different views. Actual removal paths may differ'
    bl_options={'UNDO'}
    mode:StringProperty()
    def execute(self,ctx):
        try:
            c=active_set(ctx)
            if not c:raise ValueError('Select a part of a generated set first.')
            set_view(ctx,c,self.mode)
            return {'FINISHED'}
        except Exception as e:
            self.report({'ERROR'},i18n.tr(str(e)))
            return {'CANCELLED'}

class CM31_OT_zip(Operator):
    bl_idname='cm31.export_zip'
    bl_label='Export Printable Parts'
    bl_description='Export each part at Z=0 in its original print orientation. Excludes the silicone preview'
    filepath:StringProperty(subtype='FILE_PATH')
    filter_glob:StringProperty(default='*.zip',options={'HIDDEN'})
    def invoke(self,ctx,event):
        self.filepath='Contour-Mold-Parts.zip';ctx.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}
    def execute(self,ctx):
        try:
            c=active_set(ctx)
            if not c:raise ValueError('Select a part of a generated set first.')
            write_stls(c,bpy.path.abspath(self.filepath))
            self.report({'INFO'},i18n.tr('Exported %d STL files'%(c['count']+1)))
            return {'FINISHED'}
        except Exception as ex:
            self.report({'ERROR'},i18n.tr(str(ex)));return {'CANCELLED'}

class CM31_PT_panel(Panel):
    bl_idname='CM31_PT_panel'
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='Contour Mold'
    bl_label='Contour Mold'
    def draw(self,ctx):
        ui=i18n.Layout(self.layout);s=ctx.scene.cm31;c=active_set(ctx);src=get_input(ctx)
        if ctx.mode!='OBJECT':
            ui.label(text='Switch to Object Mode.');return
        header=ui.box()
        header.label(text='Master to Inner Wall')
        header.prop(s,'gel',slider=True)
        header.prop(s,'wall',slider=True)
        header.prop(s,'relief_mode')
        if s.relief_mode:
            header.label(text='Front only. Fills back and undercuts.',icon='INFO')
            header.prop(s,'up',text='Relief front')
            if s.up=='AUTO':header.label(text='Auto looks down from world +Z')
            header.prop(s,'relief_step')
        header.prop(s,'use_mark')
        if s.use_mark:
            header.prop(s,'mark_source')
            if s.mark_source=='TEXT':
                header.prop(s,'mark_text')
                header.prop(s,'mark_font')
            if s.mark_source=='OBJECT':header.prop(s,'mark_object')
            header.prop(s,'mark_more',icon='TRIA_DOWN' if s.mark_more else 'TRIA_RIGHT',emboss=False)
            if s.mark_more:
                for key in ('mark_width','mark_depth','mark_margin'):header.prop(s,key)
        row=header.row();row.scale_y=1.45
        row.operator('cm31.build',text='Generate New Set' if c else 'Generate Mold Box',icon='MOD_SOLIDIFY')
        if c:
            b=ui.box();b.label(text='%d sections   ·   %.1f mL'%(c['count'],c['ml']),icon='INFO')
            b.label(text='Gap %.2f mm  ·  Vents %d'%(c['gap'],c['port_count']-1))
            b.label(text='Inlet %.1f  /  Throat %.1f mm'%(2*json.loads(c['ports'])[0][2],c['throat']))
            if 'lift' in c:
                if c['lift']:
                    b.label(text='Lift the shell first, then separate',icon='TRIA_UP')
                    if c['throat']<2*json.loads(c['ports'])[0][2]-.001:
                        b.label(text='Trim the flared sprue before lifting',icon='ERROR')
                elif c.get('auto_split'):
                    b.label(text='Pull the sections outwards',icon='INFO')
                else:b.label(text='Manual split. Check removal paths',icon='INFO')
                if c.get('peel'):b.label(text='Undercut. Check peel or cut access',icon='ERROR')
            if c.get('feet'):
                ft=c['feet']
                b.label(text='Feet %.1f × %.1f mm'%(ft[0],ft[1]))
                b.label(text='Fill to rim and level the top',icon='INFO')
            b.label(text='Radius %.1f  ·  Step %.2f mm'%(c['corner'],c['pitch']))
            for buttons in [[('CUT','Gap'),('STAND','Flip & Stand')],[('CLOSE','Close'),('OPEN','Open'),('FLIP','Cavity')],[('BASE','Base'),('GEL','Silicone'),('POUR','Pour')]]:
                row=b.row(align=True)
                for mode,label in buttons:
                    if mode=='STAND' and not c.get('feet'):continue
                    row.operator('cm31.display',text=label,depress=(c.get('mode')==mode)).mode=mode
            if c.get('logo_meta'):
                w,h,d=c['logo_meta'][3:]
                b.label(text='Logo  %.1f × %.1f mm   ↑ %.2f mm'%(w,h,d))
                b.operator('cm31.display',text='Check Logo on Silicone',icon='ZOOM_IN').mode='LOGO'
            if c.get('logo_skipped'):b.label(text='No room for logo. Skipped.',icon='ERROR')
            if c.get('mode')=='POUR':
                b.prop(s,'fill',slider=True)
                b.label(text='Height %.1f mm  /  %.1f mL'%(c['H']*s.fill/100.,c['levels'][s.fill]))
            b.operator('cm31.export_zip',text='Export %d STLs as ZIP'%(c['count']+1),icon='EXPORT')
            if c['params']!=parameters(s):
                b.label(text='Settings changed. Generate again.',icon='INFO')
                b.operator('cm31.layout_preset',text='Restore Set Settings').mode='RELOAD'
        if src is None or src.type!='MESH':
            ui.label(text='Select a closed, flat-backed mesh',icon='MESH_DATA')
            return
        ui.label(text=i18n.tr('Master  ·  ')+src.name,translate=False,icon='MESH_DATA')
        dims=np.ptp(np.array([tuple(src.matrix_world @ Vector(t)) for t in src.bound_box]),axis=0);fac=scale_mm(ctx,s,max(dims))
        ui.label(text='%.1f × %.1f × %.1f mm'%tuple(fac*dims))
        ui.prop(s,'unit')
        if not s.relief_mode:ui.prop(s,'up')
        b=ui.box();b.label(text='Feet and Inlet')
        b.prop(s,'support')
        if s.support:
            b.prop(s,'auto_feet')
            if not s.auto_feet:b.prop(s,'arm');b.prop(s,'reach')
        b.prop(s,'auto_feed')
        if not s.auto_feed:
            b.prop(s,'port_mode');b.prop(s,'port');b.prop(s,'flare')
            if s.port_mode=='MANUAL':b.prop(s,'px');b.prop(s,'py')
        b=ui.box();b.label(text='Clamps and Seams')
        b.prop(s,'auto_cut')
        row=b.row(align=True)
        for key,t in [('2/0','Top/Bottom'),('2/90','Left/Right'),('3/0','3-way'),('4/0','4-way')]:
            row.operator('cm31.layout_preset',text=t).mode=key
        subbox=b.column();subbox.enabled=not s.auto_cut
        subbox.row(align=True).prop(s,'seams',expand=True)
        subbox.prop(s,'guide')
        subbox.prop(s,'angle',slider=True)
        subbox.prop(s,'custom')
        if s.custom and not s.auto_cut:
            b.label(text='Clockwise from first seam')
            for i in range(2,int(s.seams)+1):b.prop(s,'a%d'%i,slider=True)
        b.prop(s,'land');b.prop(s,'tabs')
        if s.tabs:
            b.prop(s,'ear');b.prop(s,'ear_t');b.prop(s,'bolts')
            if s.jacket and not s.bolts:b.prop(s,'contour')
            if s.bolts:b.prop(s,'hole')
        ui.prop(s,'holes',icon='TRIA_DOWN' if s.holes else 'TRIA_RIGHT',emboss=False)
        if s.holes:
            b=ui.box()
            b.prop(s,'vents')
            if s.vents:b.prop(s,'vent');b.prop(s,'vent_count');b.prop(s,'vent_gap')
        ui.prop(s,'more',icon='TRIA_DOWN' if s.more else 'TRIA_RIGHT',emboss=False)
        if s.more:
            b=ui.box();b.prop(s,'plan')
            if s.plan=='RECT':b.prop(s,'corner')
            b.prop(s,'jacket');b.prop(s,'release');b.prop(s,'auto_quality')
            if not s.auto_quality:b.prop(s,'pitch')
            for key in ('base','step','fit','embed'):b.prop(s,key)
        ui.prop(s,'show')


classes=(CM31_Options,CM31_OT_setup,CM31_OT_build,CM31_OT_display,CM31_OT_zip,CM31_PT_panel)

def register():
    i18n.register(classes)
    for cls in classes:bpy.utils.register_class(cls)
    bpy.types.Scene.cm31=PointerProperty(type=CM31_Options)
    overlay.register()

def unregister():
    overlay.unregister()
    if hasattr(bpy.types.Scene,'cm31'):del bpy.types.Scene.cm31
    for cls in reversed(classes):bpy.utils.unregister_class(cls)
    i18n.unregister()
