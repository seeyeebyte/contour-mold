# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent upright casting cavity, split into two horizontal silicone pours.
Local tray X,Y are the parting plane. Y always points to the product fill end.
Positive Z points out of each open tray. All work here is in millimetres.
"""
import bpy,math,json,zipfile,struct
import numpy as np
from mathutils import Matrix,Vector
from . import (data_arrays,signed_volume,check_solid,connected,release_tmp,
               rounded,from_arrays,circle,scale_mm,adaptive,material)
from .split import _mm_prisms,_mm_boolean

def basis(axis):
    # Tray A faces the positive normal. Rotate B by pi around tray Y to close.
    return np.array([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]]) if axis=='X' else np.array([[-1.,0.,0.],[0.,0.,1.],[0.,1.,0.]])

def frame(axis,side):
    return np.diag([float(side),1.,float(side)])@basis(axis)

def _validate(me,name):
    if not me or not len(me.polygons):raise ValueError(name+' is empty')
    v,f=data_arrays(me)
    check_solid(v,f,name)
    if not connected(me):raise ValueError(name+' has disconnected parts. Change the split axis or offset.')
    return signed_volume(v,f)

def _bool(a,b,op):
    try:
        out=_mm_boolean(a,b,op)
        if not len(out.polygons):
            release_tmp(out)
            raise ValueError('Split produced no solid. Check the parting plane.')
        return out
    finally:release_tmp(b)

def _next(a,b,op):
    out=_bool(a,b,op)
    release_tmp(a)
    return out

def _poly(title,v,f):
    me=bpy.data.meshes.new(title)
    me.from_pydata(v.tolist(),[],f)
    me.update()
    return me

def _cone(x,y,r,h,side,gap,stretch=0.):
    # A gets a tapered projection towards negative tray Z. B receives an
    # oversized tapered socket including axial clearance and radial play.
    delta=0. if side>0 else gap
    ext=h+delta
    slope=(.20 if stretch else .30)*r/h
    levels=[(-side*ext,r+delta-slope*h),(.19*side,r+delta+slope*.19)]
    levels.sort()
    def profile(r0,z):
        if not stretch:return np.c_[circle(x,y,r0,48),np.full(48,z)]
        a=np.linspace(0.,np.pi,29)
        top=np.c_[x+r0*np.cos(a),y+stretch+r0*np.sin(a)]
        bot=np.c_[x-r0*np.cos(a),y-stretch-r0*np.sin(a)]
        return np.c_[np.vstack((top,bot)),np.full(58,z)]
    n=58 if stretch else 48
    vv=np.vstack([profile(r0,z) for z,r0 in levels])
    faces=[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))]
    for i in range(n):
        j=(i+1)%n
        faces.append((i,j,j+n,i+n))
    return _poly('Paired position key',vv,faces)

def _channel(x,y0,y1,r):
    # Rotate a closed prism so its axis is +Y. Place a vertex at z=0 on
    # either flank. Cross sections on the two trays then coincide.
    n=48 if r>=1.5 else 28
    a=np.arange(n)*2*math.pi/n
    X=x+r*np.cos(a);Z=-r*np.sin(a);Z[[0,n//2]]=0.
    v=np.vstack([np.c_[X,np.full(n,y),Z] for y in [y0,y1+.9]])
    f=[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))]
    for i in range(n):
        j=(i+1)%n
        f.append((i,j,n+j,n+i))
    return _poly('Paired half runner',v,f)

def _section(v,f):
    z=v[:,2];side=z>0
    sel=side[f].sum(1)
    tr=f[(sel==1)|(sel==2)]
    if len(tr)<3:raise ValueError('The parting plane misses the solid.')
    i,j=np.where(side[tr]!=np.roll(side[tr],1,axis=1))
    a,b=tr[i,j],tr[i,j-1]
    points=v[a,:2]+(v[b,:2]-v[a,:2])*(z[a]/(z[a]-z[b]))[:,None]
    seg=points.reshape(-1,2,2)
    seg=seg[np.abs(seg[:,1,0]-seg[:,0,0])>1.e-8]
    if len(seg)<2:raise ValueError('Cross-section too narrow. Change the split axis.')
    return seg

def _feeds(v,f,top,r,vents,vr):
    seg=_section(v,f)
    l=seg[:,:,0].min(1);h=seg[:,:,0].max(1)
    lo,hi=float(l.min()),float(h.max())
    if hi-lo < r*2.2:raise ValueError('Sprue wider than the section. Reduce its diameter or move the parting plane.')
    candidates=[]
    for x in np.linspace(lo,hi,241,endpoint=False)+(hi-lo)*.379/241:
        q=seg[(l<x)&(h>x)]
        if len(q)<2:continue
        a,b=q[:,0],q[:,1]
        z=a[:,1]+(b[:,1]-a[:,1])*((x-a[:,0])/(b[:,0]-a[:,0]))
        z.sort()
        if len(z)%2:continue
        y0,y1=z[-2:]
        if y1-y0<.2:continue
        candidates.append((float(x),float(y1),float(y1-y0)))
    if not candidates:raise ValueError('No sprue path to the master. Move the parting plane.')
    used=[]
    def choose(radius,target,region,weight):
        valid=[(x,y,d) for x,y,d in candidates if region(x) and d>radius*.39
               and min(x-lo,hi-x)>radius*.7 and all(abs(x-a)>radius+b+1.5 for a,_,_,b in used)]
        if not valid:return False
        x,y,d=max(valid,key=lambda item:item[1]-weight*abs(item[0]-target))
        used.append([x,y-min(radius*1.35,d*.56),float(top),radius])
        return True
    if not choose(r,(lo+hi)*.5,lambda x:True,.035):
        raise ValueError('Sprue too wide for this section. Reduce its diameter.')
    if vents:
        mid=used[0][0]
        for sign in [-1.,1.]:
            target=mid+sign*(hi-lo)*.28
            choose(vr,target,lambda x:sign*(x-mid)>max((hi-lo)*.19,r+vr+1.6),.28)
    return np.array(used)

def layout(v,f,axis,offset,gel,wall,key,runner,vents,vent,play,feed=True,corners=False):
    a=v@basis(axis).T
    a[:,2]-=offset
    heights=np.array([a[:,2].max(),-a[:,2].min()])
    if min(heights)<.30:raise ValueError('The plane must cut the master with at least 0.3 mm on each side.')
    if corners and not feed:
        # Three guides leave the lower strip free for a recessed signature.
        # A round index at the crown sets orientation. Two longer rails resist twist.
        r=key*.23
        dot=key*.275
        key_h=min(.265*key,gel*.54)
        reach=key*.5-r
        X,Y=np.max(np.abs(a[:,:2]),axis=0)
        X+=max(gel,2*(r+play)+2.8,dot+r+2*play+2.7)
        Y=max(Y+max(gel,2*(dot+play)+2.8,6.5),.5*key+7.5+play)
        radius=min(4.,X*.33,Y*.26)
        dx=X-(r+play+1.40)
        dy=max(-Y*.32,-Y+6.85+key*.5+play)
        keys=np.array([[0.,Y-(dot+play+1.4),dot,key_h],
                       [-dx,dy,r,key_h],[dx,dy,r,key_h]])
        rails=[0.,reach,reach]
    else:
        r=key*.5
        key_h=min(.85*r,gel*.61)
        clear=max(gel,2*r+2*play+3.)
        X,Y=np.max(np.abs(a[:,:2]),axis=0)+clear
        radius=min(clear*.6,7.)
        dx=r+play+1.4
        keys=np.array([[i*(X-dx),j*(Y-dx),r*(.78 if i<0 and j>0 else 1.),key_h]
                      for i,j in ((-1,1),(1,1),(-1,-1),(1,-1))])
        rails=[0.]*4
    feeds=_feeds(a,f,Y,runner*.5,vents,vent*.5) if feed else np.empty((0,4),dtype=float)
    for x,y0,y1,rr in feeds:
        if min(heights)+gel-rr < 1.:
            raise ValueError('Sprue or vents too deep. Reduce the diameter or thicken the silicone.')
        if np.min(np.abs(keys[:,0]-x)-keys[:,2]-play-rr)<.95:
            raise ValueError('Sprue too close to an alignment key. Reduce the diameter.')
    return dict(X=float(X),Y=float(Y),radius=radius,floor=wall+key_h,
                depth=heights+gel,wall=wall,keys=keys,gates=feeds,
                axis=axis,offset=offset,play=play,rails=rails)

def base_depth(s,depth):
    # Fit the negative registration pocket without coupling the plate to
    # the jacket thickness. Old assemblies store their actual total depth.
    return max(float(getattr(s,'pair_base',s.pair_board+depth)),depth+1.5)

def feed_field(s):
    # The legacy pair_feed flag is also set by older jacket projects.
    # Never interpret that flag as an opt-in to a pierced miniature.
    return 'pair_feed' if s.family=='WRAP' else 'press_feed'

def vents_field(s):
    return 'pair_vents' if s.family=='WRAP' else 'press_vents'

def has_feed(s):
    return bool(getattr(s,feed_field(s),False))

def has_vents(s):
    return has_feed(s) and bool(getattr(s,vents_field(s),False))

def key_depth(s):
    if s.family=='WRAP':return min(2.70,max(1.2,s.pair_key*.335))
    if s.pair_shape=='CONTOUR':return min(.335*s.pair_key,s.pair_skin*.61,2.85)
    if s.pair_corners and not has_feed(s):return min(.265*s.pair_key,s.pair_skin*.54)
    return min(.425*s.pair_key,s.pair_skin*.61)

def make_pair(v,f,s):
    old=set(bpy.data.meshes)
    # An equatorial split can pass through a triangle fan or a nearly
    # coplanar vertex. Only an automatic zero offset may be moved. Every
    # candidate rebuilds BOTH halves, and must pass the same volume, solid,
    # and export-precision tests. Leave any explicit offset untouched.
    trials=(0.,.03,-.03) if not s.pair_shift and s.pair_shape=='CONTOUR' else (float(s.pair_shift),)
    for pos,offset in enumerate(trials):
        try:
            parts,spec=_build(v,f,s,offset)
            if pos:spec['adjusted']=True
            return parts,spec
        except Exception as exc:
            for me in set(bpy.data.meshes)-old:release_tmp(me)
            if (pos==len(trials)-1 or not isinstance(exc,ValueError) or
                    not any(a.casefold() in str(exc).casefold() for a in ('sliver','tangent to the parting plane','volume check','duplicate faces','do not add up to','Boolean'))):
                raise

def _build(v,f,s,offset):
    check_solid(v,f,'3D master')
    spec=layout(v,f,s.pair_axis,offset,s.pair_skin,s.pair_board,
                s.pair_key,s.pair_runner,has_vents(s),s.pair_vent,s.pair_play,
                has_feed(s),s.pair_shape=='RECT' and s.pair_corners)
    follow=s.pair_shape=='CONTOUR'
    if follow:
        from . import press_outline, wrap, wrap_keys
        press_outline.plan(v@basis(s.pair_axis).T,f,s,spec)
    spec['floor']=base_depth(s,max(k[3] for k in spec['keys']))
    detached=s.pair_detach and not has_feed(s)
    if detached:
        from . import press_frame
        press_frame.plan(spec,s)
    X,Y,R,W=spec['X'],spec['Y'],spec['radius'],spec['wall']
    halves=[];parts=[];amounts=[];channels=[];notes=[]
    for k,side in enumerate((1,-1)):
        depth=float(spec['depth'][k])
        verts=v@frame(s.pair_axis,side).T
        verts[:,2]-=side*offset
        verts[np.abs(verts[:,2])<.000008,2]=0.
        outline=wrap.mirror(spec['seam'],side) if follow else rounded(X,Y,R)
        gel=_mm_prisms([outline],0.,depth)
        initial=signed_volume(*data_arrays(gel))
        gel=_next(gel,from_arrays('Original · full master',verts,f),'DIFFERENCE')
        remaining=_validate(gel,'Silicone half')
        half=initial-remaining
        if half<.0001:raise ValueError('One half is too thin. Adjust the split offset.')
        halves.append(float(half))
        for x,y0,y1,r in spec['gates']:
            gel=_next(gel,_channel(side*x,y0,y1,r),'DIFFERENCE')
        channel_volume=0.
        if len(spec['gates']):
            channel_volume=remaining-_validate(gel,'Silicone with sprue')
            if channel_volume<.0001:raise ValueError('Sprue does not pass through')
        channels.append(float(channel_volume))
        for (x,y,r,h),stretch in zip(spec['keys'],spec['rails']):
            gel=_next(gel,_cone(side*x,y,r,h,side,s.pair_play,stretch),
                      'UNION' if side==1 else 'DIFFERENCE')
        gel=adaptive.straighten(gel)
        from . import pair_mark
        if follow:
            gel,note=wrap_keys.stamp(bpy.context,gel,spec,s,side)
            if note.startswith('Logo skipped') and spec.get('logo_pos') and any(t.casefold() in note.casefold() for t in ('thin faces','flipped normals','not fully','Engraving failed','incomplete','increase resolution')):
                for dy in (.05,-.08):
                    a,b,w,h=spec['logo_pos']
                    gel,note=wrap_keys.stamp(bpy.context,gel,dict(spec,logo_pos=(a,b+dy,w,h)),s,side)
                    if not note.startswith('Logo skipped'):break
        else:gel,note=pair_mark.run(bpy.context,spec,s,gel,side)
        notes.append(note)
        amount=_validate(gel,'Keyed silicone')
        rim=wrap.mirror(spec['rim'],side) if follow else rounded(X+W,Y+W,R+W)
        if detached:
            tray,ring=press_frame.build(spec,side,gel,outline,rim,depth)
        else:
            out=_mm_prisms([rim],-spec['floor'],depth)
            outer_volume=signed_volume(*data_arrays(out))
            tray=adaptive.straighten(_mm_boolean(out,gel,'DIFFERENCE'))
            release_tmp(out)
            tray_volume=_validate(tray,'Open tray')
            if abs(outer_volume-amount-tray_volume)>max(.004,outer_volume*1.e-5):
                raise ValueError('Tray and silicone volume check failed. Move the parting plane.')
        for me in ((tray,gel,ring) if detached else (tray,gel)):
            vv,ff=data_arrays(me)
            if me==tray:vv[:,2]-=vv[:,2].min()
            vv=vv.astype('f4').astype(float)
            if len(np.unique(vv,axis=0))!=len(vv) or adaptive.folded(vv[ff],ff):
                raise ValueError('Surface tangent to the parting plane or sliver detected. Shift by 0.03 mm.')
        amounts.append(float(amount/1000))
        parts.append((tray,gel,ring) if detached else (tray,gel))
    original=signed_volume(v,f)
    if abs(sum(halves)-original)>max(.003,original*.00001):
        raise ValueError('The two volumes do not add up to the original. Move the parting plane.')
    spec['mark_note']=notes[0] if notes[0]==notes[1] else 'A '+notes[0]+' / B '+notes[1]
    spec.update(halves=halves,ml=amounts,volume=float(original),channels=channels)
    return parts,spec

OPTIONS=('unit','pair_base','pair_axis','pair_shift','pair_skin','pair_board','pair_key','pair_play',
         'pair_runner','pair_vents','pair_vent','pair_feed','pair_corners','use_mark',
         'mark_source','mark_text','mark_arc','mark_margin','mark_width','mark_depth')
PRESS_OPTIONS=('pair_shape','pair_count','pair_detach','press_fit')
CLIP_OPTIONS=('wrap_clip_auto','wrap_clip_size','wrap_clip_width','wrap_clip_open','wrap_clip_depth')
WRAP_OPTIONS=CLIP_OPTIONS+('fin_count','fin_turn','wrap_auto','wrap_inlet','wrap_bleed','wrap_foot','wrap_lugs','wrap_style','wrap_reach','wrap_thick','wrap_pattern','wrap_rows','wrap_cols','wrap_target','wrap_edge','wrap_inset','wrap_dense')
ROLES=('Tray-A','Tray-B','Rubber-A','Rubber-B')
def settings(c):
    # Stored 3.3.0 assemblies always have a runner and round pins.
    opts=json.loads(c['settings'])
    opts.setdefault('pair_base',float(c.get('floor',opts.get('pair_board',3.))))
    opts.setdefault('pair_feed',True)
    opts.setdefault('pair_corners',False)
    opts.setdefault('use_mark',False)
    opts.setdefault('mark_arc',False)
    if not c.get('wrapped'):
        opts.setdefault('pair_shape','RECT')
        opts.setdefault('pair_count',5)
        opts.setdefault('pair_detach',False)
        opts.setdefault('press_fit',.20)
    if c.get('wrapped'):
        opts.setdefault('wrap_foot',False)
        opts.setdefault('fin_count','4')
        opts.setdefault('fin_turn',0.)
        opts.setdefault('wrap_pattern','RING' if opts['wrap_foot'] else 'AUTO')
        opts.setdefault('wrap_target',0.)
        opts.setdefault('wrap_dense',True)
        opts.setdefault('wrap_edge',False)
        opts.setdefault('wrap_inset',0.)
        opts.setdefault('wrap_rows',2)
        opts.setdefault('wrap_cols',2)
        opts.setdefault('wrap_lugs',False)
        opts.setdefault('wrap_style','TABS' if opts['wrap_lugs'] else 'RAIL')
        opts.setdefault('wrap_reach',15.)
        opts.setdefault('wrap_thick',4.)
        for k,value in zip(CLIP_OPTIONS,(False,'AUTO',19.,8.,8.)):
            opts.setdefault(k,value)
    return opts

def effective(opts):
    # Disabled controls do not change the geometry of an existing press mold.
    d=dict(opts)
    if d.get('pair_feed'):d.pop('pair_detach',None)
    if not d.get('pair_detach'):d.pop('press_fit',None)
    if d.get('pair_shape')!='CONTOUR':d.pop('pair_count',None)
    else:d['pair_corners']=False
    if not d.get('wrap_foot'):d.pop('wrap_pattern',None)
    if d.get('wrap_pattern') not in ('FINS','CASE'):
        d.pop('fin_count',None);d.pop('fin_turn',None)
    if d.get('wrap_pattern')!='AUTO':
        d.pop('wrap_target',None)
        d.pop('wrap_dense',None)
    if d.get('wrap_pattern')!='HALO' and not (d.get('wrap_pattern')=='GRID' and d.get('wrap_edge')):d.pop('wrap_inset',None)
    if d.get('wrap_pattern')!='GRID':
        d.pop('wrap_edge',None)
        d.pop('wrap_rows',None)
        d.pop('wrap_cols',None)
    if not d.get('wrap_lugs'):
        d.pop('wrap_style',None)
        d.pop('wrap_clip_auto',None)
    if not d.get('wrap_clip_auto'):d.pop('wrap_clip_size',None)
    if d.get('wrap_clip_size')!='CUSTOM':
        for k in CLIP_OPTIONS[2:]:d.pop(k,None)
    if d.get('wrap_style')!='RAIL':
        d.pop('wrap_reach',None)
        d.pop('wrap_thick',None)
    if d.get('wrap_auto'):d.pop('wrap_inlet',None)
    if not d['pair_feed']:
        d.pop('pair_runner',None);d['pair_vents']=False
    else:d['pair_corners']=False
    if not d['pair_vents']:d.pop('pair_vent',None)
    if not d.get('use_mark'):
        for key in list(d):
            if key.startswith('mark_'):del d[key]
    return d

def params(s):
    keys=OPTIONS+WRAP_OPTIONS if s.family=='WRAP' else OPTIONS+PRESS_OPTIONS
    out={k:getattr(s,k) for k in keys}
    # Keep serialized assemblies compatible with earlier versions.
    out.update(pair_feed=has_feed(s),pair_vents=has_vents(s))
    if s.family=='WRAP' or s.pair_shape=='CONTOUR':
        out.update(pair_corners=False)
    return json.dumps(out,sort_keys=True)

def active(ctx):
    obj=ctx.active_object
    if not obj or not obj.get('pair_role'):return None
    return next((c for c in obj.users_collection if c.get('pair_group')),None)

def source(ctx):
    c=active(ctx)
    if c:return c.get('pair_source')
    from . import get_input
    return get_input(ctx)

def read(ctx,src,s):
    if not src or src.type!='MESH' or src.get('pair_role') or src.get('cmstudio_role'):
        raise ValueError('Select a complete, closed 3D master.')
    ob=src.evaluated_get(ctx.evaluated_depsgraph_get())
    me=ob.to_mesh()
    try:
        v,f=data_arrays(me)
        if not len(f) or not np.all(np.isfinite(v)):raise ValueError('Master is empty or has invalid coordinates.')
        if len(f)>4000000:raise ValueError('Over 4 million faces. Decimate a copy first.')
        if not connected(me):raise ValueError('Master has separate parts. Merge into one closed solid.')
    finally:ob.to_mesh_clear()
    transform=np.array(ob.matrix_world)
    v=v@transform[:3,:3].T+transform[:3,3]
    mm=scale_mm(ctx,s,float(np.ptp(v,axis=0).max()))
    v*=mm
    size=np.ptp(v,axis=0)
    if size.max()>400.001 or size.min()<.3:raise ValueError('Size out of range. Check units and orientation.')
    centre=(v.max(0)+v.min(0))*.5
    v-=centre
    if signed_volume(v,f)<0:f=f[:,::-1].copy()
    return v,f,float(mm),centre

def pieces(c):
    if c is None:raise ValueError('Select a tray or silicone half in this set.')
    items={o.get('pair_role'):o for o in c.objects}
    roles=ROLES+('Cover-A','Cover-B') if c.get('wrapped') else ROLES+('Frame-A','Frame-B') if c.get('detached') else ROLES
    if not all(key in items for key in roles):raise ValueError('Missing parts. Generate a new set.')
    return [items[key] for key in roles]

def _paint(me,spec,role):
    me.materials.clear()
    if role.startswith('Frame-'):
        me.materials.append(material('Press Mold frame · Teal' if role.endswith('A') else 'Press Mold frame · Aqua',(.07,.45,.40) if role.endswith('A') else (.075,.32,.40)))
    elif role.startswith('Cover-'):
        me.materials.append(material('Fitted shell · Celadon' if role.endswith('A') else 'Fitted shell · Aqua',(.16,.60,.54) if role.endswith('A') else (.16,.41,.52)))
    elif role in ROLES[:2]:
        me.materials.append(material('Tray · Mint' if role==ROLES[0] else 'Tray · Lake blue',
                                     (.21,.65,.59) if role==ROLES[0] else (.20,.50,.58)))
        me.materials.append(material('3D master · Coral',(.91,.32,.29)))
        vv,_=data_arrays(me)
        idx=np.empty(len(me.loops),dtype=np.int32)
        begin=np.empty(len(me.polygons),dtype=np.int32)
        me.loops.foreach_get('vertex_index',idx)
        me.polygons.foreach_get('loop_start',begin)
        mask=(vv[:,2]>(1. if spec.get('wrapped') else .0001))&(np.abs(vv[:,0])<spec['X']-.25)&(np.abs(vv[:,1])<spec['Y']-.25)
        if spec.get('detached'):
            mask=(vv[:,2]>.0001)&(np.abs(vv[:,2]-(spec['flange_depth']-.30))>.0001)
        elif spec.get('contour'):
            mask=(vv[:,2]>.0001)&(vv[:,2]<spec['depth'][0 if role=='Tray-A' else 1]-.0001)
        me.polygons.foreach_set('material_index',np.logical_or.reduceat(mask[idx],begin).astype('i'))
    else:
        if not len(spec['gates']):
            me.materials.append(material('Mini silicone · A' if role==ROLES[2] else 'Mini silicone · B',
                                         (.545,.805,.87) if role==ROLES[2] else (.36,.665,.75)))
        else:
            me.materials.append(material('Silicone · A' if role==ROLES[2] else 'Silicone · B',
                                         (.99,.64,.19) if role==ROLES[2] else (.91,.44,.13)))
    if spec.get('wrapped') and role.startswith(('Rubber-', 'Cover-')):
        # Material-only hints on real contact faces. These never enter the STL.
        heights=np.empty(len(me.vertices)*3,dtype=np.float32)
        me.vertices.foreach_get('co',heights)
        heights=heights[2::3]
        loop=np.empty(len(me.loops),dtype=np.int32)
        starts=np.empty(len(me.polygons),dtype=np.int32)
        me.loops.foreach_get('vertex_index',loop)
        me.polygons.foreach_get('loop_start',starts)
        indices=np.zeros(len(me.polygons),dtype=np.int32)
        def mark(level,name,col):
            keep=np.logical_and.reduceat((np.abs(heights-level)<.00005)[loop],starts)
            if keep.any():
                indices[keep]=len(me.materials)
                me.materials.append(material(name,col))
        if spec.get('wrap_foot') and (not spec.get('shell_feet') or role.startswith('Cover-')):
            mark(float(heights.max()),'Flat support surface',(.09,.30,.46))
        if role.startswith('Cover-'):
            ears=json.loads(spec['lugs'])
            if ears:mark(ears[0]['jaw']-spec['floor'],'Clamp positions',(.99,.49,.16))
        me.polygons.foreach_set('material_index',indices)
    me.set_sharp_from_angle(angle=.5)
    me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),bool))
    me.update()

def stamp(objects):
    # Independent of display transforms and material changes. The actual
    # per-part vertices and face indices must match the last complete build.
    import zlib
    result=[]
    for ob in objects:
        # Face loop topology avoids depending on ngon's tessellation
        # order between different Blender versions.
        v=np.empty(len(ob.data.vertices)*3,dtype=np.float32)
        ob.data.vertices.foreach_get('co',v)
        f=np.empty(len(ob.data.loops),dtype=np.int32)
        ob.data.loops.foreach_get('vertex_index',f)
        result.append("%08x"%zlib.crc32(f.tobytes(),zlib.crc32(v.astype('f4').tobytes())))
    return '.'.join(result)

def _create(ctx,s,src):
    from . import releasecheck
    v,f,factor,centre=read(ctx,src,s)
    wrap_mode=s.family=='WRAP'
    if wrap_mode:
        from . import wrap
        part,spec=wrap.make(v,f,s)
    else:part,spec=make_pair(v,f,s)
    risk=releasecheck.analyze(v,f,axis=spec['axis'],offset=spec['offset'])
    c=bpy.data.collections.new(('CM Split Shell · ' if wrap_mode else 'CM Press Mold · ')+src.name[:32])
    ctx.scene.collection.children.link(c);c['pair_group']=True;c['pair_source']=src
    X,Y,W=spec['X'],spec['Y'],spec['wall']
    if spec.get('detached'):X=spec['press_span']
    right=float((centre[0]+v[:,0].max())/factor)
    from . import right_edge
    right=right_edge(ctx,right)
    width=max(2*(X+W)+10.,float(max(spec['depth']))+X*.72,2*Y+W)
    c['origin']=[right*factor+width+15.,float(centre[1]),0.]
    c['factor']=factor
    c['settings']=params(s)
    if s.use_mark and s.mark_source=='OBJECT' and s.mark_object:c['logo_ob']=s.mark_object
    if s.use_mark and s.mark_source=='TEXT' and s.mark_font:c['logo_font']=s.mark_font
    c['risk']=json.dumps(risk,ensure_ascii=False)
    c['air_height']=float(risk.get('above_seam_mm',0.))
    for k,value in spec.items():
        if k in ('seam','rim','logo_pos') and spec.get('contour') and value is None:continue
        if k in ('keys','gates'):c[k]=json.dumps(np.asarray(value).tolist())
        elif isinstance(value,np.ndarray):c[k]=value.tolist()
        else:c[k]=value
    roles=ROLES+('Cover-A','Cover-B') if wrap_mode else ROLES+('Frame-A','Frame-B') if spec.get('detached') else ROLES
    for i,role in enumerate(roles):
        me=part[i%2][i//2]
        _paint(me,spec,role)
        title=('A  Tray · sockets','B  Tray · pins','A  Silicone · pins (preview only)','B  Silicone · sockets (preview only)','A  Reusable shell','B  Reusable shell')[i]
        if spec.get('detached'):
            if i<2:title=title.replace('Tray','Master base')
            if i>=4:title=('A' if i==4 else 'B')+'  Separate frame'
        if wrap_mode:title=title.replace('Tray','Half-mold base')
        obj=bpy.data.objects.new(title,me)
        c.objects.link(obj)
        obj['pair_role']=role;obj.color=me.materials[0].diffuse_color
    if wrap_mode or spec.get("detached"):c['geometry_id']=stamp(pieces(c))
    return c

def build(ctx,s,src):
    old=set(bpy.data.meshes);groups=set(bpy.data.collections);mats=set(bpy.data.materials)
    try:return _create(ctx,s,src)
    except Exception:
        for c in set(bpy.data.collections)-groups:
            if c.get('pair_group'):
                for obj in list(c.objects):bpy.data.objects.remove(obj,do_unlink=True)
                bpy.data.collections.remove(c)
        for me in set(bpy.data.meshes)-old:release_tmp(me)
        for mat in set(bpy.data.materials)-mats:
            if not mat.users:bpy.data.materials.remove(mat)
        raise

def display(ctx,c,mode,zoom=True):
    objs=pieces(c);factor=c['factor'];axis=c['axis']
    root=Matrix.Translation(Vector(c['origin'])/factor)@Matrix.Scale(1./factor,4)
    spread=c['press_span']+6. if c.get('detached') else c['X']+c['wall']+6.
    desk=bool(c.get('wrapped') and c.get('wrap_foot'))
    if mode in ('SEATED','BACKS') and not desk:
        raise ValueError('No flat support surface. Generate a new set with the current settings.')
    for ob in ctx.selected_objects:ob.select_set(False)
    for i,ob in enumerate(objs):
        side=1 if i%2==0 else -1
        if c.get('detached') and mode in ('TRAYS','BOARDS','COVERS','LIFT'):
            shown= (i<2 and mode!='COVERS') or (i>=4 and mode!='BOARDS')
            dz=0. if mode=='COVERS' else c['floor']
            if mode=='LIFT' and i>=4:dz+=max(c['depth'])+5.
            M=Matrix.Translation((-side*spread,0.,dz))
        elif mode=='BACKS':
            shown=i in ((4,5) if c.get('shell_feet') else (2,3))
            # The registration pins extend out of the parting face on A.
            M=Matrix.Translation((-side*spread,0.,-min(x[2] for x in ob.bound_box)))
        elif mode=='SEATED':
            shown=i>=2
            M=Matrix.Translation((-side*spread,0.,c['cover_depth'][i%2]))@Matrix.Rotation(math.pi,4,'Y')
        elif desk and mode in ('SUPPORT','CLOSE') and not json.loads(c['gates']):
            # The same transforms close both asymmetric halves while leaving
            # the support plane on the desk. A is below B.
            shown=i>=2 and (mode=='SUPPORT' or i<4)
            dz=c['cover_depth'][0] if mode=='SUPPORT' else c['depth'][0]
            M=Matrix.Translation((0.,0.,dz))
            if side==1:M=M@Matrix.Rotation(math.pi,4,'Y')
        elif i>=4 and mode not in ('SUPPORT','CLIP'):
            shown=mode in ('TRAYS','COVERS')
            M=Matrix.Translation((-side*spread,0,c['floor'] if mode=='TRAYS' else 0.))
        elif i<2:
            shown=mode in ('TRAYS','BOARDS')
            M=Matrix.Translation((-side*spread,0,c['floor']))
        elif mode=='FACES':
            shown=True
            M=Matrix.Translation((-side*spread,0.,c['depth'][i-2]))@Matrix.Rotation(math.pi,4,'Y')
        else:
            shown=mode not in ('TRAYS','FACES','BOARDS','COVERS') and (mode!='HALF' or i==2)
            v=Vector((0.,0.,c['Y']))
            if mode=='OPEN':
                v[0 if axis=='X' else 1]=side*max(20.,c['X']*.60)
            M=Matrix.Translation(v)@Matrix(frame(axis,side).T.tolist()).to_4x4()
        ob.matrix_world=root@M
        if ctx.area and ctx.area.type=='VIEW_3D' and ctx.space_data.local_view:
            ob.local_view_set(ctx.space_data,True)
        ob.hide_set(not shown);ob.hide_render=not shown
        if shown:ob.select_set(True)
    c['mode']=mode
    covers=mode in ('COVERS','SUPPORT','CLIP') or (mode=='BACKS' and c.get('shell_feet'))
    pick=objs[0 if mode in ('TRAYS','BOARDS','LIFT') else 4 if covers else 2]
    ctx.view_layer.objects.active=pick if not pick.hide_get() else next(o for o in objs if not o.hide_get())
    ctx.view_layer.update()
    if zoom and ctx.area and ctx.area.type=='VIEW_3D':
        reg=next((r for r in ctx.area.regions if r.type=='WINDOW'),None)
        if reg:
            if mode in ('TRAYS','FACES','BACKS','BOARDS','COVERS'):direction=Vector((0.,.39,-1.))
            elif mode=='SEATED':direction=Vector((.14,1.,-.6))
            elif mode=='CLIP':direction=Vector((1.,.56,-.25) if axis=='X' else (-.56,1.,-.25))
            elif mode=='HALF':direction=Vector((1.,.13,-.16) if axis=='X' else (-.13,1.,-.16))
            else:direction=Vector((.32,1.,-.5) if axis=='X' else (-1.,.32,-.5))
            r=ctx.space_data.region_3d
            r.view_rotation=direction.to_track_quat('-Z','Y');r.view_perspective='ORTHO'
            with ctx.temp_override(region=reg):
                if bpy.ops.view3d.view_selected.poll():bpy.ops.view3d.view_selected(use_all_regions=False)

def export(c,path):
    from pathlib import Path
    out=Path(path)
    if out.suffix.lower()!='.zip':out=out.with_suffix('.zip')
    if out.exists():raise ValueError('File exists. Choose another name.')
    parts=[]
    items=pieces(c)
    if c.get('detached'):
        if any(o.type!='MESH' or o.modifiers or o.data.shape_keys or
               np.max(np.abs(np.array(o.scale)*c['factor']-1))>.0001 for o in items):
            raise ValueError('Tray has extra transforms or modifiers. Regenerate.')
        if c.get('geometry_id') and stamp(items)!=c['geometry_id']:
            raise ValueError('Meshes changed. Regenerate to recheck frames and alignment holes.')
    if c.get('wrapped') and 'audit' in c:
        from .deskcheck import audit
        # Re-check the current printable and preview meshes. Don't export
        # a held-over assembly as a verified result after accidental edits.
        if any(o.type!='MESH' or o.modifiers or o.data.shape_keys or
               np.max(np.abs(np.array(o.scale)*c['factor']-1))>.0001 for o in items):
            raise ValueError('Scale, shape keys or modifiers detected. Regenerate before exporting.')
        if c.get('geometry_id') and stamp(items)!=c['geometry_id']:
            raise ValueError('Meshes changed. Regenerate to recheck clamps and supports.')
        audit([(items[i].data,items[i+2].data,items[i+4].data) for i in range(2)],c)
    exports=zip(('Board-A','Board-B','Cover-A','Cover-B'),items[:2]+items[4:]) if c.get('wrapped') else zip('AB',items[:2])
    if c.get('detached'):exports=zip(('Board-A','Board-B','Frame-A','Frame-B'),items[:2]+items[4:])
    for key,obj in exports:
        if obj.type!='MESH' or obj.modifiers or np.max(np.abs(np.array(obj.scale)*c['factor']-1))>.0001:
            raise ValueError('Tray has scale changes or modifiers. Export the edited tray separately.')
        v,f=data_arrays(obj.data)
        v[:,2]-=v[:,2].min()
        v=v.astype('f4').astype(float)
        check_solid(v,f,'Tray '+key)
        if not connected(obj.data) or len(np.unique(v,axis=0))!=len(v):raise ValueError('Invalid tray topology')
        t=v[f]
        if adaptive.folded(t,f):raise ValueError('Tray has folded or zero-area faces')
        data=np.zeros(len(f),dtype=[('n','<f4',3),('v','<f4',(3,3)),('a','<u2')])
        normals=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
        data['n']=normals/np.linalg.norm(normals,axis=1)[:,None];data['v']=t
        filename=f'CM-Studio-Wrap-{key}.stl' if c.get('wrapped') else f'CM-Studio-Pair-Tray-{key}.stl'
        if c.get('detached'):filename=f'CM-Studio-Pair-{key}.stl'
        parts.append((filename,struct.pack('<80sI',b'Contour Mold Studio Pair / mm',len(f))+data.tobytes()))
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for k,b in parts:z.writestr(k,b)
    return out
