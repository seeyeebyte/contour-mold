# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only viewport plan. No scene geometry is created by this guide."""
from . import i18n
import bpy, math
import numpy as np
from .split import _mm_vec,_mm_tab,get_angles
_hook=None

def plan(s,dims):
    from . import shape,box_dims
    from types import SimpleNamespace
    # Bounds-only quick guide before build; actual safe radius is computed on evaluated geometry.
    hx,hy,hz=np.array(dims)*.5
    margin=s.gel+s.wall+1.
    X=hx+margin;Y=hy+margin
    R=min(X-.04,Y-.04,max(s.wall+1,s.corner))
    if s.plan=='ROUND':X=Y=math.hypot(hx,hy)+margin;R=X*.985
    D=(X,Y,R,hz*2)
    contour=shape(D)
    tab_regions=[]
    for angle in get_angles(s):
        foot,_,_=_mm_tab(contour,angle,s.ear,s.ear_t)
        tab_regions.append((angle,foot))
    return contour,shape(D,s.wall),tab_regions

def draw():
    import gpu,blf
    from gpu_extras.batch import batch_for_shader
    from . import get_input,scale_mm
    ctx=bpy.context
    if ctx.mode!='OBJECT' or not hasattr(ctx.scene,'cmstudio'):return
    s=ctx.scene.cmstudio
    if s.family!='SINGLE' or not ctx.region:return
    if s.trim_bottom:
        from . import trim
        if trim.draw(ctx,s):return
    if not s.guide or ctx.region.width<360:return
    obj=get_input(ctx)
    if not obj or obj.type!='MESH':return
    size=np.array(obj.dimensions)
    size*=scale_mm(ctx,s,max(size))
    a=s.up[-1]
    if a=='X':size=size[[1,2,0]]
    elif a=='Y':size=size[[0,2,1]]
    elif s.up=='AUTO':size=np.delete(size,np.argmin(size)).tolist()+[min(size)]
    try:outer,inner,tabs=plan(s,size)
    except ValueError:return
    sh=gpu.shader.from_builtin('UNIFORM_COLOR')
    def plot(points,col,kind='LINE_STRIP'):
        b=batch_for_shader(sh,kind,{'pos':[tuple(x) for x in points]})
        sh.bind();sh.uniform_float('color',col);b.draw(sh)
    zoom=min(1.7,ctx.preferences.system.ui_scale)
    center=np.array([176.,160.])*zoom
    v=104*zoom/(np.abs(outer).max()+s.ear+s.ear_t)
    def outline(p,c):
        plot(np.r_[p,p[:1]]*v+center,c)
    def text(x,y,words,fsize=13):
        blf.size(0,round(fsize*zoom));blf.color(0,.94,.98,1,1)
        blf.position(0,x,y,0);blf.draw(0,i18n.tr(words))
    try:
        gpu.state.blend_set('ALPHA')
        plot(np.array([[49,24],[303,24],[303,304],[49,24],[303,304],[49,304]])*zoom,(.025,.064,.073,.94),'TRIS')
        gpu.state.line_width_set(1.7*zoom)
        outline(outer,(.44,.87,.82,1));outline(inner,(.30,.52,.55,1))
        for i,(ang,foot) in enumerate(tabs):
            u=_mm_vec(ang)
            end=max(foot@u)
            if s.tabs:outline(foot,(1.,.64,.32,1.))
            point=center+u*end*v
            plot([center,point],(.98,.75,.52,1.))
            point+=u*10*zoom
            text(point[0]-5*zoom,point[1]-4*zoom,str(i+1),12)
        text(65*zoom,280*zoom,'SEAMS   /   '+str(s.seams)+'    +Y  ↑',13)
        text(66*zoom,34*zoom,'   '.join('%g°'%round(d,1) for d in get_angles(s)),12)
    finally:
        gpu.state.line_width_set(1.);gpu.state.blend_set('NONE')

def register():
    global _hook
    if not bpy.app.background:
        _hook=bpy.types.SpaceView3D.draw_handler_add(draw,(),'WINDOW','POST_PIXEL')
def unregister():
    global _hook
    if _hook is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_hook,'WINDOW');_hook=None
