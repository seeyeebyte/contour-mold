# SPDX-License-Identifier: GPL-3.0-or-later
"""Planar back trimming in millimetres, on evaluated private arrays only."""
from . import i18n
import bpy
import numpy as np
import math
from .relief import components,project
from .split import _mm_boolean,_mm_prisms

_view={}
def clear():
    _view.clear()

def invalidate(graph):
    if not _view:return
    ptrs=_view['key'][:3]
    if any(u.id and u.is_updated_geometry and u.id.original.as_pointer() in ptrs for u in graph.updates):clear()

def key(ctx,src):
    from . import suggest_ui
    s=ctx.scene.cmstudio
    return suggest_ui._key(ctx,src)+(s.trim_axis,float(s.trim_depth))

def footprint(v,f,z):
    # A pixel touches the plane when the plane cuts through the solid.
    # Crossing counts, rather than a min/max envelope, preserve through holes.
    a=v[f,2]
    ids=f[(a.min(axis=1)<=z)&(a.max(axis=1)>z)]
    if not len(ids):raise ValueError('The cut misses the solid. Adjust the orientation or trim depth.')
    tri=v[ids]
    A=[];B=[]
    for j in range(3):
        p=tri[:,j];q=tri[:,(j+1)%3]
        for keep,arr in [((p[:,2]<=z)&(q[:,2]>z),A),((p[:,2]>z)&(q[:,2]<=z),B)]:
            a=p[keep];d=q[keep]-a
            arr.append((a[:,:2]+d[:,:2]*((z-a[:,2])/d[:,2])[:,None],np.nonzero(keep)[0]))
    def collect(groups):
        a=np.empty((len(tri),2))
        for val,idx in groups:a[idx]=val
        return a
    return collect(A),collect(B)

def info(v,f,z,preview=False):
    h=float(v[:,2].max())
    if z<=0 or h-z<.25:raise ValueError('Trim too deep. Original thickness %.2f mm. Keep at least 0.25 mm.'%h)
    step=max(np.ptp(v[:,:2],axis=0))/256.
    origin=v[:,:2].min(0)-step*.61
    shape=np.ceil((v[:,:2].max(0)-origin)/step).astype(int)+2
    a,b=footprint(v,f,z)
    a=(a-origin)/step;b=(b-origin)/step
    mask=np.zeros(tuple(shape),bool)
    # Rasterize the real section by even-odd scanlines, avoiding a dense
    # array of every pixel multiplied by every triangle.
    lower=np.minimum(a[:,1],b[:,1])
    upper=np.maximum(a[:,1],b[:,1])
    for j in range(shape[1]):
        use=(lower<=j)&(upper>j)
        p=a[use];d=b[use]-p
        x=np.sort(p[:,0]+d[:,0]*((j-p[:,1])/d[:,1]))
        mask[:,j]=np.searchsorted(x,np.arange(shape[0]))%2==1
    if not mask.any():raise ValueError('Cut face too small. Check the orientation or increase the trim depth slightly.')
    _,sizes=components(mask)
    n=int(np.count_nonzero(sizes>=max(1.,.0005*mask.sum())))
    top=project(v,f,step,origin,shape)
    visible=top>=z
    contact=min(100.,100.*int(mask.sum())/max(1,int(visible.sum())))
    data=dict(patches=n,contact=contact,depth=float(z),kept=h-z)
    if preview:return data,mask,visible
    return data

def require_solid(v,f):
    from . import check_solid
    try:check_solid(v,f,'Master before trim')
    except ValueError:
        raise ValueError('Trim Base needs a watertight solid. Repair the mesh, or turn off Trim Base and enable Flatten back as relief under Units, orientation & base.') from None

def cut(v,f,d):
    """Keep the imprint plane at exactly d after the union's overlap.
    A shallow hidden skirt below the visible surface prevents coplanar
    booleans. There is no second subtraction from the requested height."""
    from . import data_arrays,check_solid,from_arrays,release_tmp,adaptive
    require_solid(v,f)
    h=v[:,2].max()
    if d<=0 or d>=h:raise ValueError('Reduce trim depth or check the front direction')
    x,y=np.abs(v[:,:2]).max(0)+4.
    xy=np.array([[-x,-y],[x,-y],[x,y],[-x,y]])
    base=from_arrays('CM Studio · Trim copy',v,f)
    tool=_mm_prisms([xy],-4.,d)
    try:
        for solver in ('MANIFOLD','EXACT'):
            out=None
            try:
                out=_mm_boolean(base,tool,'DIFFERENCE',solver)
                if not len(out.polygons):continue
                out=adaptive.straighten(out)
                w,t=data_arrays(out)
                if abs(w[:,2].min()-d)>.0002 or abs(w[:,2].max()-h)>.0002:continue
                w[:,2]-=d
                w[np.abs(w[:,2])<.00002,2]=0.
                check_solid(w,t,'Trimmed master')
                if not (w[t,2].max(1)==0.).any():continue
                return w,t
            except (ValueError,RuntimeError):pass
            finally:
                if out is not None:release_tmp(out)
    finally:
        release_tmp(base);release_tmp(tool)
    raise ValueError('Could not close the cut surface. Check the mesh or adjust the trim depth slightly.')

def prepare(v,f,s):
    data=info(v,f,float(s.trim_depth))
    d=float(s.trim_depth)-min(float(s.embed),float(s.trim_depth)*.45)
    w,t=cut(v,f,d)
    offset=(w.min(0)+w.max(0))*.5
    offset[2]=0.
    w-=offset;offset[2]=d
    return w,t,offset,data

def warning(data):
    if data['patches']>1:return 'Cut leaves %d contact areas. A one-piece mold may lock.'%data['patches']
    if data['contact']<42:return 'Small base contact area. Check for undercuts or use Press Mold.'
    return ''

class CMSTUDIO_OT_trim_check(bpy.types.Operator):
    bl_idname='cmstudio.trim_check'
    bl_label='Preview cut'
    bl_description='Show the base contact area and remaining height. Leaves the original untouched and creates no scene objects.'
    def execute(self,ctx):
        from . import get_input,read_source,check_solid
        s=ctx.scene.cmstudio;src=get_input(ctx)
        if src and src.type=='MESH' and _view.get('key')==key(ctx,src):
            clear();return {'FINISHED'}
        clear()
        try:
            if not src or src.type!='MESH' or not s.trim_bottom:raise ValueError('Select a master and enable Trim Base first')
            v,f,*_=read_source(ctx,src,s)
            require_solid(v,f)
            data,mask,visible=info(v,f,float(s.trim_depth),True)
            def runs(a):
                u,v=np.where(np.diff(np.pad(a.T,((0,0),(1,1)))))
                y=u[::2];x=v[::2];xx=v[1::2]
                return np.column_stack([x,y,xx,y,xx,y+1,x,y,xx,y+1,x,y+1]).reshape(-1,2)
            _view.update(key=key(ctx,src),info=data,bg=runs(visible),face=runs(mask),size=mask.shape)
            msg=warning(data)
            self.report({'WARNING'} if msg else {'INFO'},i18n.tr(msg or 'Height %.2f mm · Contact ~%.0f%%'%(data['kept'],data['contact'])))
            return {'FINISHED'}
        except Exception as e:
            self.report({'ERROR'},i18n.tr(str(e)));return {'CANCELLED'}

def controls(ctx,b,s,src):
    b.prop(s,'trim_bottom',text='Trim Base')
    if not s.trim_bottom:return
    b.prop(s,'trim_axis')
    b.prop(s,'trim_depth')
    if s.relief_mode:
        b.label(text='Relief flattening paused while trimming',icon='INFO')
    b.operator('cmstudio.trim_check',text='Hide cut preview' if _view.get('key')==key(ctx,src) else 'Preview base contact',icon='VIEWZOOM')
    if _view.get('key')==key(ctx,src):
        data=_view['info']
        b.label(text='Left %.2f mm · Contact ~%.0f%%'%(data['kept'],data['contact']))
        if warning(data):b.label(text=warning(data),icon='ERROR')
    else:b.label(text='Measured from the lowest point on the back. Only the copy is trimmed.')

def draw(ctx,s):
    from . import get_input
    if not _view or not s.trim_bottom or ctx.region.width<300 or ctx.region.height<280:return False
    src=get_input(ctx)
    if not src or src.type!='MESH' or key(ctx,src)!=_view['key']:return
    import gpu,blf
    from gpu_extras.batch import batch_for_shader
    k=min(1.6,ctx.preferences.system.ui_scale,ctx.region.height/300.,ctx.region.width/320.)
    ctr=np.array([160.,152.])*k
    sh=gpu.shader.from_builtin('UNIFORM_COLOR')
    def plot(p,color):
        batch=batch_for_shader(sh,'TRIS',{'pos':p.tolist()})
        sh.bind();sh.uniform_float('color',color);batch.draw(sh)
    gpu.state.blend_set('ALPHA')
    try:
        plot(np.array([[26,18],[294,18],[294,278],[26,18],[294,278],[26,278]])*k,(.017,.038,.05,.96))
        size=np.array(_view['size'])
        for tag,col in [('bg',(.29,.33,.36,1.)),('face',(.16,.82,.68,1.))]:
            plot((_view[tag]-size*.5)*k*(186./max(size))+ctr,col)
        blf.size(0,int(13*k));blf.color(0,.94,.98,1.,1.)
        blf.position(0,42*k,252*k,0);blf.draw(0,i18n.tr('Green = base contact  ·  Gray = unsupported'))
        blf.position(0,42*k,31*k,0);blf.draw(0,i18n.tr('Trim %.2f mm     Keep %.2f mm'%(s.trim_depth,_view['info']['kept'])))
    finally:gpu.state.blend_set('NONE')
    return True
