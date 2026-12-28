# SPDX-License-Identifier: GPL-3.0-or-later
# Non-printing reference clips. Neither the single nor the paired exporter
# enumerates preview objects when writing the part list.
import json
import bpy
import numpy as np
from . import clipfit,from_arrays,material

def block(l,r,b,u,h,H):
 x,y,z=np.array([(i,j,k) for k in (h,H) for j in (b,u) for i in (l,r)]).T
 q=np.array([[0,2,3,1],[4,5,7,6],[0,4,6,2],[1,3,7,5],[0,1,5,4],[2,6,7,3]])
 return np.column_stack([x,y,z]),np.concatenate([q[:,[0,1,2]],q[:,[0,2,3]]])
def cylinder(points,r,n=14):
 p=np.array(points);t=np.gradient(p,axis=0);t/=np.linalg.norm(t,axis=1)[:,None]
 b=np.cross(t,[0,1.,0]);b/=np.linalg.norm(b,axis=1)[:,None];c=np.cross(t,b)
 x=np.arange(n)*2*np.pi/n
 v=np.vstack([(p[:,None]+r*(np.cos(x)[None,:,None]*b[:,None,:]+np.sin(x)[None,:,None]*c[:,None,:])).reshape(-1,3),p[0],p[-1]])
 i=np.arange(n*(len(p)-1));j=i+1;j[(j%n)==0]-=n;u=np.arange(n);o=(u+1)%n
 return v,np.concatenate([np.c_[i,j,j+n],np.c_[i,j+n,i+n],np.c_[u*0+len(v)-2,o,u],np.c_[u*0+len(v)-1,u+i.size,o+i.size]])
def clip():
 out=[]
 def make(verts,tris,color):
  out.append((verts,tris,color))
 def mirror(v,f,mat):
  make(v,f,mat);make(v*[1,-1,1],f[:,::-1],mat)
 def bend(l,r,inside,outside,angle,length=19.):
  v,f=block(l,r,inside,outside,-length/2,length/2)
  v[:,1]+=angle*(v[:,0]-l)
  return v,f
 # side wings & spine
 make(*block(10.95,11.38,-5.34,5.34,-9.5,9.5),6)
 mirror(*bend(0.,11.18,3.3,3.72,.144),6)
 # rolled spring lip
 mirror(*cylinder([[1.01,4.66,-9.5],[1.01,4.66,9.5]],1.01,28),6)
 mirror(*cylinder([[10.9,4.93,-9.5],[10.9,4.93,9.5]],.51,20),6)
 # fine wire grips
 p=np.array([[1.01,4.66,-8.45],[1.01,4.66,-9.35],[1.25,4.8,-9.88],[1.83,5.0,-10.05],[3.45,5.51,-9.46],[9.25,6.31,-5.86],[12.,6.83,-4.66],[14.,7.07,-4.19],[18.,7.68,-4.10],[20.3,7.91,-4.13],[22.15,8.,-4.42],[25.15,7.68,-5.4],[26.3,7.43,-5.52],[27.17,7.24,-5.28],[27.9,7.08,-4.7],[28.43,7.02,-3.65],[28.55,7.,-2.58],[28.6,7.,0.]])
 p=np.vstack([p,p[-2::-1]*[1,1,-1]])
 mirror(*cylinder(p,.57,16),7)
 return out
def join(sets):
 vs=[];fs=[];ms=[];n=0
 for v,f,mat in sets:
  fs.append(f+n);vs.append(v);n+=len(v);ms.append(np.full(len(f),mat))
 return np.vstack(vs),np.vstack(fs),np.concatenate(ms)

def mesh(c):
    data=json.loads(c['clip_check'])
    cfg=data['cfg']
    actual=json.loads(c['actual'])
    v,f,col=join(clip())
    # Thickness translates each jaw independently of the wire diameter.
    v[:,0]*=cfg['depth']/8.
    v[:,2]*=cfg['width']/19.
    v[:,1]+=np.sign(v[:,1])*(data['jaw']*.5-3.3)
    parts=[]
    for hit in data['stations']:
        a=np.deg2rad(hit['tilt'])
        mat=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
        pos=np.array([hit['radial'],0.,hit['height']-actual['base']-actual['step']])
        parts.append(((v@mat+pos)@clipfit.basis(hit['angle']),f,col))
    vs,fs=np.vstack([p[0] for p in parts]),np.vstack([p[1]+j*len(v) for j,p in enumerate(parts)])
    me=from_arrays('CM Studio · Clip preview',vs,fs)
    me.materials.append(material('Jaws',(.96,.24,.045)))
    me.materials.append(material('Wire handles',(.30,.35,.39)))
    me.polygons.foreach_set('material_index',np.tile(col-6,len(parts)).astype(np.int32))
    me.set_sharp_from_angle(angle=.68)
    me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),bool))
    return me

def show(ctx,c,base,mode):
    ob=next((o for o in c.objects if o.get('mm_clip_preview')),None)
    if mode=='CLAMPS':
        if not ob:
            ob=bpy.data.objects.new('Clip preview · Do not print',mesh(c))
            c.objects.link(ob)
            ob['mm_clip_preview']=True
            ob.hide_select=True
            ob.hide_render=True
            ctx.view_layer.update()
        ob.matrix_world=base.matrix_world
        if ctx.area and ctx.area.type=='VIEW_3D' and ctx.space_data.local_view:
            ob.local_view_set(ctx.space_data,True)
    if ob:ob.hide_set(mode!='CLAMPS')
