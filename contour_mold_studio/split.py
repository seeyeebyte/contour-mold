# SPDX-License-Identifier: GPL-3.0-or-later
"""Split a centered, vertically extruded mold housing in mm. Blender 5.x."""
import math
import bpy
import bmesh
import numpy as np


def get_angles(s):
    """Clockwise from +Y, first seam first, returned values in [0, 360)."""
    count = int(s.seams)
    if count not in (2, 3, 4):
        raise ValueError('Choose 2, 3 or 4 shell sections.')
    offsets = sorted([0.] + [float(getattr(s, 'a%d' % k)) % 360.
                              for k in range(2, count+1)]) if s.custom else [
                                  360. * i / count for i in range(count)]
    if min(b-a for a,b in zip(offsets, offsets[1:]+[360.])) < 5.:
        raise ValueError('Keep adjacent seams at least 5° apart.')
    return [(float(s.angle)+a) % 360. for a in offsets]


def _mm_vec(deg):
    a = math.radians(deg % 360.)
    p = np.array([math.sin(a), math.cos(a)])
    p[np.abs(p)<1e-12] = 0.
    return p


def _mm_hull(shell):
    # Reconstruct the *printed* boundary, including the actual corner facets.
    pts = np.empty((len(shell.vertices),3),dtype=np.float32)
    shell.vertices.foreach_get('co',pts.ravel())
    pts = pts[pts[:,2] <= pts[:,2].min()+1.e-4,:2].astype(float)
    p = np.unique(pts,axis=0).tolist()
    def half(seq):
        out=[]
        for pt in seq:
            while len(out)>1:
                a,b=out[-2:]
                if (b[0]-a[0])*(pt[1]-a[1]) > (b[1]-a[1])*(pt[0]-a[0])+1.e-10:
                    break
                out.pop()
            out.append(pt)
        return out
    hull=np.array(half(p)[:-1]+half(reversed(p))[:-1])
    if len(hull) < 3:
        raise ValueError('Could not find the outer outline at the base of the shell.')
    return hull


def _mm_tab(hull,deg,length,thick):
    # Trace the outward envelope of the hull in the ear's own coordinate frame.
    # The root follows the faceted wall even when the seam crosses a corner.
    u = _mm_vec(deg)
    v = np.array([u[1],-u[0]])
    a,b=hull@v,hull@u
    an,bn=np.roll(a,-1),np.roll(b,-1)
    # The outer chain of a CCW polygon travels from right to left.
    mask=an<a-1.e-8
    if a.min()>=-thick or a.max()<=thick:
        raise ValueError('Tabs exceed the available shell width. Reduce tab thickness.')
    xy=np.array(sorted([(x,y) for x,y in zip(a[mask],b[mask])] +
                       [(min(an[mask]),bn[mask][np.argmin(an[mask])])]))
    xa=xy[:,0]
    # Ignore an endpoint very close to the side face of the flange.
    x=np.r_[-thick,xa[np.abs(xa)<thick-.0003],thick]
    y=np.interp(x,xa,xy[:,1])
    if np.min(y) < .8:
        raise ValueError('Tab nearly tangent to the shell. Rotate the seam or reduce tab thickness.')
    # Keep a full usable grip length beyond the furthest point of the wall.
    end=float(y.max()+length)
    root=y-.30
    foot=x[:,None]*v+root[:,None]*u
    polygon=np.vstack((foot, end*u+thick*v, end*u-thick*v))
    return polygon, math.degrees(math.atan2(thick,float(root[0]))), math.degrees(math.atan2(thick,float(root[-1])))


def _mm_prisms(polygons,bot,top):
    verts=[];faces=[]
    for xy in polygons:
        # Counter-clockwise polygon, simple and possibly nonconvex.
        n=len(xy); i=len(verts)
        verts.extend((float(x),float(y),z) for z in (bot,top) for x,y in xy)
        faces.append(tuple(range(i+n-1,i-1,-1)))
        faces.append(tuple(range(i+n,i+2*n)))
        for j in range(n):
            k=(j+1)%n
            faces.append((i+j,i+k,i+k+n,i+j+n))
    m=bpy.data.meshes.new('CM Studio · temporary prism')
    try:
        m.from_pydata(verts,[],faces)
        m.update()
        return m
    except Exception:
        bpy.data.meshes.remove(m)
        raise


def _mm_wedge(a,b,rad,bottom,top):
    span=(b-a)%360.
    u=_mm_vec(a)
    if abs(span-180.)<1.e-7:
        v=np.array([u[1],-u[0]])
        xy=rad*np.array([u,-u,v-u,v+u])
    else:
        k=math.ceil(span/75.)
        xy=np.vstack(([0.,0.], [rad*_mm_vec(b-j*span/k) for j in range(k)],rad*u))
    return _mm_prisms([xy],bottom-3.,top+3.)


def _mm_boolean(src,tool,op,solver='MANIFOLD'):
    # Operate on privately linked objects. No selection, mode or original data edits.
    ctx=bpy.context
    tmp=[]
    try:
        for mesh in (src,tool):
            ob=bpy.data.objects.new('CM Studio · split scratch',mesh)
            tmp.append(ob)
            ctx.scene.collection.objects.link(ob)
        mod=tmp[0].modifiers.new('CM Studio · slice','BOOLEAN')
        mod.operation=op
        mod.solver=solver
        mod.object=tmp[1]
        deps=ctx.evaluated_depsgraph_get()
        ev=tmp[0].evaluated_get(deps)
        return bpy.data.meshes.new_from_object(ev, depsgraph=deps)
    finally:
        for ob in reversed(tmp):
            bpy.data.objects.remove(ob,do_unlink=True)


def _mm_check(mesh):
    bm=bmesh.new()
    try:
        bm.from_mesh(mesh)
        if not len(bm.faces):
            raise ValueError('Split produced no solid. Adjust seam angles.')
        if any(not e.is_manifold or not e.is_contiguous for e in bm.edges):
            raise ValueError('Invalid faces after splitting. Rotate the seam slightly and try again.')
        v=bm.calc_volume(signed=True)
        if not v>0.:
            raise ValueError('Incorrect shell orientation. Fix face normals first.')
        return v
    finally:
        bm.free()


def _mm_drills(tabs,angles,s,bottom,top):
    """Through both ears in one cut. Each bore is perpendicular to its seam."""
    diameter=float(getattr(s,'hole',4.4))
    if not math.isfinite(diameter) or diameter<=0.:
        raise ValueError('Bolt hole diameter must be positive.')
    required=diameter+4.  # Keep at least 2 mm around each hole.
    height=top-bottom
    if float(s.ear)+1.e-6 < required:
        raise ValueError('For 2 mm edge clearance, increase tab length to at least %.2f mm or reduce hole diameter.' % required)
    if height+1.e-6 < required:
        raise ValueError('Tab too short for 2 mm edge clearance. Reduce hole diameter or disable bolt holes.')
    levels=(.25,.75) if height>=max(26.,3.*diameter+8.) else (.5,)
    radius=diameter*.5
    n=96
    theta=np.arange(n)*(2.*math.pi/n)
    verts=[];faces=[]
    for (poly,_,_),angle in zip(tabs,angles):
        u=_mm_vec(angle)
        side=np.array([u[1],-u[0]])
        # The outer tip was placed beyond the highest point of both ear roots.
        centre=float(poly[-1]@u)-.5*float(s.ear)
        around=(centre+radius*np.cos(theta))[:,None]*u
        for level in levels:
            j=len(verts)
            z=bottom+level*height+radius*np.sin(theta)
            for sign in (-1.,1.):
                xy=around+sign*(float(s.ear_t)+.015)*side
                verts.extend(np.column_stack((xy,z)).tolist())
            faces.append(tuple(range(j+n-1,j-1,-1)))
            faces.append(tuple(range(j+n,j+2*n)))
            for k in range(n):
                a=j+k; b=j+(k+1)%n
                faces.append((a,b,b+n,a+n))
    area=.5*n*radius**2*math.sin(2.*math.pi/n)
    volume=area*2.*float(s.ear_t)*len(tabs)*len(levels)
    tool=bpy.data.meshes.new('CM Studio · temporary bolt bores')
    try:
        tool.from_pydata(verts,[],faces)
        tool.update()
        return tool,volume
    except Exception:
        bpy.data.meshes.remove(tool)
        raise


def split_shell(shell,s,dims):
    """Return new meshes and XY unit removal directions, one pair per sector.
    dims=(halfwidth,halflength,corner_radius,H); positive angles clockwise from +Y.
    The caller owns all returned, unlinked meshes. Input mesh is never removed.
    """
    X,Y,R,H=map(float,dims)
    bottom=-float(s.step)
    angles=get_angles(s)
    pairs=list(zip(angles,angles[1:]+angles[:1]))
    rad=3.*(math.hypot(X,Y)+(s.ear+s.ear_t if s.tabs else 0.))
    from .adaptive import shaped_ears
    external=s.tabs and not shaped_ears(s)
    parts=[];dirs=[];whole=shell
    try:
        if external:
            if s.ear<=0 or s.ear_t<=0:
                raise ValueError('Tab length and thickness must both be positive.')
            hull=_mm_hull(shell)
            tabs=[_mm_tab(hull,a,s.ear,s.ear_t) for a in angles]
            for i,(a,b) in enumerate(pairs):
                if ((b-a)%360.) <= tabs[i][2]+tabs[(i+1)%len(tabs)][1]+.25:
                    raise ValueError('Tabs too close together. Space the seams farther apart or use thinner tabs.')
            from . import clipfit
            if getattr(s,'clip_auto',False) and not s.bolts:
                tool=clipfit.straight_tool(shell,s,tabs,angles,bottom,H)
            else:tool=_mm_prisms([t[0] for t in tabs],bottom,H)
            try:
                whole=_mm_boolean(shell,tool,'UNION')
            finally:
                bpy.data.meshes.remove(tool)
        volume=_mm_check(whole)
        if external and volume <= _mm_check(shell)+len(tabs)*s.ear*s.ear_t*(H-bottom):
            raise ValueError('Tab attachment failed. Adjust tab size or seam angle.')
        if external and getattr(s,'bolts',False):
            drill,expected=_mm_drills(tabs,angles,s,bottom,H)
            try:
                bored=_mm_boolean(whole,drill,'DIFFERENCE')
            finally:
                bpy.data.meshes.remove(drill)
            bpy.data.meshes.remove(whole)
            whole=bored
            after=_mm_check(whole)
            if abs((volume-after)-expected)>max(.02,.001*expected):
                raise ValueError('Bolt holes do not pass through both tabs. Adjust seam angle or tab length.')
            volume=after
        total=0.
        for a,b in pairs:
            cutter=_mm_wedge(a,b,rad,bottom,H)
            try:
                piece=_mm_boolean(whole,cutter,'INTERSECT')
            finally:
                bpy.data.meshes.remove(cutter)
            parts.append(piece)
            piece.name='CM Studio · Wall %s' % chr(64+len(parts))
            total+=_mm_check(piece)
            dirs.append(tuple(map(float,_mm_vec(a+((b-a)%360.)*.5))))
        if abs(total-volume)>max(.005,volume*5.e-6):
            raise ValueError('Shell volume changed after splitting. Rotate the seam slightly.')
        return parts,dirs
    except Exception:
        for m in parts:
            bpy.data.meshes.remove(m)
        raise
    finally:
        if whole is not shell:
            bpy.data.meshes.remove(whole)
