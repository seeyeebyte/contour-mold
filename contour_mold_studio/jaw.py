# SPDX-License-Identifier: GPL-3.0-or-later
"""Clip opening limits. All values in mm. Never resize the positive or base."""
import math
from . import i18n
import bpy
from . import clipfit

def required(stack):
    # Round the label upwards. A 7.21 mm requirement must not read 7.2.
    return math.ceil((stack+clipfit.CLEARANCE-.0001)*10)*.1

def base_edge(s):
    # The outermost horizontal land spans z=-step to the top of the lip.
    # Vertical split ears are a separate fastening operation.
    if s.land<=.01:return None
    return s.base+s.step+min(1.1,s.wall*.5)

def wrap_dimensions(s,land=None,floor=None,gates=None):
    from . import pair,lugs
    depth=min(2.7,max(1.2,s.pair_key*.335))
    if floor is None:floor=pair.base_depth(s,depth)
    # The runner always exists when enabled. Optional vent slots may be
    # absent, so resolve the true largest radius again from finished gates.
    radius=(s.pair_runner*.5 if s.pair_feed else 0.) if gates is None else max((g[3] for g in gates),default=0.)
    if land is None:land=max(3.5,min(s.pair_skin,5.),depth+s.pair_play+1.,radius+1.12)
    if s.wrap_style=='RAIL':
        t=max(min(s.wrap_thick,land+s.pair_board-.35),radius+1.4)
        smallest=max(2.5,radius+1.4)
    else:
        t=lugs.gauge(land,s.pair_board,floor)
        smallest=None
    return floor,t,smallest

def state(s,wrap=False,actual=None):
    if wrap:
        if not (s.wrap_lugs and s.wrap_clip_auto):return None
        floor,t,minimum=wrap_dimensions(s) if actual is None else actual
        stack=max(floor+t,2*t)
    else:
        if not clipfit.allowed(s):return None
        floor=0.;t=s.ear_t;minimum=2.4;stack=t*2.
    cfg=clipfit.config(s,stack,wrap=wrap)
    limit=cfg['opening']-cfg['clearance']
    bad=stack>limit+.0001
    size=thin=None
    if bad:
        size=clipfit.preset(stack,wrap)
        candidate=math.floor((min(.5*limit,limit-floor)+.0001)*10.)*.1
        if minimum is not None and minimum-.0001<=candidate<t-.0001:thin=candidate
    return dict(bad=bad,stack=stack,opening=cfg['opening'],name=cfg['name'],
                size=size,thin=thin,floor=floor,t=t,need=required(stack))

def reason(q):
    return 'Clip opens %g mm · Need ≥ %g mm'%(q['opening'],q['need'])

def require(s,wrap=False,actual=None):
    q=state(s,wrap,actual)
    if q and q['bad']:
        raise ValueError(reason(q)+'. Adjust the clip or flange dimensions first.')

def controls(b,s,wrap=False):
    q=state(s,wrap)
    if not q:return
    if wrap:
        b.label(text='Shell on %.2f / closed %.2f mm'%(q['floor']+q['t'],2*q['t']))
    if not q['bad']:
        if wrap:b.label(text='%s clip · Opening ≥ %g mm'%(q['name'],q['need']))
        else:b.label(text='Side tabs %.2f mm total · Opening ≥ %g mm'%(q['stack'],q['need']))
        return
    b.label(text=reason(q),icon='ERROR')
    if not wrap:b.label(text='Tabs %.2f mm total · Allow 0.6 mm extra'%q['stack'])
    if not q['size']:
        b.label(text='No preset fits. Measure the clip and choose Custom.')
    if q['size'] or q['thin']:
        row=b.row(align=True)
        if q['size']:
            label='Use a %g mm clip'%clipfit.PRESETS[q['size']][0]
            row.operator('cmstudio.clip_fix',text=label).mode='SIZE'
        if q['thin']:
            label=('Set each flange to %.1f mm' if wrap else 'Set each tab to %.1f mm')%q['thin']
            row.operator('cmstudio.clip_fix',text=label).mode='THIN'
    return True

class CMSTUDIO_OT_clip_fix(bpy.types.Operator):
    bl_idname='cmstudio.clip_fix'
    bl_label='Adjust clip settings'
    bl_description='Changes settings only. The base, cavity and existing parts stay as they are. Generate a new set to apply.'
    bl_options={'REGISTER','UNDO'}
    mode:bpy.props.EnumProperty(items=[('SIZE','Change clip','Select the smallest clip that opens wide enough'),
                                     ('THIN','Thin tabs or flanges','Reduce thickness only as much as needed to fit the current clip')])
    def execute(self,ctx):
        s=ctx.scene.cmstudio
        wrap=s.family=='WRAP'
        q=state(s,wrap) if s.family in ('SINGLE','WRAP') else None
        value=q and q['bad'] and q[self.mode.lower()]
        if not value:
            self.report({'WARNING'},i18n.tr('This adjustment is unnecessary or unavailable for the current settings'))
            return {'CANCELLED'}
        if self.mode=='SIZE':
            setattr(s,'wrap_clip_size' if wrap else 'clip_size',value)
        else:
            setattr(s,'wrap_thick' if wrap else 'ear_t',value)
        self.report({'INFO'},i18n.tr('Clip settings updated. Generate a new set to apply.'))
        return {'FINISHED'}
