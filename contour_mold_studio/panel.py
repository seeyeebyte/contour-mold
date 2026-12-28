# SPDX-License-Identifier: GPL-3.0-or-later
import json
import numpy as np
from mathutils import Vector
from . import scale_mm,matches_params,clipfit,trim

def fold(ui,s,k,title):
    on=getattr(s,k)
    ui.prop(s,k,text=title,icon='TRIA_DOWN' if on else 'TRIA_RIGHT',emboss=False)
    return on

def source(ctx,b,s,c,src):
    if not src or src.type!='MESH':
        b.label(text='Source removed. Preview and export still available' if c else 'Select one closed mesh in Object Mode',icon='INFO')
        return False
    dims=np.ptp(np.array([tuple(src.matrix_world@Vector(t)) for t in src.bound_box]),axis=0)
    fac=scale_mm(ctx,s,max(dims))
    b.label(text=src.name,translate=False,icon='MESH_DATA')
    b.label(text='%.1f × %.1f × %.1f mm'%tuple(dims*fac))
    if max(dims)*fac>260:b.label(text='Master over 260 mm. Check your print bed',icon='ERROR')
    return True

def logo(ui,s):
    if not fold(ui,s,'ui_logo','Logo  ·  '+('Curved' if s.mark_arc and s.mark_source!='OBJECT' else 'Straight' if s.mark_source!='OBJECT' else 'Artwork' ) if s.use_mark else 'Logo  ·  Off'):return
    b=ui.box();b.prop(s,'use_mark',text='Add a logo to the silicone')
    if s.use_mark:
        b.prop(s,'mark_source')
        if s.mark_source=='TEXT':
            b.prop(s,'mark_text');b.prop(s,'mark_font')
        if s.mark_source=='OBJECT':b.prop(s,'mark_object')
        else:b.prop(s,'mark_arc')
        for key in ('mark_width','mark_depth','mark_margin'):b.prop(s,key)
        if s.family!='SINGLE':b.label(text='Lower edge · Max 24 mm wide, 0.5 mm deep')

def button(b,kind,c):
    row=b.row();row.scale_y=1.45
    text=('Generate another · ' if c else 'Generate · ')+{'PAIR':'Press Mold','SINGLE':'Flat Back','WRAP':'Split Shell'}[kind]
    row.operator('cmstudio.build' if kind=='SINGLE' else 'cmstudio.pair_build',text=text,icon='MOD_SOLIDIFY')

def stale(b,one):
    r=b.row();r.alert=True;r.label(text='Settings changed. Preview and export still use the old set',icon='ERROR')
    if one:b.operator('cmstudio.layout_preset',text='Restore settings from this set').mode='RELOAD'
    else:b.operator('cmstudio.pair_show',text='Restore settings from this set').mode='RESTORE'

def single(ctx,ui,s,c,src):
    header=ui.box()
    valid=source(ctx,header,s,c,src)
    if valid:
        header.prop(s,'gel',text='Silicone gap (mm)')
        header.prop(s,'wall',text='Shell thickness (mm)')
        header.prop(s,'base',text='Base edge thickness (mm)')
        blocked=False
        if s.tabs and not s.bolts and s.clip_auto:
            clipfit.size(header,s)
            from . import jaw
            blocked=jaw.controls(header,s)
        trim.controls(ctx,header,s,src)
        if s.relief_mode and not s.trim_bottom:header.label(text='Relief fills the back and undercuts',icon='INFO')
        if s.hollow:header.label(text='Hollow master with an open base',icon='INFO')
        target=header.column(align=True)
        target.enabled=not blocked
        button(target,s.family,c)
    if c:
        b=ui.box()
        if not matches_params(c,s):stale(b,True)
        b.label(text='Selected · %d shell sections · %.1f mL'%(c['count'],c['ml']))
        largest=max((max(tuple(o['size_mm'])[:2]) for o in c.objects if o.get('size_mm') and o.get('cmstudio_role') not in (None,'Cavity')),default=0.)
        if largest>260:b.label(text='Largest part %.1f mm. Check bed size'%largest,icon='ERROR')
        b.label(text='Gap %.1f mm · Vents %d'%(c['gap'],c['port_count']-1))
        lip=c.get('lip_height')
        if lip is None:
            b.label(text='Older set. Generate again for a spill lip',icon='INFO')
        elif lip>0:
            b.label(text='Built-in spill lip %.2f mm · Beveled seat'%lip)
        else:
            b.label(text='No spill lip. Test for leaks first',icon='ERROR')
        if c.get('trim_data'):
            data=json.loads(c['trim_data'])
            b.label(text='Trimmed %.2f mm · Height left %.2f mm'%(data['depth'],data['kept']))
            if trim.warning(data):b.label(text=trim.warning(data),icon='ERROR')
        clip=json.loads(c.get('clip_check') or '{}')
        if clip:
            hits=clip['stations']
            b.label(text='%s clips · %d/%d fit · %d widened'%(clip['cfg']['name'],len(hits),clip['total'],sum(h['added']>.001 for h in hits)),icon='ERROR' if clip['issues'] else 'CHECKMARK')
            if clip['issues']:b.label(text=clip['issues'][0],icon='ERROR')
        air=json.loads(c.get('air_result') or '{}')
        if air and air['drop']>air['tol']:b.label(text='Air may be trapped. See checks below.',icon='ERROR')
        if c.get('peel'):b.label(text='Undercuts detected. Check release first',icon='ERROR')
        if c.get('belt_meta'):
            risk=[chr(65+i) for i,x in enumerate(json.loads(c['belt_meta']).get('pull',[])) if x>.01]
            if risk:b.label(text='/'.join(risk)+' may catch when sliding out. Test release first',icon='ERROR')
        if c.get('logo_skipped'):b.label(text='No room for logo. Skipped.',icon='ERROR')
        if c.get('hollow_note'):b.label(text=c['hollow_note'],icon='INFO')
        if clip.get('stations'):
            b.operator('cmstudio.display',text='Clip positions · Preview only',depress=c.get('mode')=='CLAMPS').mode='CLAMPS'
        for buttons in [[('CUT','Gap'),('STAND','Flip & Stand')],[('CLOSE','Close'),('OPEN','Open'),('FLIP','Cavity')],[('BASE','Base'),('GEL','Silicone'),('POUR','Pour')]]:
            row=b.row(align=True)
            for mode,label in buttons:
                if mode=='STAND' and not c.get('feet'):continue
                row.operator('cmstudio.display',text=label,depress=(c.get('mode')==mode)).mode=mode

        if c.get('logo_meta') or c.get('hollow_removed'):
            r=b.row(align=True)
            if c.get('hollow_removed'):r.operator('cmstudio.display',text='Base opening').mode='BOTTOM'
            if c.get('logo_meta'):r.operator('cmstudio.display',text='Show logo').mode='LOGO'
        if c.get('mode')=='POUR':
            b.prop(s,'fill',slider=True)
            b.label(text='Above base %.1f mm  /  %.1f mL'%(c['H']*s.fill/100.,c['levels'][s.fill]))
        if c.get('spring_test'):
            b.label(text='Test clip included. Print one to check the fit')
        b.operator('cmstudio.export_zip',text='Export selected set · %d STLs'%(c['count']+1+int(bool(c.get('spring_test')))),icon='EXPORT')
        if fold(b,s,'ui_details','Checks & removal tips'):
            if clip:
                cfg=clip['cfg']
                b.label(text='Stack %.1f mm · Reach %g mm'%(clip['jaw'],cfg['depth']))
                b.label(text='Clockwise from +Y · Height from base bottom')
                for st in clip['stations']:
                    b.label(text='#%d  %g° · %.1f mm · Tilt %g°'%(st['index'],st['angle'],st['height'],st['tilt']))
                    if st['added']>.001:b.label(text='Widened locally by up to %.1f mm'%st['added'])
                for err in clip['issues'][1:]:b.label(text=err,icon='ERROR')
                b.label(text='Fit only. Side clips do not hold the base down')
            if c.get('joint_info'):
                jo=json.loads(c['joint_info'])
                if jo['posts'] or jo['teeth']:b.label(text='Base pins %d · Seam keys %d'%(jo['posts'],jo['teeth']))
            if lip:
                b.label(text='Lip height measured from the center deck')
            b.label(text='Seat the base flat, clip the seams and test for leaks',icon='INFO')
            if c.get('hollow_removed'):b.label(text='Removed %.1f cm³ · Wall ≥ %.2f mm'%(c['hollow_removed'],c['hollow_wall']))
            if c.get('logo_meta'):b.label(text='Logo %.1f × %.1f mm, %.2f mm deep'%tuple(c['logo_meta'][3:]))
            b.label(text='Inlet %.1f  /  Throat %.1f mm'%(2*json.loads(c['ports'])[0][2],c['throat']))
            if c.get('air_result'):
                air=json.loads(c['air_result'])
                if air['auto']:
                    b.label(text='Auto · Air paths %d · Extra vents %d'%(len(air['paths']),air['count']))
                if air['drop']>air['tol']:
                    b.label(text='Possible air pocket · Drop %.2f mm'%air['drop'],icon='ERROR')
                    b.label(text='Local X %.1f / Y %.1f mm'%tuple(air['xy']))
                    b.label(text='Check inlet, vent spacing or vent limit' if s.vents else 'Enable venting and generate again')
                else:b.label(text='Max drop when pouring %.2f mm'%air['drop'])
                b.label(text='Geometry only. Flow and vacuum not simulated',icon='INFO')
            if 'lift' in c:
                if c['lift']:
                    b.label(text='Lift the shell first, then separate',icon='TRIA_UP')
                    if c['throat']<2*json.loads(c['ports'])[0][2]-.001:
                        b.label(text='Trim the flared sprue before lifting',icon='ERROR')
                elif c.get('auto_split'):
                    b.label(text='Pull the shell sections outward',icon='INFO')
                else:b.label(text='Manual split. Check removal paths',icon='INFO')
                if c.get('peel'):b.label(text='Undercuts may require peeling or a slit',icon='ERROR')
            if c.get('feet'):
                ft=c['feet']
                if c.get('belt_meta'):
                    meta=json.loads(c['belt_meta'])
                    b.label(text='Side ribs %d · Rise about %.1f mm'%(len(meta['levels']),meta['depth']))
                    b.label(text='Upright ribs %.1f mm thick. Unclip before separating'%meta['arm'])
                    if 'pull' in meta:
                        b.label(text='Max possible overlap per section %.2f mm² (sampled)'%max(meta['pull']))
                        b.label(text='Shell and silicone only. Flex and keys excluded',icon='INFO')
                b.label(text='Feet %.1f × %.1f mm'%(ft[0],ft[1]))
                b.label(text='Fill to rim and level the top',icon='INFO')
            b.label(text='Radius %.1f  ·  Step %.2f mm'%(c['corner'],c['pitch']))

    if not valid:return
    if fold(ui,s,'ui_shape','Units, orientation & base'):
        header=ui.box();header.prop(s,'unit')
        if not (s.relief_mode or s.trim_bottom):header.prop(s,'up')
        header.prop(s,'step',text='Center step height (mm)')
        header.label(text='Center %.2f mm before openings and logos'%(s.base+s.step))
        header.label(text='Built-in spill lip with a beveled seat',icon='INFO')
        if not s.trim_bottom:header.prop(s,'relief_mode')
        if s.relief_mode and not s.trim_bottom:
            header.label(text='Keep the front and fill the back and undercuts',icon='INFO')
            header.prop(s,'up',text='Relief direction')
            if s.up=='AUTO':header.label(text='Auto looks down from world +Z')
            header.prop(s,'relief_step')
        header.prop(s,'hollow')
        if s.hollow:
            header.prop(s,'hollow_wall')
            header.prop(s,'hollow_taper')
            header.label(text='Base open underneath. Thin areas stay solid',icon='INFO')
            header.label(text='Check overhangs, bridges and supports in the slicer')

    if fold(ui,s,'ui_clip','Shell sections & clamp tabs'):
        b=ui.box()
        b.prop(s,'auto_cut')
        row=b.row(align=True)
        for key,t in [('2/0','Top/Bottom'),('2/90','Left/Right'),('3/0','3-way'),('4/0','4-way')]:
            row.operator('cmstudio.layout_preset',text=t).mode=key
        subbox=b.column();subbox.enabled=not s.auto_cut
        subbox.row(align=True).prop(s,'seams',expand=True)
        subbox.prop(s,'guide')
        subbox.prop(s,'angle',slider=True)
        subbox.prop(s,'custom')
        if s.custom and not s.auto_cut:
            b.label(text='Clockwise from first seam')
            for i in range(2,int(s.seams)+1):b.prop(s,'a%d'%i,slider=True)
        b.prop(s,'land')
        from . import indexkit
        indexkit.controls(b,s)
        from . import jaw
        edge=jaw.base_edge(s)
        if edge is not None:
            b.label(text='Optional base clip · Stack %.2f mm, opening ≥ %g mm'%(edge,jaw.required(edge)))
        b.prop(s,'tabs')
        if s.tabs:
            b.prop(s,'ear');b.prop(s,'ear_t');b.prop(s,'bolts')
            if s.jacket and not s.bolts:b.prop(s,'contour')
            if s.bolts:b.prop(s,'hole')
            else:clipfit.controls(b,s,compact=True)

    if fold(ui,s,'ui_feed','Feet, inlet & vents  ·  '+('Auto' if s.smart_air else 'At peaks') if s.vents else 'Feet, inlet & vents  ·  Vents off'):
        b=ui.box()
        b.prop(s,'support')
        if s.support:
            if s.jacket:
                b.prop(s,'banded')
                if s.banded:
                    b.prop(s,'belt_count')
                    b.label(text='Pull sections outward. Ribs sit level when flipped',icon='INFO')
                    if s.release:b.prop(s,'release')
            b.prop(s,'auto_feet')
            if not s.auto_feet:b.prop(s,'arm');b.prop(s,'reach')
        b.prop(s,'auto_feed')
        if not s.auto_feed:
            b.prop(s,'port_mode');b.prop(s,'port');b.prop(s,'flare')
            if s.port_mode=='MANUAL':b.prop(s,'px');b.prop(s,'py')
        b.prop(s,'vents')
        if s.vents:
            b.prop(s,'smart_air')
            if not s.smart_air:b.label(text='Legacy · Vent at peaks')
            b.prop(s,'vent');b.prop(s,'vent_count');b.prop(s,'vent_gap')

    logo(ui,s)
    if fold(ui,s,'more','Resolution, fit & preview'):
        b=ui.box();b.prop(s,'plan')
        if s.plan=='RECT':b.prop(s,'corner')
        b.prop(s,'jacket');b.prop(s,'release');b.prop(s,'auto_quality')
        if not s.auto_quality:b.prop(s,'pitch')
        for key in ('fit','embed'):b.prop(s,key)
        b.prop(s,'show')
