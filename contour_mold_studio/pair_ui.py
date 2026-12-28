# SPDX-License-Identifier: GPL-3.0-or-later
"""Operators and controls for the independent two-pour workflow."""
from . import i18n
import bpy,traceback,json
from bpy.props import StringProperty
from . import pair

class CMSTUDIO_OT_pair_compare(bpy.types.Operator):
    bl_idname='cmstudio.pair_compare'
    bl_label='Compare X and Y splits'
    bl_description='Choose the available axis with fewer likely undercuts at this offset. The master stays intact.'
    bl_options={'REGISTER','UNDO'}
    def execute(self,ctx):
        from . import releasecheck
        if ctx.window:ctx.window.cursor_set('WAIT')
        try:
            s=ctx.scene.cmstudio
            v,f,_,_=pair.read(ctx,pair.source(ctx),s)
            candidates=[];labels=[]
            for axis in ('X','Y'):
                try:
                    t=releasecheck.analyze(v,f,axis=axis,offset=s.pair_shift)
                    if not t['crosses_plane']:raise ValueError('No intersection')
                except ValueError as e:
                    labels.append(axis+' '+str(e));continue
                candidates.append((t['score'],t['above_seam_mm'],axis!=s.pair_axis,axis))
                labels.append('%s %.1f%%'%(axis,t['risk_pct'])+('(incomplete projection)' if t['unknown_pct'] else ''))
            if not candidates:raise ValueError('  /  '.join(labels))
            best=min(candidates)
            s.pair_axis=best[-1]
            self.report({'INFO'},i18n.tr('Projected undercuts  '+'  /  '.join(labels)+'  ·  Selected '+best[-1]))
            return {'FINISHED'}
        except Exception as e:
            self.report({'ERROR'},i18n.tr(str(e)));return {'CANCELLED'}
        finally:
            if ctx.window:ctx.window.cursor_set('DEFAULT')

class CMSTUDIO_OT_pair_build(bpy.types.Operator):
    bl_idname='cmstudio.pair_build'
    bl_label='Generate trays A and B'
    bl_description='Keep the original and generate two printable sets and silicone previews along the split axis'
    bl_options={'REGISTER','UNDO'}
    def execute(self,ctx):
        if ctx.window:ctx.window.cursor_set('WAIT')
        try:
            s=ctx.scene.cmstudio
            if s.family=='WRAP':
                from . import jaw
                jaw.require(s,wrap=True)
            c=pair.build(ctx,s,pair.source(ctx))
            pair.display(ctx,c,'BOARDS' if c.get('wrapped') else 'TRAYS')
            risk=json.loads(c['risk'])
            if c.get('clip_plan') and json.loads(c['clip_plan']).get('warning'):
                self.report({'WARNING'},i18n.tr(json.loads(c['clip_plan'])['warning']))
            elif any(d>t for _,d,t in json.loads(c.get('fin_stats','[]'))):
                self.report({'WARNING'},i18n.tr('Air may be trapped. Check the flagged half in the panel.'))
            elif risk['unknown_pct']>0:self.report({'WARNING'},i18n.tr('Partial projection. Check mesh closure and undercuts.'))
            elif 'Logo skipped' in c.get('mark_note',''):self.report({'WARNING'},i18n.tr(c['mark_note']))
            elif risk['risk_pct']>0:self.report({'WARNING'},i18n.tr('Possible undercuts. Review the split and pull direction.'))
            elif pair.has_feed(s) and pair.has_vents(s) and len(json.loads(c['gates']))<3:self.report({'WARNING'},i18n.tr('Fewer than two vents. Check the air escape path.'))
            elif c.get('wrapped'):self.report({'INFO'},i18n.tr('Two bases and two fitted shells ready. Check fit and print size.'))
            elif c.get('detached'):self.report({'INFO'},i18n.tr('Masters fused to bases. Clamp each matching frame in place before pouring silicone.'))
            else:self.report({'INFO'},i18n.tr('Lay both trays flat, pour separately and join the silicone halves after curing.'))
            return {'FINISHED'}
        except Exception as e:
            traceback.print_exc()
            self.report({'ERROR'},i18n.tr(str(e)));return {'CANCELLED'}
        finally:
            if ctx.window:ctx.window.cursor_set('DEFAULT')

class CMSTUDIO_OT_pair_show(bpy.types.Operator):
    bl_idname='cmstudio.pair_show'
    bl_label='Preview Press Mold'
    bl_options={'UNDO'}
    mode:StringProperty()
    def execute(self,ctx):
        try:
            c=pair.active(ctx)
            if self.mode=='RESTORE':
                ctx.scene.cmstudio.family='WRAP' if c.get('wrapped') else 'PAIR'
                for k,v in pair.settings(c).items():
                    if k not in pair.OPTIONS+pair.WRAP_OPTIONS+pair.PRESS_OPTIONS:continue
                    if k=='pair_feed':k=pair.feed_field(ctx.scene.cmstudio)
                    if k=='pair_vents':k=pair.vents_field(ctx.scene.cmstudio)
                    setattr(ctx.scene.cmstudio,k,v)
                if c.get('logo_ob'):ctx.scene.cmstudio.mark_object=c['logo_ob']
                if ctx.scene.cmstudio.mark_source=='TEXT':ctx.scene.cmstudio.mark_font=c.get('logo_font')
            else:pair.display(ctx,c,self.mode)
            return {'FINISHED'}
        except Exception as e:
            self.report({'ERROR'},i18n.tr(str(e)));return {'CANCELLED'}

class CMSTUDIO_OT_pair_export(bpy.types.Operator):
    bl_idname='cmstudio.pair_export'
    bl_label='Export STLs'
    bl_description='Export each printable part at Z=0. Silicone previews are excluded.'
    filepath:StringProperty(subtype='FILE_PATH')
    filter_glob:StringProperty(default='*.zip',options={'HIDDEN'})
    def invoke(self,ctx,event):
        self.filepath='Contour-Mold-Studio-Contour-Pair.zip' if pair.active(ctx).get('wrapped') else 'Contour-Mold-Studio-Pair.zip'
        ctx.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}
    def execute(self,ctx):
        try:
            pair.export(pair.active(ctx),bpy.path.abspath(self.filepath))
            c=pair.active(ctx)
            self.report({'INFO'},i18n.tr('Exported two master bases and two separate frames.' if c.get('detached') else 'Exported two bases and two shells.' if c.get('wrapped') else 'Trays A and B exported. Print each flat.'))
            return {'FINISHED'}
        except Exception as e:
            self.report({'ERROR'},i18n.tr(str(e)));return {'CANCELLED'}

classes=(CMSTUDIO_OT_pair_compare,CMSTUDIO_OT_pair_build,CMSTUDIO_OT_pair_show,CMSTUDIO_OT_pair_export)


def controls(ctx,ui,s):
    from . import panel,clipfit
    src=pair.source(ctx);c=pair.active(ctx)
    wrap=s.family=='WRAP'
    if c and bool(c.get('wrapped'))!=wrap:
        ui.label(text='Switching modes starts from the original.',icon='INFO')
        c=None
    separate=not wrap and s.pair_detach and not pair.has_feed(s)
    b=ui.box()
    valid=panel.source(ctx,b,s,c,src)
    if valid:
        b.label(text=('Pair bases with shells. Pour separately.' if wrap else 'Master on base · Separate frame' if separate else 'Master and tray print as one'))
        b.row(align=True).prop(s,'pair_axis',expand=True)
        b.prop(s,'pair_skin',text='Target silicone thickness (mm)' if wrap else 'Silicone above master (mm)')
        b.prop(s,'pair_board',text='Shell thickness (mm)' if wrap else 'Frame thickness (mm)')
        b.prop(s,'pair_base')
        pocket=pair.key_depth(s)
        bottom=pair.base_depth(s,pocket)
        if bottom>s.pair_base+.0001:
            b.label(text='Socket floor needs a %.2f mm base'%bottom,icon='INFO')
        blocked=False
        if wrap and s.wrap_lugs and s.wrap_clip_auto:
            clipfit.size(b,s,wrap=True)
            from . import jaw
            blocked=jaw.controls(b,s,wrap=True)
        if s.pair_shift:b.label(text='Split offset %+.2f mm'%s.pair_shift,icon='INFO')
        if pair.has_feed(s):b.label(text='Close, then pour through the sprue.',icon='INFO')
        if wrap and not s.wrap_foot:b.label(text='No flat support. Use a stand.',icon='INFO')
        target=b.column(align=True)
        target.enabled=not blocked
        panel.button(target,s.family,c)
    if c:
        opts=pair.settings(c);risk=json.loads(c['risk'])
        gates=json.loads(c['gates'])
        b=ui.box()
        if (pair.effective(opts)!=pair.effective(json.loads(pair.params(s))) or
                (s.use_mark and s.mark_source=='OBJECT' and c.get('logo_ob')!=s.mark_object) or
                (s.use_mark and s.mark_source=='TEXT' and c.get('logo_font')!=s.mark_font)):
            panel.stale(b,False)
        b.label(text='Selection · %s split · %.1f mL total'%(c['axis'],sum(c['ml'])))
        b.label(text='A %.1f / B %.1f mL'%tuple(c['ml'])+(' · With sprue' if gates else ' · No sprue'))
        if c.get('print_width') and max(c['print_width'])>260:
            b.label(text='Over 260 mm with tabs. Check bed size.',icon='ERROR')
        if risk['risk_pct']>0:b.label(text='Check release · %.1f%% likely undercuts'%risk['risk_pct'],icon='ERROR')
        if risk['unknown_pct']>0:b.label(text='Projection incomplete. Check mesh.',icon='ERROR')
        if 'Logo skipped' in c.get('mark_note',''):b.label(text='Logo skipped. See details below.',icon='ERROR')
        if c.get('detached'):
            from .jaw import required
            b.label(text='Stack %.2f · Opening ≥ %g mm'%(c['press_jaw'],required(c['press_jaw'])))
        if wrap:
            plan=json.loads(c.get('clip_plan') or '{}')
            ears=json.loads(c.get('lugs') or '[]')
            if plan.get('warning'):b.label(text=plan['warning'],icon='ERROR')
            elif plan and ears:
                b.label(text='%s clip · %d per half · %d widened'%(plan['name'],len(ears),plan['added']),icon='CHECKMARK')
            if c.get('shell_feet') and not c.get('joined_support'):b.label(text='Regenerate for continuous ribs.',icon='INFO')
            if c.get('shell_feet'):b.label(text='Keep shells for support. Trim sprues flush.',icon='INFO')
            if c.get('mode')=='CLIP':b.label(text='Clamp view only. Do not pour upright.',icon='INFO')
            if any(dp>lim for _,dp,lim in json.loads(c.get('fin_stats','[]'))):
                b.label(text='Air may be trapped. See checks below.',icon='ERROR')
        groups=[[('OPEN','Open'),('HALF','One half'),('CLOSE','Close')]]
        if wrap:
            groups.insert(0,[('BOARDS','Bases'),('COVERS','Shells'),('TRAYS','Pour setup')])
            if c.get('wrap_foot'):
                groups.insert(1,[('BACKS','Supports' if c.get('fin_count') else 'Back ribs' if c.get('rib_rows') else 'Ring'),('SEATED','Flat in shells'),('FACES','Silicone')])
                groups.append([('CLIP','Clamp view'),('SUPPORT','Closed in shells')])
            else:groups.append([('FACES','Cavities'),('SUPPORT','Closed in shells')])
        elif c.get('detached'):
            groups.insert(0,[('TRAYS','Fit frames'),('LIFT','Lift frames'),('FACES','Cavities')])
            groups.insert(1,[('BOARDS','Bases only'),('COVERS','Frames only')])
        else:groups.insert(0,[('TRAYS','Open tray'),('FACES','Cavities')])
        for group in groups:
            row=b.row(align=True)
            for mode,title in group:
                row.operator('cmstudio.pair_show',text=title,depress=c.get('mode')==mode).mode=mode

        b.operator('cmstudio.pair_export',text='Export selected set · %d STLs'%(4 if wrap or c.get('detached') else 2),icon='EXPORT')
        if panel.fold(b,s,'ui_details','Checks and clamp dimensions' if wrap else 'Checks and key dimensions'):
            details(b,s,c,wrap,separate)
    if valid:
        if panel.fold(ui,s,'ui_shape','Units, split and alignment'):
            b=ui.box()
            b.prop(s,'unit')
            b.prop(s,'pair_shift')
            b.operator('cmstudio.pair_compare',text='Check undercuts and pick X or Y',icon='VIEWZOOM')
            b.label(text='Socket %.2f / Floor %.2f mm'%(pocket,bottom-pocket))
            if not wrap:
                b.row(align=True).prop(s,'pair_shape',expand=True)
                if not pair.has_feed(s):
                    b.prop(s,'pair_detach')
                    if s.pair_detach:b.prop(s,'press_fit')
                    if s.pair_shape=='RECT':b.prop(s,'pair_corners',text='3 keys · 1 pin and 2 short bars')
                else:b.label(text='Sprue requires a one-piece tray.',icon='INFO')
                if s.pair_shape=='CONTOUR':
                    b.prop(s,'pair_count')
                    b.label(text='Smaller first pin marks orientation.')
            row=b.row(align=True)
            row.prop(s,'pair_key',text='Bar length' if not wrap and s.pair_shape=='RECT' and s.pair_corners and not pair.has_feed(s) else 'Pin diameter')
            row.prop(s,'pair_play')
        if wrap:
            if panel.fold(ui,s,'ui_clip','Tabs and clamp size'):
                b=ui.box()
                b.prop(s,'wrap_lugs')
                if s.wrap_lugs:
                    from . import clipfit
                    clipfit.controls(b,s,wrap=True,compact=True)
                    b.row(align=True).prop(s,'wrap_style',expand=True)
                    if s.wrap_style=='RAIL':
                        b.prop(s,'wrap_reach')
                        b.prop(s,'wrap_thick')
                        if pair.has_feed(s) and s.pair_runner*.5+1.4>s.wrap_thick:
                            b.label(text='Thickened to %.1f mm for sprue'%(s.pair_runner*.5+1.4),icon='INFO')

            if panel.fold(ui,s,'ui_support','Supports  ·  '+('Shell ribs' if s.wrap_pattern=='CASE' else 'Self-supporting silicone') if s.wrap_foot else 'Supports  ·  Off'):
                b=ui.box()
                b.prop(s,'wrap_foot')
                if s.wrap_foot:
                    b.prop(s,'wrap_pattern')
                    light=s.wrap_pattern in ('FINS','CASE')
                    if light:
                        b.row(align=True).prop(s,'fin_count',expand=True)
                        b.prop(s,'fin_turn')
                        b.label(text='Lay flat in the matching shell.' if s.wrap_pattern=='CASE' else 'Separate fins · No outer ring',icon='INFO')
                    elif s.wrap_pattern=='GRID':
                        b.prop(s,'wrap_rows')
                        b.prop(s,'wrap_cols')
                        b.prop(s,'wrap_edge')
                        if s.wrap_edge:b.prop(s,'wrap_inset')
                    elif s.wrap_pattern=='HALO':
                        b.prop(s,'wrap_inset')
                    elif s.wrap_pattern=='AUTO':
                        b.prop(s,'wrap_dense')
                        if not s.wrap_dense:b.label(text='Up to 2 rows and 2 columns')
                        b.prop(s,'wrap_target')
                        if s.wrap_target==0:
                            b.label(text='Auto target %.1f mm · Adjustable'%min(36.,max(10.,s.pair_skin*4.)))
                        b.label(text='Prefer lower volume within target.')
                        b.label(text='If none fit, weigh span against volume.')
                    elif s.wrap_pattern=='RING':
                        b.label(text='No outer ribs. Support soft molds in shells.',icon='INFO')
                    if s.wrap_pattern!='CASE':b.label(text='Use shells for soft, thin or loaded molds.',icon='INFO')
                else:b.label(text='No flat support. Use a stand.',icon='INFO')

        if panel.fold(ui,s,'ui_feed',('Inlets and vents' if wrap else 'Casting sprue')+('  ·  Pour closed' if pair.has_feed(s) else '  ·  Press without sprue')):
            b=ui.box()
            if wrap:
                b.label(text='Mold making · Pour silicone')
                b.prop(s,'wrap_auto')
                if not s.wrap_auto:b.prop(s,'wrap_inlet')
                b.prop(s,'wrap_bleed')
                b.label(text='Route to inlet first. Vent if needed.' if s.wrap_bleed else 'Route air without adding holes.')
                b.separator()
            b.prop(s,pair.feed_field(s),text='Add casting sprue')
            if pair.has_feed(s):
                b.prop(s,'pair_runner')
                b.prop(s,pair.vents_field(s))
                if pair.has_vents(s):b.prop(s,'pair_vent')
                b.label(text='Close and pour · Sprue toward world +Z')
            else:b.label(text='Fill, then press shut. No casting vents.')
        panel.logo(ui,s)
    if not (valid or c):return
    if not panel.fold(ui,s,'ui_tips','Printing & use'):return
    b=ui.box()
    if (c.get('detached') if c else separate):
        b.label(text='Match A to A and B to B. Align all 3 pins.')
        b.label(text='Clamp both flanges. Test fit and seal.')
        b.label(text='Once cured, unclamp, lift frames, then peel.')
    b.label(text='Fit silicone A pins into B sockets.')
    if (bool(gates) if c else pair.has_feed(s)):b.label(text='Clamp shut and pour from the top.')
    else:b.label(text='Fill the cavities, align keys and press.')
    if wrap:
        if c and c.get('mode')=='CLIP':
            b.label(text='Upright clamp view only. Secure before use.',icon='INFO')
        b.label(text='Pour silicone in matching base-shell pairs.')
        b.label(text='Clamp diagonally. Clear handles, check seams.')
        b.label(text='Trim flush. Return A to A and B to B.')
        if c and c.get('mode') in ('BACKS','CLOSE','FACES'):
            b.label(text='Check soft silicone in the shell view.',icon='INFO')
        if (bool(gates) if c else pair.has_feed(s)):
            b.label(text='Secure upright with the sprue on top.',icon='INFO')
    b.label(text='Check overhangs and supports before printing.')

def details(b,s,c,wrap,separate):
        b.label(text='%s split  ·  Offset %.2f mm'%(c['axis'],c['offset']))
        if c.get('adjusted'):b.label(text='Plane shifted slightly to avoid slivers.',icon='INFO')
        if c.get('detached'):
            from .jaw import required
            b.label(text='Two master bases and two separate frames')
            b.label(text='Stack %.2f · Opening ≥ %g mm'%(c['press_jaw'],required(c['press_jaw'])))
            b.label(text='3 pins · Radial clearance %.2f mm'%c['post_fit'])
            b.label(text='With tabs %.1f × %.1f mm'%tuple(c['print_width']))
            if max(c['print_width'])>260:b.label(text='Over 260 mm. Check print bed.',icon='ERROR')
        elif separate:
            b.label(text='One-piece tray selected. Regenerate.',icon='INFO')
        actual=c['floor']
        keydepth=max(k[3] for k in json.loads(c['keys']))
        b.label(text='Base %.2f / Under sockets %.2f mm'%(actual,actual-keydepth))
        b.label(text='Tray A %.1f  /  Tray B %.1f mL'%tuple(c['ml']))
        b.label(text='Total silicone ≈ %.1f mL'%sum(c['ml']),icon='INFO')
        gates=json.loads(c['gates']);vents=max(0,len(gates)-1)
        opts=pair.settings(c);risk=json.loads(c['risk'])
        if wrap:
            from . import wrap_clip
            wrap_clip.summary(b,c)
            if c.get('audit'):
                audit=json.loads(c['audit'])
                b.label(text='Geometry · %d clear shell ports'%audit['ports'],icon='CHECKMARK')
                if audit.get('min_margin') is not None:
                    b.label(text='Balance margin ≥ %.1f mm when flat'%(int(audit['min_margin']*10)/10))
                    if audit.get('max_reach') is not None:
                        b.label(text='Max distance to support from above')
                        b.label(text='Cavity ≈ %.1f / Full sheet ≈ %.1f mm'%(audit['max_reach'],audit['max_sheet']))
                        if c.get('fin_count') and not c.get('shell_feet'):
                            ref=min(36.,max(10.,float(opts.get('pair_skin',4.5))*4.))
                            if audit['max_reach']>ref:
                                b.label(text='Wide fin spacing. Soft silicone may sag.',icon='ERROR')
                                b.label(text='Use the shell or add more ribs.')
                        goal=c.get('rib_target',0.)
                        if goal:
                            b.label(text='%d layouts · Target %.1f mm'%(len(json.loads(c['rib_report'])),goal))
                            b.prop(s,'wrap_compare',icon='TRIA_DOWN' if s.wrap_compare else 'TRIA_RIGHT',emboss=False)
                            if s.wrap_compare:
                                z=b.box()
                                z.label(text='Rows × cols · Max gap · Total silicone')
                                z.label(text='Estimates only. Recheck the final mesh.')
                                for j,q in enumerate(json.loads(c['rib_report'])):
                                    tag='%d×%d'%(q['rows'],q['cols'])
                                    if q['edge']:tag+='+Ring' if not q['inset'] else '+Ring inset %g'%q['inset']
                                    z.label(text='%s   %.1f mm   %.0f mL'%(tag,q['all_mm'],q['ml']),icon='CHECKMARK' if j==0 else 'BLANK1')
                            if max(audit['max_reach'],audit['max_sheet'])>goal:
                                if c.get('port_clear',0.)>goal:
                                    b.label(text='Inlet clearance ≈ %.1f mm exceeds target'%c['port_clear'],icon='INFO')
                                b.label(text='Over target. Use the matching shell.',icon='ERROR')
                    b.label(text='Geometry and balance only. Sag not modeled.',icon='INFO')
            if c.get('wrap_foot'):
                if c.get('fin_count'):
                    b.label(text=('Shell support · %d arms' if c.get('shell_feet') else 'Silicone back · %d flat fins')%c['fin_count'])
                    b.label(text='Keep the shell on to prevent tipping.' if c.get('shell_feet') else 'Trim sprue and feet flush before use.')
                elif c.get('rib_rows'):
                    b.label(text='Back ribs · %d rows × %d cols%s'%(c['rib_rows'],c['rib_cols'],' + outer ring' if c.get('rib_edge') else ''))
                    if c.get('rib_inset'):b.label(text='Ring inset %.1f mm'%c['rib_inset'])
                    b.label(text='Blue marks tabletop contact.')
                else:b.label(text='Legacy ring. No support outside the ring.')
                b.label(text='Reseat in shell. Check inlet for sag.')
                if not c.get('fin_count'):b.label(text='Trim sprue and vents flush before laying flat.')
            else:b.label(text='No flat support. Use a separate stand.',icon='INFO')
            b.label(text='Silicone inlet Ø %.1f mm · 3 keys'%c['inlet'])
            n=[len(v)-1 for v in json.loads(c['wrap_ports'])]
            b.label(text='Shell vents  A %d  /  B %d'%tuple(n))
            if json.loads(c.get('fin_stats','[]')):
                for name,(paths,depth,threshold) in zip('AB',json.loads(c['fin_stats'])):
                    b.label(text='%s · %d air paths · Max drop %.2f mm'%(name,paths,depth))
                    if depth>threshold:b.label(text=name+' may trap air. Check inlet and split.',icon='ERROR')
                b.label(text='Estimate by pour direction. No flow model.')
            elif not opts.get('wrap_bleed') and max(c['wrap_peaks'])>0:
                b.label(text='Local peaks found. Enable shell vents.',icon='ERROR')
            b.label(text='Excludes silicone left in the inlet.')
            if c.get('print_width'):
                b.label(text='With tabs %.1f × %.1f mm'%tuple(c['print_width']))
                if max(c['print_width'])>260:b.label(text='Over 260 mm. Check print bed.',icon='ERROR')
        if gates:
            b.label(text='Sprue Ø %.1f mm  ·  %d vents'%(2*gates[0][3],vents))
            if opts['pair_vents'] and vents<2:
                b.label(text='Not all vents fit on the parting plane.',icon='ERROR')
        elif not wrap:
            b.label(text='Press without sprue · '+('Fitted outline' if c.get('contour') else ('Three-point alignment' if opts['pair_corners'] else '4 round pins')))
        if c.get('contour'):
            b.label(text='%d perimeter keys · Pin Ø %.2f mm'%(c['press_count'],c['press_diameter']))
            if c['press_diameter']<opts['pair_key']-.001:b.label(text='Pins reduced to clear the cavity.',icon='INFO')
        note=c.get('mark_note','')
        if note:b.label(text=note,icon='ERROR' if 'Logo skipped' in note else 'INFO')
        if risk['risk_pct']>0:
            b.label(text='Likely undercuts · %.2f%% of projection'%risk['risk_pct'],icon='ERROR')
            b.label(text='Check if peeling, cuts or more splits are needed.')
        else:b.label(text='No obvious undercuts found. Test release.',icon='INFO')
        if risk['unknown_pct']>0:b.label(text='Projection incomplete. Check mesh closure.',icon='ERROR')
        if gates and c['air_height']>.1:b.label(text='Peak %.1f mm above the split outline'%c['air_height'],icon='ERROR')
        if gates:b.label(text='Check high points for trapped air before pouring.',icon='INFO')
