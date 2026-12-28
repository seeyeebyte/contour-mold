# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only, on-demand mode advice in the Contour Mold Studio panel.

The panel requests work only while visible. The timer runs on Blender's
main thread after interaction settles. No RNA object or geometry is held
across timer ticks, undo or file changes. Applying a suggestion is explicit.
"""
import time
from . import i18n
import bpy
import numpy as np
from bpy.app.handlers import persistent
from . import get_input, data_arrays, scale_mm, signed_volume
from .recommend import recommend

_NAMES = {'SINGLE': 'Flat Back', 'PAIR': 'Press Mold', 'WRAP': 'Split Shell'}
_AUTO = 230000
_DELAY = .45
_MANUAL = 'Large mesh. Analyze manually'
_cache = {}
_pending = {}
_enabled = False


def _source(ctx):
    if ctx.mode != 'OBJECT' or not ctx.active_object:
        return None
    ob = get_input(ctx)
    if ob and ob.get('wrap_role'):
        ob = next((c.get('wrap_source') for c in ob.users_collection
                   if c.get('wrap_group')), None)
    if ob and ob.type == 'MESH' and ob.data:
        return ob
    return None


def _size(me):
    # Each polygon of n corners gives n-2 triangles. Do not tessellate in draw().
    return max(len(me.loops)-2*len(me.polygons), len(me.vertices)-2)


def _key(ctx, src):
    me = src.data
    s = ctx.scene.cmstudio
    return (src.as_pointer(), me.as_pointer(),
            me.shape_keys.as_pointer() if me.shape_keys else 0,
            ctx.scene.as_pointer(), ctx.view_layer.as_pointer(),
            tuple(x for row in src.matrix_world.to_3x3() for x in row),
            len(me.vertices), len(me.loops), len(me.polygons),
            s.unit, float(ctx.scene.unit_settings.scale_length), float(s.embed))


def _analyze(ctx, src, manual):
    s = ctx.scene.cmstudio
    if not manual and _size(src.data) > _AUTO:
        return None, _MANUAL
    # Read the dependency graph's mesh directly. No copy in bpy.data and
    # no to_mesh() allocation for an unexpectedly heavy modifier stack.
    obj = src.evaluated_get(ctx.evaluated_depsgraph_get())
    me = obj.data
    if not me or not len(me.polygons):
        raise ValueError('Select a 3D mesh with faces')
    n = _size(me)
    if not manual and n > _AUTO:
        return None, _MANUAL
    if n > 4000000:
        raise ValueError('Mesh too large. Decimate a copy first')
    v, f = data_arrays(me)
    # Translation cancels when centering, but rotations, mirrors, scaling,
    # constraints and the user's unit override must match the generator.
    v = v @ np.asarray(obj.matrix_world.to_3x3(), dtype=float).T
    v *= scale_mm(ctx, s, float(np.ptp(v, axis=0).max()))
    size = np.ptp(v, axis=0)
    if size.max() > 400.001 or size.min() < .25:
        raise ValueError('Size out of range. Check units')
    v -= (v.max(0)+v.min(0))*.5
    if signed_volume(v, f) < 0:
        f = f[:, ::-1].copy()
    return recommend(v, f, embed=float(s.embed)), ''


def _measure(ctx, src, key, manual=False):
    try:
        result = _analyze(ctx, src, manual)
    except ValueError as e:
        result = None, str(e)
    except Exception as e:
        # A failed evaluation must not reschedule itself on every redraw.
        print('Contour Mold Studio recommendation:', repr(e))
        result = None, 'Analysis incomplete. Check the model and refresh'
    if len(_cache) >= 10 and key not in _cache:
        del _cache[next(iter(_cache))]
    _cache[key] = result
    return result


def _redraw():
    wm = getattr(bpy.context, 'window_manager', None)
    for win in (wm.windows if wm else ()):
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _request(ctx, key):
    if not _enabled or not ctx.window or bpy.app.background:
        return
    window_id = ctx.window.as_pointer()
    if _pending.get(window_id, (None,))[0] != key:
        _pending[window_id] = key, time.monotonic()+_DELAY
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=_DELAY)


def _tick():
    if not _enabled or not _pending:
        return None
    ctx = bpy.context
    for ptr, (key, due) in list(_pending.items()):
        if time.monotonic() < due:
            continue
        _pending.pop(ptr, None)
        win = next((w for w in ctx.window_manager.windows if w.as_pointer() == ptr), None)
        if not win or key in _cache:
            continue
        if win.screen.is_animation_playing:
            _pending[ptr] = key, time.monotonic()+_DELAY
            continue
        # An object may have been removed, or a different scene/file opened.
        # Re-resolve the live selection instead of keeping an RNA reference.
        try:
            with ctx.temp_override(window=win):
                src = _source(ctx)
                if src and hasattr(ctx.scene, 'cmstudio') and _key(ctx, src) == key:
                    _measure(ctx, src, key)
        except (ReferenceError, RuntimeError, AttributeError):
            pass
        _redraw()
        break
    if _pending:
        return max(.05, min(t for _, t in _pending.values())-time.monotonic())
    return None


@persistent
def _updated(scene, graph):
    from . import trim
    trim.invalidate(graph)
    if not (_cache or _pending):
        return
    # Modifier/shape-key edits can preserve all vertex and polygon counts.
    # Selection and UI-only changes must not invalidate this work.
    changed = {u.id.original.as_pointer() for u in graph.updates
               if u.is_updated_geometry and u.id}
    if not changed:
        return
    dirty = False
    for key in list(_cache):
        if not changed.isdisjoint(key[:3]):
            del _cache[key]
            dirty = True
    for ptr, (key, _) in list(_pending.items()):
        if not changed.isdisjoint(key[:3]):
            _pending[ptr] = key, time.monotonic()+_DELAY
    if dirty:
        _redraw()


@persistent
def _clear(*args):
    from . import trim
    trim.clear()
    _cache.clear()
    _pending.clear()


class CMSTUDIO_OT_recommend(bpy.types.Operator):
    bl_idname = 'cmstudio.recommend'
    bl_label = 'Refresh mold recommendation'
    bl_description = 'Recheck the original using automatic base alignment and a centered split. Keep the current selection'

    def execute(self, ctx):
        src = _source(ctx)
        if not src:
            self.report({'WARNING'}, i18n.tr('Select the master or a generated mold set'))
            return {'CANCELLED'}
        if ctx.window:
            ctx.window.cursor_set('WAIT')
        try:
            key = _key(ctx, src)
            rec, note = _measure(ctx, src, key, True)
        finally:
            if ctx.window:
                ctx.window.cursor_set('DEFAULT')
        _redraw()
        if not rec:
            self.report({'WARNING'}, i18n.tr(note))
            return {'CANCELLED'}
        self.report({'INFO'}, i18n.tr('Recommended · '+_NAMES[rec['mode']]+' · '+rec['reasons'][0]))
        return {'FINISHED'}


class CMSTUDIO_OT_apply_recommendation(bpy.types.Operator):
    bl_idname = 'cmstudio.apply_recommendation'
    bl_label = 'Apply recommendation'
    bl_description = 'Switch to the suggested mode. For two halves, use the suggested axis and zero offset. Keep other settings and wait to generate'
    bl_options = {'UNDO'}

    def execute(self, ctx):
        src = _source(ctx)
        rec = _cache.get(_key(ctx, src), (None,))[0] if src else None
        if not rec:
            self.report({'WARNING'}, i18n.tr('Refresh the recommendation for this master first'))
            return {'CANCELLED'}
        s = ctx.scene.cmstudio
        s.family = rec['mode']
        if rec['mode'] != 'SINGLE':
            s.pair_axis = rec['axis']
            s.pair_shift = 0.
        return {'FINISHED'}


classes = (CMSTUDIO_OT_recommend, CMSTUDIO_OT_apply_recommendation)


def draw(ctx, ui, s):
    src = _source(ctx)
    if not src:
        return
    key = _key(ctx, src)
    state = _cache.get(key)
    box = ui
    row = box.row(align=True)
    if not state:
        if _size(src.data) > _AUTO or bpy.app.background or not ctx.window:
            state = None, _MANUAL if _size(src.data) > _AUTO else 'Analyze this master'
        else:
            _request(ctx, key)
            state = None, 'Analyzing master…'
    rec, note = state
    if not rec:
        row.label(text=note, icon='INFO')
        row.operator('cmstudio.recommend', text='Analyze' if note == _MANUAL else '', icon='FILE_REFRESH')
        return
    mode = rec['mode']
    title = 'Suggested · '+_NAMES[mode]
    if mode != 'SINGLE':
        title += '  '+rec['axis']+' axis'
    row.prop(s,'ui_advice',text=title,icon='TRIA_DOWN' if s.ui_advice else 'TRIA_RIGHT',emboss=False)
    row.operator('cmstudio.recommend', text='', icon='FILE_REFRESH')
    if not s.ui_advice:
        if s.family=='SINGLE' and rec['contacts']>1 and not s.relief_mode:
            ui.label(text='Multiple contacts may trap a one-piece mold',icon='ERROR')
        return
    body = box.box().column(align=True)
    if mode != s.family:
        body.label(text='Current mode · '+_NAMES[s.family],icon='CHECKMARK')
        body.label(text='Keep this mode and click Generate below')
    for reason in rec['reasons']:
        body.label(text=reason)
    if mode == 'SINGLE' and (s.up != 'AUTO' or s.relief_mode):
        body.label(text='Estimate uses auto alignment, ignoring manual settings')
    if mode != s.family or (mode != 'SINGLE' and
                             (s.pair_axis != rec['axis'] or abs(s.pair_shift) > 1.e-6)):
        if s.family=='SINGLE' and rec['contacts']>1 and not s.relief_mode:
            body.label(text='Silicone may flow through gaps and trap the master',icon='ERROR')
        body.operator('cmstudio.apply_recommendation',text=('Switch to · '+_NAMES[mode] if mode != s.family else 'Use suggested split axis'),icon='ARROW_LEFTRIGHT')


def _hooks():
    h = bpy.app.handlers
    return ((h.depsgraph_update_post, _updated), (h.load_post, _clear),
            (h.undo_post, _clear), (h.redo_post, _clear))


def register():
    global _enabled
    _enabled = True
    for hooks, fn in _hooks():
        if fn not in hooks:
            hooks.append(fn)


def unregister():
    global _enabled
    _enabled = False
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    for hooks, fn in _hooks():
        if fn in hooks:
            hooks.remove(fn)
    _clear()
