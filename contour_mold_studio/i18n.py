# SPDX-License-Identifier: GPL-3.0-or-later
"""Localize the presentation layer only. Geometry, enum IDs and stored results
keep their original values and can be shared between different UI languages.
"""
from functools import lru_cache
import re

import bpy

from .messages import LANGUAGES, MESSAGES

_CONTEXT = __package__
_LOCALES = {key.split('_')[0]: key for key in LANGUAGES}


def resolve(locale):
    """Map Blender locale IDs (also regional and older aliases) to columns."""
    code = (locale or '').split('.')[0].split('@')[0].replace('-', '_').lower()
    lang, *parts = code.split('_')
    if lang == 'zh':
        return 'zh_HANT' if set(parts) & {'hant', 'tw', 'hk', 'mo'} else 'zh_HANS'
    return _LOCALES.get(lang, 'en_US')


def current():
    view = bpy.context.preferences.view
    if not view.use_translate_interface:
        return 'en_US'
    return resolve(bpy.app.translations.locale if view.language == 'DEFAULT' else view.language)


# Reports and measurements may already be formatted, including results read
# from a saved file. Match the complete template and keep the formatted values.
_TOKEN = re.compile(r'%(?:%|[+-]?\d*(?:\.\d+)?[dfgs])')
_NUMBER = r'([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)'


def _pattern(msg):
    pieces, start = [], 0
    for m in _TOKEN.finditer(msg):
        pieces.append(re.escape(msg[start:m.start()]))
        pieces.append({'%': '%', 's': '(.*?)'}.get(m[0][-1], _NUMBER))
        start = m.end()
    pieces.append(re.escape(msg[start:]))
    return re.compile(''.join(pieces))


_FORMATS = [(_pattern(key), row) for key, row in MESSAGES.items() if _TOKEN.search(key)]
_PREFIX = sorted((k for k in MESSAGES if k.endswith(' ') and '%' not in k), key=len, reverse=True)
_SUFFIX = sorted((k for k in MESSAGES if k.startswith((' ', '. ', '· '))), key=len, reverse=True)


@lru_cache(maxsize=2048)
def _render(text, column):
    if not text or len(text) > 1024:
        return text
    if text in MESSAGES:
        return MESSAGES[text][column]
    for pattern, row in _FORMATS:
        match = pattern.fullmatch(text)
        if match:
            values = iter(match.groups())

            def substitute(token):
                if token[0] == '%%':
                    return '%'
                value = next(values)
                return _render(value, column) if token[0].endswith('s') else value

            return _TOKEN.sub(substitute, row[column])
    # Preserve custom lettering verbatim, even when a logo reads "Base".
    if ' engraved at ' in text and ' engraved at ' in MESSAGES:
        label, _, size = text.rpartition(' engraved at ')
        return label + MESSAGES[' engraved at '][column] + _render(size, column)
    if text.startswith(('A side ', 'B side ')) and ' side' in MESSAGES:
        return text[0] + MESSAGES[' side'][column] + ' ' + _render(text[7:], column)
    if '+Ring' in text and not text.startswith('+Ring'):
        dims, _, rest = text.partition('+Ring')
        return dims + _render('+Ring' + rest, column)
    for key in _PREFIX:
        if text.startswith(key):
            return MESSAGES[key][column] + _render(text[len(key):], column)
    for key in _SUFFIX:
        if text.endswith(key):
            prefix = text[:-len(key)]
            if key.startswith('· ') and prefix.endswith(' '):
                return _render(prefix[:-1], column) + ' ' + MESSAGES[key][column]
            return _render(prefix, column) + MESSAGES[key][column]
    if 'Clip %d · ' in MESSAGES and (clip := re.fullmatch(r'Clip (\d+) · (.+)', text)):
        return MESSAGES['Clip %d · '][column] % int(clip[1]) + _render(clip[2], column)
    for sep in ('  ·  Selected ', ' mm, depth ', ' · ', '  '):
        if sep in text:
            joiner = MESSAGES[sep][column] if sep in MESSAGES else sep
            return joiner.join(_render(part, column) for part in text.split(sep))
    return text


def tr(text, locale=None):
    language = current() if locale is None else resolve(locale)
    if not text or language == 'en_US':
        return text
    return _render(text, LANGUAGES.index(language))


class Layout:
    """Translate custom captions at draw time, including generated messages.
    Blender handles the actual RNA controls, enum choices and tooltips.
    """
    def __init__(self, layout):
        object.__setattr__(self, '_ui', layout)

    def __setattr__(self, name, value):
        setattr(self._ui, name, value)

    def __getattr__(self, name):
        return getattr(self._ui, name)

    def row(self, **kwargs):
        return Layout(self._ui.row(**kwargs))

    def column(self, **kwargs):
        return Layout(self._ui.column(**kwargs))

    def box(self):
        return Layout(self._ui.box())

    def split(self, **kwargs):
        return Layout(self._ui.split(**kwargs))

    def grid_flow(self, **kwargs):
        return Layout(self._ui.grid_flow(**kwargs))

    def label(self, *, text='', translate=True, **kwargs):
        return self._ui.label(text=tr(text) if translate else text, translate=False, **kwargs)

    def operator(self, operator, **kwargs):
        if 'text' in kwargs:
            kwargs.update(text=tr(kwargs['text']), translate=False)
        return self._ui.operator(operator, **kwargs)

    def prop(self, data, prop, **kwargs):
        if 'text' in kwargs:
            kwargs.update(text=tr(kwargs['text']), text_ctxt=_CONTEXT)
        return self._ui.prop(data, prop, **kwargs)


def register(classes):
    # Scope names to this extension. Tooltip lookup in Blender uses the
    # default context, so only add actual descriptions there.
    captions, tips = set(), set()
    for cls in classes:
        if issubclass(cls, (bpy.types.Operator, bpy.types.Panel)):
            cls.bl_translation_context = _CONTEXT
            captions.add(cls.bl_label)
            tips.add(getattr(cls, 'bl_description', ''))
        for field in getattr(cls, '__annotations__', {}).values():
            kw = getattr(field, 'keywords', None)
            if not kw or 'name' not in kw:
                continue
            kw['translation_context'] = _CONTEXT
            captions.add(kw['name'])
            tips.add(kw.get('description', ''))
            for item in kw.get('items', ()):
                if item:
                    captions.add(item[1])
                    tips.add(item[2])
    table = {}
    for locale in LANGUAGES:
        entries = {}
        for context, sources in ((_CONTEXT, captions | tips), ('*', tips)):
            for source in sources:
                translated = tr(source, locale)
                if translated != source:
                    entries[context, source] = translated
        table[locale] = entries
        # Blender may prefer a generic zh entry over zh_HANT.
        if not locale.startswith("zh_"):
            table.setdefault(locale.split("_")[0], entries)
    # With Automatic selected, the OS can report a region instead of a script.
    for locale in ('zh_CN', 'zh_SG', 'zh_TW', 'zh_HK', 'zh_MO'):
        table[locale] = table[resolve(locale)]
    bpy.app.translations.register(_CONTEXT, table)


def unregister():
    bpy.app.translations.unregister(_CONTEXT)
    _render.cache_clear()
