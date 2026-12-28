# SPDX-License-Identifier: GPL-3.0-or-later
"""Test both release ZIPs together, without installing them in user preferences.

From the repository root, run in a fresh Blender process:
    blender --background --factory-startup --python-exit-code 1 --python tests/i18n.py
"""

from contextlib import ExitStack
import importlib
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import tomllib
from zipfile import ZipFile

import bpy

DIST = Path(__file__).resolve().parents[1] / "dist"
RELEASES = (
    ("Contour-Mold-0.2.0.zip", "contour_mold", "0.2.0", "cm31"),
    ("Contour-Mold-Studio-3.5.0.zip", "contour_mold_studio", "3.5.0", "cmstudio"),
)
UNITS = {
    "zh_HANS": "单位", "zh_HANT": "單位", "ja_JP": "単位", "ko_KR": "단위",
    "fr_FR": "Unités", "de_DE": "Einheiten", "es": "Unidades",
}
FORMAT = re.compile(r"%(?:%|[+-]?\d*(?:\.\d+)?[dfgs])")


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def load_release(folder, filename, package, version):
    target = folder / package
    with ZipFile(DIST / filename) as archive:
        manifest = tomllib.loads(archive.read("blender_manifest.toml").decode())
        check((manifest["id"], manifest["version"]) == (package, version), f"Wrong release in {filename}")
        archive.extractall(target)
    modules = [importlib.import_module(package + suffix) for suffix in ("", ".i18n", ".messages")]
    for module in modules:
        check(Path(module.__file__).resolve().is_relative_to(target.resolve()), f"Not testing ZIP: {module}")
    return modules


def check_catalog(i18n, messages, studio):
    check(tuple(messages.LANGUAGES) == tuple(UNITS), "Wrong translation columns")
    for locale in ("en_US", "xx_YY"):
        check(i18n.resolve(locale) == "en_US" and i18n.tr("Units", locale) == "Units",
              f"English fallback failed for {locale}")
    for source, row in messages.MESSAGES.items():
        check(len(row) == len(UNITS), f"Missing translations for {source!r}")
        for locale, text in zip(UNITS, row):
            check(text.strip() and FORMAT.findall(text) == FORMAT.findall(source),
                  f"Empty translation or changed placeholders in {locale}: {source!r} -> {text!r}")
            check(i18n.tr(source, locale) == text, f"Wrong lookup for {locale}: {source!r}")

    examples = [("%d sections  ·  ~%.1f mL silicone  ·  Vents %d", (4, 125.6, 2))]
    if studio:
        examples.extend([
            ("%s clips · %d/%d fit · %d widened", ("19 mm", 3, 4, 1)),
            ("Largest opening covers %.1f%% of footprint", (72.5,)),
            ("Split offset %+.2f mm", (1.25,)),
        ])
    for locale, units in UNITS.items():
        check(i18n.resolve(locale) == locale and i18n.tr("Units", locale) == units,
              f"Incorrect language or Units label for {locale}")
        custom = "My 42 mm mold · A/B"
        check(i18n.tr(custom, locale) == custom, f"User text changed for {locale}")
        for template, values in examples:
            expected = i18n.tr(template, locale) % values
            rendered = template % values
            check(expected != rendered and i18n.tr(rendered, locale) == expected,
                  f"Formatted lookup failed for {locale}: {rendered!r}")


def check_enums(attribute):
    settings = getattr(bpy.context.scene, attribute)
    expected = {"unit": ("AUTO", "MM", "SCENE"), "mark_source": ("TEXT", "OBJECT")}
    if attribute == "cmstudio":
        expected.update(family=("SINGLE", "PAIR", "WRAP"), pair_axis=("X", "Y"))
    for name, identifiers in expected.items():
        items = settings.bl_rna.properties[name].enum_items
        check(tuple(item.identifier for item in items) == identifiers, f"Changed enum: {attribute}.{name}")


def main():
    if not bpy.app.background:
        raise RuntimeError("Start a fresh background Blender process for tests.")
    sys.dont_write_bytecode = True
    with TemporaryDirectory(prefix="contour-mold-i18n-") as tmp:
        sys.path.insert(0, tmp)
        try:
            releases = [(load_release(Path(tmp), name, package, version), attr)
                        for name, package, version, attr in RELEASES]
            for order in (releases, releases[::-1]):
                with ExitStack() as stack:
                    for (addon, _, _), attr in order:
                        addon.register()
                        stack.callback(addon.unregister)
                        stack.callback(check_enums, attr)
                    for (_, i18n, messages), attr in order:
                        check_catalog(i18n, messages, attr == "cmstudio")
                        check_enums(attr)
                for _, attr in releases:
                    check(not hasattr(bpy.types.Scene, attr), f"Scene.{attr} still registered")
        finally:
            sys.path.remove(tmp)
    print(f"Both translation catalogs passed on Blender {bpy.app.version_string}")


if __name__ == "__main__":
    main()
