# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoke-test the Studio release ZIP alongside the Basic add-on.

From the repository root, run in a fresh Blender process:
    blender --background --factory-startup --python-exit-code 1 --python tests/studio.py

The tests use generated meshes, a temporary installation and temporary STL
exports. No extension is installed in Blender's user preferences.
"""

import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import tomllib
from zipfile import ZipFile

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "dist" / "Contour-Mold-Studio-3.4.9.zip"


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def check_export(studio, path, expected):
    """Check binary STL topology, scale and print orientation, including clips."""
    facet = np.dtype([("normal", "<f4", 3), ("xyz", "<f4", (3, 3)), ("tag", "<u2")])
    with ZipFile(path) as archive:
        names = archive.namelist()
        check(len(names) == len(set(names)) == expected, f"Wrong number of parts in {path.name}")
        check(archive.testzip() is None, f"Bad ZIP checksum in {path.name}")
        for name in names:
            check(name.lower().endswith(".stl"), f"Unexpected export {name}")
            data = archive.read(name)
            count = int.from_bytes(data[80:84], "little")
            check(count > 0 and len(data) == 84 + count * facet.itemsize, f"Bad STL size: {name}")
            xyz = np.frombuffer(data, dtype=facet, offset=84)["xyz"]
            v, indices = np.unique(xyz.reshape(-1, 3), axis=0, return_inverse=True)
            v, f = v.astype(float), indices.reshape(-1, 3)
            check(np.isfinite(v).all() and abs(v[:, 2].min()) < 1e-5, f"Invalid bed placement: {name}")
            check(1 < np.ptp(v, axis=0).max() < 150, f"Unexpected units: {name}")
            studio.check_solid(v, f, name)
            check(studio.signed_volume(v, f) > 0, f"Inverted mesh: {name}")


def generate(studio, folder, family):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = bpy.context
    ctx.scene.unit_settings.system = "METRIC"
    ctx.scene.unit_settings.scale_length = 0.001
    ctx.scene.unit_settings.length_unit = "MILLIMETERS"
    s = ctx.scene.cmstudio
    check(not s.use_mark and not s.mark_text, "New models must have no default logo")
    check({i.identifier for i in s.bl_rna.properties["mark_source"].enum_items} == {"TEXT", "OBJECT"},
          "Only user-supplied logos are supported")
    check(np.allclose([s.wall, s.base, s.step], [2.4, 2.2, 2.0]), "Unexpected wall or base defaults")
    check(not hasattr(s, "index_seal"), "Retired groove option still present")
    check(not ctx.scene.cm31.use_mark, "Basic defaults changed")
    s.unit, s.family = "MM", family
    if family == "SINGLE":
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=16, depth=3)
    else:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=14)
    obj = ctx.active_object
    old_v, old_f = studio.data_arrays(obj.data)
    transform = np.array(obj.matrix_world)
    path = folder / (family + ".zip")

    if family == "SINGLE":
        check(bpy.ops.cmstudio.build() == {"FINISHED"}, "Flat Back generation failed")
        group = studio.active_set(ctx)
        check(group["lip_height"] > 0 and not group.get("logo_meta"), "Missing dam or unexpected logo")
        check(0 < group["ml"] < 100 and np.isclose(group["levels"][-1], group["ml"]),
              "Fill table does not match silicone volume")
        expected = 1 + group["count"] + int(bool(group.get("spring_test")))
        check(bpy.ops.cmstudio.export_zip(filepath=str(path)) == {"FINISHED"}, "Flat Back export failed")
    else:
        s.pair_axis = "X"
        check(bpy.ops.cmstudio.pair_build() == {"FINISHED"}, f"{family} generation failed")
        group = studio.pair.active(ctx)
        check(bool(group.get("wrapped")) == (family == "WRAP"), "Incorrect shell mode")
        check(bool(group.get("detached")) == (family == "PAIR"), "Unexpected frame layout")
        check(not json.loads(group["gates"]), "Unexpected casting sprue")
        check(np.isclose(sum(group["halves"]), studio.signed_volume(old_v, old_f), rtol=1e-5),
              "Split changed the volume of the master")
        for i, silicone in enumerate(studio.pair.pieces(group)[2:4]):
            ml = studio.signed_volume(*studio.data_arrays(silicone.data)) / 1000
            check(ml > 0 and np.isclose(ml, group["ml"][i], rtol=2e-5), "Silicone volume mismatch")
        expected = 4
        check(bpy.ops.cmstudio.pair_export(filepath=str(path)) == {"FINISHED"}, f"{family} export failed")

    check_export(studio, path, expected)
    v, f = studio.data_arrays(obj.data)
    check(np.array_equal(v, old_v) and np.array_equal(f, old_f)
          and np.array_equal(transform, np.asarray(obj.matrix_world)), "Master was modified")
    print(f"PASS {family} ({expected} printable parts)", flush=True)


def main():
    if not bpy.app.background:
        raise RuntimeError("Start a fresh background Blender process for tests.")
    sys.dont_write_bytecode = True
    with TemporaryDirectory(prefix="contour-mold-test-") as tmp:
        folder = Path(tmp)
        with ZipFile(ARCHIVE) as archive:
            manifest = tomllib.loads(archive.read("blender_manifest.toml").decode())
            check(manifest["id"] == "contour_mold_studio" and manifest["version"] == "3.4.9",
                  "Wrong Studio release")
            check(not any(Path(n).name == "marks.npz" for n in archive.namelist()), "Bundled logo asset")
            archive.extractall(folder / manifest["id"])
        sys.path[:0] = [str(folder), str(ROOT)]
        try:
            basic = importlib.import_module("contour_mold")
            studio = importlib.import_module(manifest["id"])
            check(Path(studio.__file__).resolve().is_relative_to(folder.resolve()), "Not testing the ZIP")
            basic.register()
            try:
                studio.register()
                try:
                    for family in ("SINGLE", "PAIR", "WRAP"):
                        generate(studio, folder, family)
                finally:
                    studio.unregister()
                check(hasattr(bpy.types.Scene, "cm31") and not hasattr(bpy.types.Scene, "cmstudio"),
                      "Unregistering Studio interfered with Basic")
            finally:
                basic.unregister()
        finally:
            del sys.path[:2]
    print(f"Studio smoke tests passed on Blender {bpy.app.version_string}")


if __name__ == "__main__":
    main()
