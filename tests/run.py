# SPDX-License-Identifier: GPL-3.0-or-later
"""Run the source checkout in a fresh background Blender process."""

import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

import bpy
import numpy as np

if not bpy.app.background:
    raise RuntimeError("Run these tests with blender --background in a new process.")

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT), str(TESTS)]

import contour_mold as mold
from oddmodels import shapes


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def check_export(folder, group, parts):
    """Re-index binary STL triangles and verify each exported solid."""
    path = folder / "parts.zip"
    mold.write_stls(group, str(path))
    facet = np.dtype([("normal", "<f4", 3), ("xyz", "<f4", (3, 3)), ("flags", "<u2")])
    with ZipFile(path) as archive:
        names = archive.namelist()
        check(archive.testzip() is None, "Invalid ZIP checksum")
        check(len(names) == len(set(names)) == len(parts) - 1, "Unexpected print part count")
        for name, obj in zip(names, parts[:-1]):
            check(name.lower().endswith(".stl"), f"{name} is not an STL file")
            data = archive.read(name)
            count = struct.unpack_from("<I", data, 80)[0]
            check(count > 0 and len(data) == 84 + count * facet.itemsize, f"Invalid STL length for {name}")
            records = np.frombuffer(data, dtype=facet, offset=84)
            vertices, indices = np.unique(records["xyz"].reshape(-1, 3), axis=0, return_inverse=True)
            vertices = vertices.astype(float)
            faces = indices.reshape(-1, 3)
            check(np.isfinite(vertices).all(), f"Non-finite coordinates in {name}")
            check(abs(vertices[:, 2].min()) < 1e-5, f"{name} does not rest on the print bed")
            mold.check_solid(vertices, faces, name)
            source_v, source_f = mold.data_arrays(obj.data)
            check(len(vertices) == len(source_v), f"Vertex count changed in {name}")
            check(len(faces) == len(source_f), f"Triangle count changed in {name}")
            actual = mold.signed_volume(vertices, faces)
            expected = mold.signed_volume(source_v, source_f)
            check(abs(actual - expected) < 0.03, f"Volume changed in {name}")


def run(name, vertices, faces):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = bpy.context
    scene = ctx.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 0.001
    scene.unit_settings.length_unit = "MILLIMETERS"
    settings = scene.cm31
    check(not settings.use_mark, "A fresh install must leave engraving off")
    obj = bpy.data.objects.new(name, mold.from_arrays("Master", vertices, faces))
    scene.collection.objects.link(obj)
    obj.select_set(True)
    ctx.view_layer.objects.active = obj
    ctx.view_layer.update()
    before_v, before_f = mold.data_arrays(obj.data)
    group = mold.build(ctx, settings, obj)
    parts = mold.piece_list(group)
    check(group["count"] in (2, 3, 4), "Invalid section count")
    check(len(parts) == group["count"] + 2, "Missing base, shell or silicone preview")
    check(group["port_count"] >= 1, "Missing inlet")
    check("lift" in group and "peel" in group, "Missing shell or master release guidance")
    if group["lift"] and settings.auto_feed:
        inlet = 2.0 * json.loads(group["ports"])[0][2]
        check(abs(group["throat"] - inlet) < 0.001, "Automatic lift left a flared inlet")
    check(group.get("feet") is not None, "Missing support feet")
    check(not group.get("logo_meta"), "Unexpected engraving")
    for part in parts:
        v, f = mold.data_arrays(part.data)
        mold.check_solid(v, f, part.name)
        check(mold.connected(part.data), f"Disconnected geometry in {part.name}")

    levels = np.asarray(group["levels"][:])
    check(len(levels) == 101 and np.isfinite(levels).all(), "Invalid fill table")
    check(np.all(np.diff(levels) >= -0.00005), "Volume decreased as fill height increased")
    check(group["ml"] > 0 and abs(levels[-1] - group["ml"]) < 0.005, "Full volume mismatch")
    for mode in ("CUT", "OPEN", "POUR", "STAND", "GEL", "CLOSE"):
        mold.set_view(ctx, group, mode, zoom=False)
        check(mold.active_set(ctx) == group and group["mode"] == mode, f"Could not display {mode}")
        if mode == "STAND":
            mesh, _ = mold.data_arrays(parts[-1].data)
            matrix = np.asarray(parts[-1].matrix_world)
            height = mesh @ matrix[2, :3] + matrix[2, 3]
            check(abs(height.min()) < 2e-4, "Silicone feet do not meet the ground plane")

    with TemporaryDirectory(prefix="contour-test-") as folder:
        check_export(Path(folder), group, parts)
    after_v, after_f = mold.data_arrays(obj.data)
    check(np.array_equal(before_v, after_v) and np.array_equal(before_f, after_f), "Master changed")
    removal = "lift" if group["lift"] else "outward"
    return group["count"], group["ml"], removal, bool(group["peel"])


def main():
    requested = set(sys.argv[sys.argv.index("--") + 1:]) if "--" in sys.argv else set()
    cases = list(shapes())
    unknown = requested.difference(name for name, _, _ in cases)
    if unknown:
        raise ValueError(f"Unknown test case(s) {sorted(unknown)}")
    passed = 0
    mold.register()
    try:
        for name, vertices, faces in cases:
            if requested and name not in requested:
                continue
            started = monotonic()
            print(f"RUN {name}", flush=True)
            count, ml, removal, undercut = run(name, vertices, faces)
            print(f"PASS {name}  {count} sections  {ml:.2f} mL  {removal}  "
                  f"undercut={undercut}  {monotonic() - started:.1f}s", flush=True)
            passed += 1
    finally:
        mold.unregister()
    check(passed > 0, "No cases ran")
    print(f"PASS {passed} case(s)", flush=True)


if __name__ == "__main__":
    main()
