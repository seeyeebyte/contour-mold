# SPDX-License-Identifier: GPL-3.0-or-later
"""Build both Contour Mold add-on ZIPs with the Python standard library."""
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent


def build(folder, prefix):
    source = ROOT / folder
    manifest = source / "blender_manifest.toml"
    version = re.search(
        r'^version\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"',
        manifest.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    if version is None:
        raise ValueError("Expected a numeric major.minor.patch version in the manifest")
    # Ship only the runtime modules, extension manifest and license.
    modules = sorted(p for p in source.glob("*.py") if not p.name.startswith("."))
    if source / "__init__.py" not in modules:
        raise FileNotFoundError(f"Missing {folder}/__init__.py")
    files = [manifest, ROOT / "LICENSE", *modules]
    for path in files:
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Expected a regular file for {path.name}")
        if path.suffix == ".py":
            compile(path.read_bytes(), path.name, "exec")

    target = ROOT / "dist" / f"{prefix}-{version.group(1)}.zip"
    target.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temporary:
        archive = Path(temporary) / target.name
        with ZipFile(archive, "w") as writer:
            for path in files:
                # Fixed timestamps and permissions keep repeat builds consistent.
                info = ZipInfo(path.name)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                writer.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED)
        with ZipFile(archive) as reader:
            if reader.testzip() is not None or reader.namelist() != [p.name for p in files]:
                raise RuntimeError("Archive verification failed")
        archive.replace(target)
    print(f"Built {target.relative_to(ROOT)}")


if __name__ == "__main__":
    build("contour_mold", "Contour-Mold")
    build("contour_mold_studio", "Contour-Mold-Studio")
