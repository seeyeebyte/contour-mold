# Contour Mold

**Two free, open-source add-ons for Blender 5.0+** · [简体中文](README.zh-CN.md)

[**Download Studio**](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/dist/Contour-Mold-Studio-3.5.0.zip) · [**Download Basic**](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/dist/Contour-Mold-0.2.0.zip) · [Watch the Basic demo](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/docs/Contour-Mold.mp4)

I can spend an afternoon getting one fold of a bow just right. I’d happily skip drawing the mold box all over again every time I change the shape. So I used Codex to build a Blender tool that fits the shell around the model and estimates how much silicone I’ll need.

## Which ZIP should I get?

| Edition | Pick this for | Sidebar tab |
| --- | --- | --- |
| [Basic 0.2.0](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/dist/Contour-Mold-0.2.0.zip) | A flat-backed piece like the bow. Adjust the silicone gap, inspect the fit and export a split shell. | Contour Mold |
| [Studio 3.5.0](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/dist/Contour-Mold-Studio-3.5.0.zip) | Flat backs plus two-part molds, hollow masters and clip clearance checks. | Contour Mold Studio |

Both downloads are free and work offline. Each ZIP works on its own. Both let you add your own text or artwork.

## Language

Both editions follow Blender’s interface language. English, Simplified Chinese, Traditional Chinese, Japanese, Korean, French, German and Spanish are built in. Other languages fall back to English. Choose a language under **Edit → Preferences → Interface → Translation** and enable **Interface**. Enable **Tooltips** for localized hover help.

You can switch languages without regenerating a mold. Sidebar tabs keep the product name. Existing object names, custom lettering and export filenames stay unchanged.

## Install

1. Choose a ZIP above and leave it zipped. GitHub’s green **Code** menu downloads the entire source tree.
2. In Blender, open **Edit → Preferences → Get Extensions**. Open the top-right menu and choose **Install from Disk**. Select the add-on ZIP. If the tab is missing, enable it under **Preferences → Add-ons**.
3. Select a single closed mesh in Object Mode, hover over the 3D Viewport and press **N**. Open the tab for your edition and check the size in millimeters. The longest dimension can be up to 400 mm.

## Studio guide

Pick a mode and click **Generate**. The suggested mode is optional. Click **Switch to** to use the suggested mode.

| Mode | How it works |
| --- | --- |
| **Flat Back** | Set the silicone gap and shell thickness. The master prints with its base. The shell splits away after curing. For a slightly uneven bottom, preview a shallow trim first. Larger masters can be hollowed from underneath. |
| **Press Mold** | Each half of the master prints with its base. Fit and clamp the separate rims, pour silicone into each side and let it cure. The resulting silicone halves have matching alignment keys. By default, fill the cavities before pressing them together. Turn on **Add casting sprue** if you need a fill channel. This combines each rim and base into one printable tray. |
| **Split Shell** | Print two master bases and two fitted rigid shells. Make each silicone half separately. Reuse the shells to support the thin silicone halves during casting. |

- **Check the fit.** Inspect the parting plane, undercuts, air paths and clip reach. Enter your actual clip dimensions if needed. Flat Back starts with a 2.4 mm shell, a 2.2 mm base edge and a 2.0 mm step. The beveled seat and raised lip help contain silicone. Dry-fit and test for leaks before a full pour.
- **Mark the silicone.** Open **Logo**, enable **Add a logo to the silicone** and enter text or choose a flat design. Text can follow the rim. Check the preview for placement and readability.
- **Export.** Select a generated part and export the printable STLs as a ZIP. The silicone preview stays in Blender. Check the print size and the contact surfaces in your slicer.

Geometry and volume estimates cannot predict clamping force, trapped air or whether a part will release cleanly. These builds have been checked digitally. Start with a small print and test pour.

## Basic guide

[![Watch the Basic demo in Blender](docs/preview.jpg)](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/docs/Contour-Mold.mp4)

### Try it on a model

1. **Select one closed mesh with a flat back** in Object Mode. Check the dimensions in millimeters and the front direction.

   For a rounded or open back, face the detail up and enable **Flat-Back Relief**. Auto projects from world +Z onto a new solid, preserving the original. Check small holes and side details, since the projection fills undercuts and keeps only the visible front.

2. Set **Silicone gap** for the distance from the master to the inner wall. **Shell thickness** controls the printed wall. Leave **Auto split and tab placement** on for your first try. You can also choose 2, 3 or 4 sections and adjust the seam angles.
3. Click **Generate Mold Box**. Use **Gap** and **Open** to inspect the clearance, seams, clamp access, inlet and vents. **Pour** shows estimated silicone volume at different fill levels. **Flip & Stand** shows how the mold will rest on its feet.
4. Change settings and click **Generate New Set** to compare versions. Your master and earlier sets stay in the scene.
5. Select any part in the set you want and export the STLs as a ZIP. You’ll get one file for the base with the master and one per shell section. The silicone preview stays in Blender. Check the dimensions in your slicer.

### Add your own logo

Enable **Engrave logo on base** before generating. Choose **Custom Text** or **Object**. For an object, use a filled curve, text object or planar mesh with closed outlines in its local XY plane. The design should read normally from above. Keep the master active.

The add-on mirrors the design and cuts it into the top of the base so the silicone gets a raised, readable mark. Check **Base** and **Check Logo on Silicone** before printing. If there’s too little room, the add-on skips the mark. Leave mirroring off in the slicer.

### Check the fit and removal path

Dry-fit the parts and check that you can clamp the seams and base. Keep vents clear during pouring. With **Cast cross-shaped feet** enabled, fill to the rim and level the surface. The silicone in those channels becomes the feet when you flip the mold over.

Automatic splitting suggests how to remove the rigid shell after curing.

- **Pull the sections outwards** when there’s a clear path to the sides.
- **Lift the shell first, then separate** if a sideways pull could catch. Clearing space below overhangs can use extra silicone. Shallow reliefs no taller than the silicone gap also use lift-off. Automatic inlet placement removes the flare in this mode. If you set a flare manually, check whether the cured sprue needs trimming before lifting.

Check the master separately. Undercuts can hold the silicone around it after the shell comes off. Plan where you can peel back the silicone or make a release cut. Removal hints are estimates. The preview cannot predict trapped air, leakage or flexing.

## Build and test from source

Run the following with Python 3 from the repository root. The build uses the standard library and writes both extension ZIPs to `dist/`.

```sh
python3 build.py
```

Run the tests in a fresh Blender background process. If needed, replace `blender` with the path to the executable.

```sh
blender --background --factory-startup --python-exit-code 1 --python tests/run.py
blender --background --factory-startup --python-exit-code 1 --python tests/studio.py
blender --background --factory-startup --python-exit-code 1 --python tests/i18n.py
```

The Basic suite checks eight generated meshes and reads back the exported STLs. Append `-- TinyFloret` to the first test command for one quick case. The Studio smoke test loads both packages, builds all three modes and checks 12 exported STLs. The language suite checks both ZIPs, formatted values, English fallback and registration order. The checks have run with Blender’s Python module (`bpy 5.3.1`).

## License

[GNU GPL version 3 or later](LICENSE) (`GPL-3.0-or-later`). You can use, study, modify and redistribute the add-on under those terms.
