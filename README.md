# Contour Mold

**Free, open-source mold box add-on for Blender 5.0+ · 0.1.0 beta** · [简体中文](README.zh-CN.md)

Every time I made a silicone mold, I’d end up back in Blender drawing a shell around the model by hand. I’d adjust the gap to save silicone, move the seams, then move the clamp tabs again so I could actually get a clip on them.

I figured other mold makers were doing the same thing, so I built Contour Mold with Codex. Select a flat-backed master and it generates a printable base and a split shell that follows the shape all the way up.

**[Download the Blender add-on](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/dist/Contour-Mold-0.1.0.zip)** · [Watch the demo](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/docs/Contour-Mold.mp4)

[![Watch the Contour Mold demo in Blender](docs/preview.jpg)](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/docs/Contour-Mold.mp4)

**Beta status.** I tested the geometry and STL exports on eight generated models using Blender’s Python module (`bpy 5.3.1`). I haven’t verified physical prints or silicone pours with this version yet. Start with a small test piece.

## Install

1. Download [Contour-Mold-0.1.0.zip](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/dist/Contour-Mold-0.1.0.zip) and leave it zipped. GitHub’s **Code → Download ZIP** gives you the whole source tree.
2. In Blender, go to **Edit → Preferences → Get Extensions**. Open the top-right menu, choose **Install from Disk** and select the add-on ZIP.
3. In the 3D Viewport, press **N** and open the **Contour Mold** tab. If it’s missing, check **Preferences → Add-ons** and enable Contour Mold.

The add-on runs locally with Blender’s bundled tools.

## Try it on a model

1. **Select one closed mesh with a flat back** in Object Mode. Check the dimensions in millimeters and the front direction.

   For a rounded or open back, face the detail up and enable **Flat-Back Relief**. Auto projects from world +Z onto a new solid, preserving the original. Check small holes and side details, since the projection fills undercuts and keeps only the visible front.

2. Set **Silicone gap** for the distance from the master to the inner wall. **Shell thickness** controls the printed wall. Leave **Auto split and tab placement** on for your first try. You can also choose 2, 3 or 4 sections and adjust the seam angles.
3. Click **Generate Mold Box**. Use **Gap** and **Open** to inspect the clearance, seams, clamp access, inlet and vents. **Pour** shows estimated silicone volume at different fill levels. **Flip & Stand** shows how the mold will rest on its feet.
4. Change settings and click **Generate New Set** to compare versions. Your master and earlier sets stay in the scene.
5. Select any part in the set you want and export the STLs as a ZIP. You’ll get one file for the base with the master and one per shell section. The silicone preview stays in Blender. Check the dimensions in your slicer.

## Add your own logo

Enable **Engrave logo on base** before generating. Choose **Custom Text** or **Object**. For an object, use a filled curve, text object or planar mesh with closed outlines in its local XY plane. The design should read normally from above. Keep the master active.

The add-on mirrors the design and cuts it into the top of the base so the silicone gets a raised, readable mark. Check **Base** and **Check Logo on Silicone** before printing. If there’s too little room, the add-on skips the mark. Leave mirroring off in the slicer.

## Check the fit and removal path

Dry-fit the parts and check that you can clamp the seams and base. Keep vents clear during pouring. With **Cast cross-shaped feet** enabled, fill to the rim and level the surface. The silicone in those channels becomes the feet when you flip the mold over.

Automatic splitting suggests how to remove the rigid shell after curing.

- **Pull the sections outwards** when there’s a clear path to the sides.
- **Lift the shell first, then separate** if a sideways pull could catch. Clearing space below overhangs can use extra silicone. Shallow reliefs no taller than the silicone gap also use lift-off. Automatic inlet placement removes the flare in this mode. If you set a flare manually, check whether the cured sprue needs trimming before lifting.

Check the master separately. Undercuts can hold the silicone around it after the shell comes off. Plan where you can peel back the silicone or make a release cut. Removal hints are estimates. The preview cannot predict trapped air, leakage or flexing.

## Build and test from source

From the repository root, run the following with Python 3. The build uses only the standard library and writes `dist/Contour-Mold-0.1.0.zip`.

```sh
python3 build.py
```

Run the tests in a fresh Blender background process. If needed, replace `blender` with the path to the executable.

```sh
blender --background --factory-startup --python-exit-code 1 --python tests/run.py
```

Append `-- TinyFloret` for a quick check. The full suite checks eight meshes, fill volumes, automatic lift-off inlets and support height, then reads back each exported STL.

## License

[GNU GPL version 3 or later](LICENSE) (`GPL-3.0-or-later`). You can use, study, modify and redistribute the add-on under those terms.
