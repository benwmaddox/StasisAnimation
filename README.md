# Stasis Animation

An optional offline compiler for character movement. Import a local FBX, glTF
or GLB animation, then ship its generated Stasis modules with your game.
Playback uses integer simulation ticks. The game decides when to advance,
pause, loop or blend. It needs neither Python nor a network connection at runtime.

![Trail Scout marching and waving in the Stasis software renderer](example/poses.png)

## Install and run Trail Scout

Use Python 3.10+ in a virtual environment. The importer runs independently.
Playback requires a [Stasis](https://github.com/benwmaddox/StasisLang)
toolchain with Rig3D. Trail Scout also uses Model3D and CastShadow3D.
The example was tested with a development toolchain. If your distribution
lacks `rig3d.stasis`, you can still generate clips and run the Python tests.

```sh
git clone https://github.com/benwmaddox/StasisAnimation.git
cd StasisAnimation
python -m pip install ".[fbx]"
python example/build_clips.py
cd example
stasis prepare
stasis check
stasis test
stasis play
```

For glTF and GLB alone, install with `python -m pip install .`. Only FBX import
requires the optional ufbx binding. You can also run the compiler directly
from this directory with `python -m stasis_animation`.

[Trail Scout](example/main.stasis) builds a bear from Stasis shapes. The
[fixture generator](example/build_clips.py) writes two original animation
takes and a shorter, eleven-joint target rig to `example/generated`. The
demo blends between a march and a wave over 24 ticks and casts a moving shadow.
The source includes forward travel so the in-place test detects accidental drift.

## Import your own motion

Download a clip you have rights to use, for example via [Mixamo](https://www.mixamo.com/).
Choose FBX without skin for an existing procedural character. The extension
reads local files only. It does not access Adobe accounts or bundle Adobe
assets. Review [Adobe's Mixamo FAQ](https://helpx.adobe.com/creative-cloud/faq/mixamo-faq.html)
before distributing a project. Keep third-party source files and reusable
clip data out of public extension packages unless separately authorized.

```sh
stasis-animation inspect Walk.fbx
stasis-animation import Walk.fbx --name walk --output game/motions/walk.stasis
stasis-animation import hero.glb --clip Wave --name wave --output game/motions/wave.stasis --map rig.json
```

Use `--clip` for an exact take name if a file contains multiple animations.
The importer writes a sibling `motion3d.stasis` and detects the nearest
`stasis.json`. Override with `--stdlib toolchain` or `--stdlib vendor`.
Use `--force` to replace a generated clip. Import clips for one actor with
the same mapping and rate. Choose `--rate 60` (default) for 60 simulation
ticks per second. Each tick selects one stored pose, independent of render FPS.

* `--root in-place` removes horizontal hip travel relative to the first sample.
* `--root lock` also removes vertical travel.
* `--root keep` preserves displacement in the pose. No mode updates game coordinates.

A map is a parent-first JSON array. Each parent is an earlier array index,
or -1 for a root. Exact names take priority, then namespace-free names such
as Hips for mixamorig:Hips. A parent can skip intermediate source bones.

```json
[
  {"name":"Pelvis","source":"Hips","parent":-1,"offset":[0,0.9,0]},
  {"name":"Chest","source":"Spine","parent":0,"offset":[0,0.14,0]}
]
```

Offsets are target rest vectors in Y-up metres. Omit an offset to inherit
the source rest vector. The importer computes world rotation changes from
the default rest pose and expresses them relative to the mapped parent.
Author the target in matching rest directions. A T-pose source and hanging
arms on the target need alignment before import. This is rotation retargeting
without automatic stance correction, inverse kinematics or foot locking.

## Use a generated clip

Import the clip, its sibling runtime and the same Rig3D library as your game.
For the two-joint map above, declare `Rig3D<2>`, a two-element i32 actor array
and a `MotionPose3D`. Assign Model3D actor IDs at `WALK_BONE_PELVIS` and
`WALK_BONE_CHEST`. Use zero for a pivot with no geometry. Check the boolean
results of bind, blend, apply and skin calls.

```stasis
// Once, after building the actors
if (!walk_bind(skeleton, actors)) { return 1; }

// Each simulation step
walk_sample(current, tick_index, true);
if (!current.apply_motion(skeleton.joints, skeleton.count)) { return 1; }
if (!skeleton.apply_rig(model.nodes, model.count)) { return 1; }
```

For a transition, sample the outgoing pose again each tick, sample a second
clip into another pose, then call `current.blend_motion(other, progress, 24)`
before applying. Layout mismatches return false. Non-looping clips clamp at
the inclusive endpoint `WALK_TICKS`. Looping uses the half-open interval
from zero to that endpoint. Each quaternion component is quantized to 12 bits
and normalized during playback. Constant tracks store one sample.

## Weighted glTF meshes

Use `--skin` with glTF or GLB and no custom map. Bind zero actor IDs for
bone-only pivots, apply the pose and run `apply_rig` as above to compute
world transforms. Call `walk_skin(skeleton.joints, skeleton.count)` before
drawing `walk_mesh` from `walk_scene`. See [the native test](tests/test_skin.py).
The generated scene is mutable and shared per imported name. CPU skinning
rebuilds geometry each call. Prefer rigid actors or cached poses for crowds.

The skin path supports one skin, four weights per vertex, opaque base colors,
up to 4,096 vertices and 4,096 triangles. Textures, vertex colors, morph
targets and FBX skinning are unsupported. Motion accepts positive static
uniform scale, up to 256 mapped joints and 300,000 mapped joint samples.
The glTF reader accepts STEP, LINEAR and CUBICSPLINE with local buffers.
Sparse accessors and required glTF extensions are unsupported.

## Validate

From the extension directory run `python -m unittest discover -s tests`.
Set `STASIS_CLI` to an absolute executable path to include the native weighted
mesh check. Install the FBX extra to include FBX checks. The example's
`stasis test` covers root travel, retargeted proportions, looping and blending.

## License

The extension uses the [Stasis License](LICENSE). Imported assets retain
their own licensing terms.
