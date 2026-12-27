"""A generated weighted triangle with an off-centre hinge and reversed palette."""

import base64
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from stasis_animation.convert import generate, retarget
from stasis_animation.gltf import read_gltf, load
from stasis_animation.skin import IDENTITY, _skin_data, emit_skin

STDLIB = "/.stasis_cache/toolchain/src/stdlib/"


def triangle():
    data, views, accessors = bytearray(), [], []

    def add(kind, fmt, values, count, normalized=False):
        data.extend(bytes(-len(data) % 4))
        raw = struct.pack("<" + fmt*len(values), *values)
        views.append(dict(buffer=0, byteOffset=len(data), byteLength=len(raw)))
        data.extend(raw)
        accessors.append(dict(bufferView=len(views)-1, type=kind, count=count,
                              componentType={"f": 5126, "B": 5121}[fmt], normalized=normalized))
        return len(accessors)-1

    position = add("VEC3", "f", [2, 0, 0, 1, 1, 0, 0, 0, 0], 3)
    joints = add("VEC4", "B", [1, 0, 0, 0]*3, 3)
    weights = add("VEC4", "B", [128, 127, 0, 0, 0, 255, 0, 0, 255, 0, 0, 0], 3, True)
    indices = add("SCALAR", "B", [0, 1, 2], 3)
    bind = add("MAT4", "f", [*IDENTITY[:12], -1, 0, 0, 1, *IDENTITY], 2)
    times = add("SCALAR", "f", [0, 1], 2)
    rotation = add("VEC4", "f", [0, 0, 0, 1, 0, 0, 0.70710678, 0.70710678], 2)
    attrs = dict(POSITION=position, JOINTS_0=joints, WEIGHTS_0=weights)
    uri = "data:application/octet-stream;base64," + base64.b64encode(data).decode()
    return dict(asset=dict(version="2.0"), buffers=[dict(byteLength=len(data), uri=uri)],
                bufferViews=views, accessors=accessors,
                nodes=[dict(name="elbow", translation=[1, 0, 0]), dict(name="root", children=[0]),
                       dict(name="body", mesh=0, skin=0)],
                skins=[dict(joints=[0, 1], inverseBindMatrices=bind)],
                materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[0.5, 0.25, 1, 1]))],
                meshes=[dict(primitives=[dict(attributes=attrs, indices=indices, material=0)])],
                animations=[dict(samplers=[dict(input=times, output=rotation)],
                                 channels=[dict(sampler=0, target=dict(node=0, path="rotation"))])])


class SkinTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "hinge.gltf"
        self.doc = triangle()
        self.path.write_text(json.dumps(self.doc))
        self.motion = read_gltf(self.path, None, 2)

    def test_inverse_bind_palette_and_offsets(self):
        doc, buffers = load(self.path)
        vertices, faces = _skin_data(doc, buffers, self.motion)
        self.assertEqual(vertices[0], [(0, 2, 0, 0, 128/255), (1, 1, 0, 0, 127/255)])
        self.assertEqual(faces, [(0, 1, 2, 0.5, 0.25, 1)])
        del doc["skins"][0]["inverseBindMatrices"]
        doc["nodes"][1].update(scale=[2, 2, 2], rotation=[0, 0, 1, 0])
        self.path.write_text(json.dumps(doc))
        vertices, _ = _skin_data(doc, buffers, read_gltf(self.path, None, 2))
        self.assertEqual(vertices[0][1][1:4], (-4, 0, 0))

    def test_invalid_skins(self):
        for mutate in (
            lambda d: d["accessors"][2].update(normalized=False),
            lambda d: d["accessors"][0].update(count=4097),
            lambda d: d["skins"][0].update(joints=[0, 0]),
            lambda d: d["skins"][0].update(inverseBindMatrices=0),
            lambda d: d["materials"][0]["pbrMetallicRoughness"].update(baseColorTexture={}),
            lambda d: d["meshes"][0]["primitives"][0]["attributes"].update(WEIGHTS_1=2),
        ):
            doc = triangle()
            mutate(doc)
            self.path.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                emit_skin(self.path, self.motion, "hinge", STDLIB)

    def test_glb_and_external_gltf_encode_the_same_mesh(self):
        expected = emit_skin(self.path, self.motion, "hinge", STDLIB)
        uri = self.doc["buffers"][0].pop("uri")
        data = base64.b64decode(uri.split(",")[1])
        header = json.dumps(self.doc).encode()
        header += b" " * (-len(header) % 4)
        chunks = (struct.pack("<I4s", len(header), b"JSON") + header
                  + struct.pack("<I4s", len(data), b"BIN\0") + data)
        path = self.path.with_suffix(".glb")
        path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks)
        self.assertEqual(emit_skin(path, self.motion, "hinge", STDLIB), expected)
        self.doc["buffers"][0]["uri"] = "hinge.bin"
        self.path.with_suffix(".bin").write_bytes(data)
        self.path.write_text(json.dumps(self.doc))
        self.assertEqual(emit_skin(self.path, self.motion, "hinge", STDLIB), expected)

    def test_bad_joint_weights_and_faces(self):
        doc, buffers = load(self.path)
        for view, value in ((1, 2), (2, 0), (3, 3)):
            data = bytearray(buffers[0])
            start = doc["bufferViews"][view]["byteOffset"]
            data[start:start + 2] = bytes([value, 0])
            with self.assertRaises(ValueError):
                _skin_data(doc, [data], self.motion)

    @unittest.skipUnless(os.environ.get("STASIS_CLI"), "set STASIS_CLI for native skin test")
    def test_native_weighted_point(self):
        project = self.path.parent
        (project / "tests").mkdir()
        (project / "stasis.json").write_text(json.dumps(dict(
            manifest_version=1, name="skin_probe", entry="main.stasis",
            tests="tests", output="build", stdlib="toolchain")))
        runtime = Path(__file__).parents[1] / "stasis_animation" / "motion3d.stasis"
        (project / "motion3d.stasis").write_text(runtime.read_text().replace("/vendor/stasis/stdlib/", STDLIB))
        skin = emit_skin(self.path, self.motion, "hinge", STDLIB)
        source = generate(retarget(self.motion), "hinge", 2, STDLIB, skin)
        (project / "main.stasis").write_text(source + "\nfunction main(): i32 { return 0; }\n")
        (project / "tests" / "skin.test.stasis").write_text(PROBE.replace("@stdlib/", STDLIB))
        for command in ("prepare", "check", "test"):
            result = subprocess.run([str(Path(os.environ["STASIS_CLI"]).resolve()), command],
                                    cwd=project, text=True, capture_output=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("1 test(s) passed", result.stdout + result.stderr)


PROBE = """import "../main.stasis";
import "../motion3d.stasis";
import "@stdlib/model3d.stasis";
import "@stdlib/rig3d.stasis";
import "@stdlib/math.stasis";

global puppet: Model3D<1, 1>;
global skeleton: Rig3D<3>;
global actors: i32[3];
global current: MotionPose3D;

function deform(tick: i32): bool {
    hinge_sample(current, tick, false);
    if (!current.apply_motion(skeleton.joints, skeleton.count)) { return false; }
    if (!skeleton.apply_rig(puppet.nodes, puppet.count)) { return false; }
    return hinge_skin(skeleton.joints, skeleton.count);
}

test `weighted vertex follows both joints`(): bool {
    puppet.reset_model();
    if (!hinge_bind(skeleton, actors) || hinge_skin(skeleton.joints, 2)) { return false; }
    if (!deform(0) || math_abs(hinge_scene.vertices[0] - 2.0) > 0.001) { return false; }
    if (!deform(2) || hinge_mesh.count != 3) { return false; }
    return math_abs(hinge_scene.vertices[0] - 1.501961) < 0.002
        && math_abs(hinge_scene.vertices[1] - 0.498039) < 0.002
        && hinge_scene.vertices[3] == 0.5;
}
"""
