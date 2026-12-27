import base64
import json
import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from stasis_animation.gltf import accessor, hierarchy, local_pose, read_gltf


class GltfTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "clip.gltf"
        self.binary = bytearray()
        self.doc = {
            "asset": {"version": "2.0"},
            "nodes": [{"name": "Hand", "translation": [1, 2, 3]},
                      {"name": "Hips", "scale": [2, 2, 2], "children": [0]}],
            "bufferViews": [], "accessors": [],
        }
        self.track = {
            "name": "Reach",
            "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}},
                         {"sampler": 1, "target": {"node": 0, "path": "translation"}}],
            "samplers": [{"input": 0, "output": 1}, {"input": 0, "output": 2}],
        }
        self.doc["animations"] = [self.track]
        self.add("SCALAR", 2, [0, 1])
        half = math.sqrt(0.5)
        self.add("VEC4", 2, [0, 0, 0, 1, 0, 0, -half, -half])
        self.add("VEC3", 2, [0, 1, 0, 1, 1, 0])

    def add(self, kind, count, values):
        data = struct.pack(f"<{len(values)}f", *values)
        views = self.doc["bufferViews"]
        self.doc["accessors"].append({"bufferView": len(views), "componentType": 5126,
                                      "count": count, "type": kind})
        views.append({"buffer": 0, "byteOffset": len(self.binary), "byteLength": len(data)})
        self.binary.extend(data)

    def read(self, clip=None, uri=None):
        if uri is None:
            uri = "data:application/octet-stream;base64," + base64.b64encode(self.binary).decode()
        self.doc["buffers"] = [{"byteLength": len(self.binary), "uri": uri}]
        self.path.write_text(json.dumps(self.doc), encoding="utf-8")
        return read_gltf(self.path, clip, 2)

    def test_parent_first_rest_and_short_arc(self):
        motion = self.read()
        self.assertEqual(motion["names"], ["Hips", "Hand"])
        self.assertEqual(motion["parents"], [-1, 0])
        self.assertEqual(motion["positions"][1], (2, 4, 6))
        self.assertEqual(motion["rest"][1], (0, 0, 0, 1))
        self.assertEqual([p[1] for p in motion["translations"]], [(0, 2, 0), (1, 2, 0), (2, 2, 0)])
        self.assertAlmostEqual(motion["frames"][1][1][2], math.sin(math.pi / 8))

    def test_glb_and_relative_file_match_embedded_clip(self):
        expected = self.read()
        self.path.with_name("clip data.bin").write_bytes(self.binary)
        self.assertEqual(expected, self.read(uri="clip%20data.bin"))
        del self.doc["buffers"][0]["uri"]
        data = json.dumps(self.doc).encode()
        data += b" " * (-len(data) % 4)
        body = struct.pack("<I4s", len(data), b"JSON") + data
        body += struct.pack("<I4s", len(self.binary), b"BIN\0") + self.binary
        path = self.path.with_suffix(".glb")
        glb = struct.pack("<4sII", b"glTF", 2, len(body) + 12) + body
        path.write_bytes(glb)
        self.assertEqual(expected, read_gltf(path, "Reach", 2))
        path.write_bytes(glb[:-1])
        with self.assertRaisesRegex(ValueError, "header"):
            read_gltf(path, None, 2)

    def test_step_and_cubic(self):
        self.track["samplers"][0]["interpolation"] = "STEP"
        self.add("VEC3", 6, [0, 0, 0, 0, 0, 0, 4, 0, 0,
                             0, 0, 0, 2, 0, 0, 0, 0, 0])
        self.track["samplers"][1].update(interpolation="CUBICSPLINE", output=3)
        motion = self.read()
        self.assertEqual(motion["frames"][1][1], (0, 0, 0, 1))
        self.assertAlmostEqual(abs(motion["frames"][-1][1][2]), math.sqrt(0.5))
        self.assertEqual(motion["translations"][1][1], (3, 0, 0))

    def test_clip_selection_and_names(self):
        self.doc["animations"].append(dict(self.track, name="Other"))
        self.doc["nodes"].extend([{}, {"name": "Hand"}])
        for clip in (None, "Missing"):
            with self.assertRaisesRegex(ValueError, "--clip"):
                self.read(clip)
        self.assertEqual(self.read("Other")["names"], ["Hips", "Hand", "node_2", "Hand_3"])

    def test_refuses_remote_and_escaping_buffers(self):
        for uri in ("https://invalid.test/a", "//server/share", "%2e%2e/clip.bin"):
            with self.assertRaisesRegex(ValueError, "local|outside"):
                self.read(uri=uri)

    def test_bounds_order_and_budget(self):
        self.doc["bufferViews"][1]["byteLength"] = 31
        with self.assertRaisesRegex(ValueError, "exceeds view"):
            self.read()
        self.doc["bufferViews"][1]["byteLength"] = 32
        for end, error in ((0, "increase"), (float("nan"), "non-finite"), (1e8, "sample limit")):
            struct.pack_into("<f", self.binary, 4, end)
            with self.assertRaisesRegex(ValueError, error):
                self.read()
        for children in ([0], [1, 1], [-1]):
            with self.assertRaises(ValueError):
                hierarchy({"nodes": [{"children": children}, {}]})

    def test_uniform_matrix_and_unsupported_scale(self):
        matrix = [-2, 0, 0, 0, 0, -2, 0, 0, 0, 0, 2, 0, 1, 2, 3, 1]
        self.assertEqual(local_pose({"matrix": matrix}), ((1, 2, 3), (0, 0, 1, 0), 2))
        with self.assertRaisesRegex(ValueError, "uniform"):
            local_pose({"scale": [1, 1, 2]})
        self.track["channels"][1]["target"]["path"] = "scale"
        with self.assertRaisesRegex(ValueError, "animated joint scale"):
            self.read()

    def test_strided_normalized_weights(self):
        doc = {"accessors": [{"bufferView": 0, "componentType": 5121, "normalized": True,
                              "type": "VEC4", "count": 2}],
               "bufferViews": [{"buffer": 0, "byteLength": 12, "byteStride": 8}]}
        data = bytes([255, 0, 0, 0, 1, 2, 3, 4, 0, 255, 0, 0])
        self.assertEqual(accessor(doc, [data], 0), [(1, 0, 0, 0), (0, 1, 0, 0)])
