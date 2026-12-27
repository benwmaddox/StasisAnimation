"""Create an original two-take skeleton, then compile it for a shorter bear."""
import base64
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

folder = Path(__file__).resolve().parent
out = folder / "generated"
out.mkdir(exist_ok=True)
bones = [
    ("Hips", -1, [0, .89, 0]), ("Spine", 0, [0, .13, 0]), ("Head", 1, [0, .89, 0]),
    ("LeftArm", 1, [-.355, .395, 0]), ("LeftForeArm", 3, [0, -.32, 0]),
    ("RightArm", 1, [.355, .395, 0]), ("RightForeArm", 5, [0, -.32, 0]),
    ("LeftUpLeg", 0, [-.18, 0, 0]), ("LeftLeg", 7, [0, -.36, 0]),
    ("RightUpLeg", 0, [.18, 0, 0]), ("RightLeg", 9, [0, -.36, 0]),
]
nodes = []
mapping = []
for i, (name, parent, offset) in enumerate(bones):
    nodes.append(dict(name="mixamorig:" + name, translation=[v * 1.25 for v in offset]))
    if parent >= 0:
        nodes[parent].setdefault("children", []).append(i)
    mapping.append(dict(name=name, parent=parent, offset=offset))
(folder / "generated/rig.json").write_text(json.dumps(mapping, indent=2))
data = bytearray()
views, accessors, animations = [], [], []


def accessor(rows, kind):
    values = [v for row in rows for v in row]
    packed = struct.pack(f"<{len(values)}f", *values)
    entry = dict(bufferView=len(views), componentType=5126, count=len(rows), type=kind)
    if kind == "SCALAR":
        entry.update(min=[min(values)], max=[max(values)])
    accessors.append(entry)
    views.append(dict(buffer=0, byteOffset=len(data), byteLength=len(packed)))
    data.extend(packed)
    return len(views) - 1


def rotation(axis, angle):
    half = math.radians(angle) / 2
    q = [0, 0, 0, math.cos(half)]
    q[axis] = math.sin(half)
    return q


for clip in ("March", "Wave"):
    march = clip == "March"
    samplers, channels = [], []
    times = accessor([[i / 16] for i in range(17)], "SCALAR")
    samples = [[] for _ in range(len(bones) + 1)]
    for i in range(17):
        phase = math.tau * i / 16
        swing, lift = math.sin(phase), math.cos(phase)
        angles = [
            (1, 9 * swing), (1, -18 * swing), (2, 5 * lift),
            (0, -36 * swing), (0, -21), (0, 36 * swing), (0, -21),
            (0, 30 * swing), (0, 34 * max(0, lift)),
            (0, -30 * swing), (0, 34 * max(0, -lift)),
        ] if march else [
            (1, 0), (2, 4), (2, -10 + 4 * swing), (2, -14), (0, -12),
            (2, 95), (2, 58 + 21 * swing), (0, 0), (0, 0), (0, 0), (0, 0),
        ]
        for track, pair in zip(samples, angles):
            track.append(rotation(*pair))
        bob = -.096 * swing**2 if march else .02 * swing
        samples[-1].append([0, .89 * 1.25 + bob, i / 8 if march else 0])
    for j, track in enumerate(samples):
        translate = j == len(bones)
        output = accessor(track, "VEC3" if translate else "VEC4")
        samplers.append(dict(input=times, output=output))
        target = dict(node=0 if translate else j, path="translation" if translate else "rotation")
        channels.append(dict(sampler=j, target=target))
    animations.append(dict(name=clip, samplers=samplers, channels=channels))

uri = "data:application/octet-stream;base64," + base64.b64encode(data).decode()
doc = dict(asset=dict(version="2.0"), nodes=nodes, scenes=[dict(nodes=[0])], scene=0,
           animations=animations, buffers=[dict(uri=uri, byteLength=len(data))],
           accessors=accessors, bufferViews=views)
source = out / "bear.gltf"
source.write_text(json.dumps(doc))
for clip in ("March", "Wave"):
    subprocess.run([sys.executable, "-m", "stasis_animation", "import", str(source),
                    "--clip", clip, "--name", clip.lower(), "--map", str(out / "rig.json"),
                    "--output", str(out / (clip.lower() + ".stasis")), "--force"], check=True)
