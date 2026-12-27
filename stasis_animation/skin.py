"""Compile small glTF skins to fixed-capacity, linear-blend Stasis meshes."""

from pathlib import Path

from .convert import rotate, world, number
from .gltf import _item, _require, accessor, hierarchy, load, local_pose

MAX_VERTICES = 4096
MAX_TRIANGLES = 4096
IDENTITY = (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)


def _color(doc, primitive):
    if "material" not in primitive:
        return (1, 1, 1)
    material = _item(doc.get("materials"), primitive["material"])
    pbr = material.get("pbrMetallicRoughness", {})
    color = pbr.get("baseColorFactor", [1, 1, 1, 1])
    _require(material.get("alphaMode", "OPAQUE") == "OPAQUE"
             and "baseColorTexture" not in pbr and isinstance(color, list) and len(color) == 4
             and all(type(c) in (float, int) and 0 <= c <= 1 for c in color),
             "skin needs an opaque, untextured baseColorFactor")
    return color[:3]


def _skin_data(doc, buffers, motion):
    order, parents = hierarchy(doc)
    _require(parents == motion["parents"], "skin requires its original skeleton")
    joint_ids = {src: i for i, src in enumerate(order)}
    axes, _ = world(parents, motion["rest"], motion["positions"])
    scales = []
    for src, parent in zip(order, parents):
        _, _, scale = local_pose(doc["nodes"][src])
        scales.append(scale if parent < 0 else scale * scales[parent])

    def rows(index, kind, types, limit, weights=False):
        meta = _item(doc.get("accessors"), index)
        component = meta.get("componentType")
        count = meta.get("count")
        _require(meta.get("type") == kind and component in types
                 and meta.get("normalized", False) == (weights and component != 5126)
                 and type(count) is int and 0 < count <= limit,
                 f"invalid or oversized skin {kind} accessor (remaining capacity {limit})")
        return accessor(doc, buffers, index)

    vertices, faces = [], []
    for node in doc["nodes"]:
        if "mesh" not in node:
            continue
        _require("skin" in node, "all meshes must be skinned")
        mesh = _item(doc.get("meshes"), node["mesh"])
        skin = _item(doc.get("skins"), node["skin"])
        joints = skin.get("joints")
        _require(isinstance(joints, list) and 0 < len(joints) <= len(order)
                 and all(type(j) is int and j in joint_ids for j in joints)
                 and len(set(joints)) == len(joints), "invalid skin joints")
        matrices = [IDENTITY] * len(joints)
        if "inverseBindMatrices" in skin:
            matrices = rows(skin["inverseBindMatrices"], "MAT4", (5126,), len(joints))
            _require(len(matrices) == len(joints) and all(m[3::4] == (0, 0, 0, 1) for m in matrices),
                     "expected one affine inverse bind matrix per joint")
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            _require(prim.get("mode", 4) == 4 and not prim.get("targets")
                     and not any(k.startswith(("JOINTS_", "WEIGHTS_", "COLOR_"))
                                 and k not in ("JOINTS_0", "WEIGHTS_0") for k in attrs),
                     "expected triangles, no morphs or vertex colors, up to four weights")
            start = len(vertices)
            points = rows(attrs.get("POSITION"), "VEC3", (5126,), MAX_VERTICES - start)
            ids = rows(attrs.get("JOINTS_0"), "VEC4", (5121, 5123), len(points))
            weights = rows(attrs.get("WEIGHTS_0"), "VEC4", (5121, 5123, 5126), len(points), True)
            _require(len(ids) == len(weights) == len(points), "skin attribute counts differ")
            for point, indices, blend in zip(points, ids, weights):
                total = sum(blend)
                _require(all(0 <= w <= 1 for w in blend) and total > 0, "invalid skin weights")
                influences = []
                for index, weight in zip(indices, blend):
                    _require(index < len(joints), "invalid skin joint index")
                    if weight:
                        joint = joint_ids[joints[index]]
                        m = matrices[index]
                        # The rig's local rest axes are identity. Fold the original
                        # world basis into each joint-relative bind displacement.
                        local = tuple(sum(a*b for a, b in zip(m[i::4], (*point, 1)))
                                      for i in range(3))
                        offset = tuple(v * scales[joint] for v in rotate(axes[joint], local))
                        influences.append((joint, *offset, weight / total))
                vertices.append(influences)
            indices = range(len(points))
            room = 3 * (MAX_TRIANGLES - len(faces))
            if "indices" in prim:
                indices = [i for i, in rows(prim["indices"], "SCALAR", (5121, 5123, 5125), room)]
            _require(len(indices) <= room and len(indices) % 3 == 0
                     and max(indices) < len(points), "invalid or oversized skin triangle list")
            rgb = _color(doc, prim)
            for i in range(0, len(indices), 3):
                faces.append((*(start + j for j in indices[i:i+3]), *rgb))
    _require(faces, "no skinned triangles")
    return vertices, faces


def _emit(name, count, vertices, faces):
    xyz, scene, mesh = (name + s for s in ("_skin_xyz", "_scene", "_mesh"))
    out = [f"global {xyz}: f32[{3*len(vertices)}];",
           f"global {scene}: Scene3D<{len(faces)}, 1, 0>;",
           f"global {mesh}: Mesh3D;", "",
           f"function {name}_influence(i: i32, joint: Joint3D, x: f32, y: f32, z: f32, w: f32): void {{",
           "    let p: Pose3D = joint.world;"]
    for k, axis in enumerate("xyz"):
        out.append(f"    {xyz}[i + {k}] += w * (p.{axis} + p.scale * "
                   f"(p.axes[{k}] * x + p.axes[{k+3}] * y + p.axes[{k+6}] * z));")
    out += ["}", "", f"function {name}_face(a: i32, b: i32, c: i32, r: f32, g: f32, blue: f32): bool {{",
            f"    return {scene}.triangle({mesh},"]
    for v in "abc":
        out.append(f"        {xyz}[{v}], {xyz}[{v} + 1], {xyz}[{v} + 2],")
    out += ["        r, g, blue);", "}", ""]
    body = [f"function {name}_skin(joints: Joint3D[], count: i32): bool {{",
            f"    if (count != {count} || count > joints.max_length || {scene}.pending) {{",
            "        return false;", "    }",
            f"    for (let i: i32 = 0; i < {len(vertices)*3}; i += 1) {{",
            f"        {xyz}[i] = 0.0;", "    }"]
    # Keep generated functions small even when all four influences are used.
    lines = [f"    {name}_influence({3*i}, joints[{j}], {', '.join(map(number, data))});"
             for i, vertex in enumerate(vertices) for j, *data in vertex]
    for i in range(0, len(lines), 64):
        fn = f"{name}_blend_{i//64}"
        out += [f"function {fn}(joints: Joint3D[]): void {{", *lines[i:i+64], "}", ""]
        body.append(f"    {fn}(joints);")
    body += [f"    {scene}.clear_meshes();", f"    {scene}.start_mesh({mesh});"]
    for i in range(0, len(faces), 64):
        fn = f"{name}_faces_{i//64}"
        out.append(f"function {fn}(): bool {{")
        for a, b, c, *rgb in faces[i:i+64]:
            args = f"{3*a}, {3*b}, {3*c}, {', '.join(map(number, rgb))}"
            out.append(f"    if (!{name}_face({args})) {{ return false; }}")
        out += ["    return true;", "}", ""]
        body.append(f"    if (!{fn}()) {{ return false; }}")
    return "\n".join([*out, *body, "    return true;", "}", ""])


def emit_skin(path: Path, motion: dict, name: str, stdlib: str) -> str:
    """Append to a generated clip importing graphics3d, mesh3d and rig3d."""
    doc, buffers = load(path)
    try:
        data = _skin_data(doc, buffers, motion)
    except (KeyError, AttributeError, TypeError, IndexError) as e:
        raise ValueError("malformed glTF skin") from e
    return _emit(name, len(motion["parents"]), *data)
