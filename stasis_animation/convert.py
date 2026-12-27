"""Retarget local skeletons to Stasis joints with world-aligned bind axes."""

import math
import re
import json
import zlib


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unit(q):
    norm = math.sqrt(sum(x*x for x in q))
    require(len(q) == 4 and math.isfinite(norm) and norm > 1e-10, "invalid rotation")
    return tuple(x / norm for x in q)


def inverse(q):
    return (-q[0], -q[1], -q[2], q[3])


def mul(q, r):
    x, y, z, w = q
    a, b, c, d = r
    return unit((w*a+x*d+y*c-z*b, w*b-x*c+y*d+z*a,
                 w*c+x*b-y*a+z*d, w*d-x*a-y*b-z*c))


def rotate(q, p):
    x, y, z, w = q
    a, b, c = p
    u, v, t = 2*(y*c-z*b), 2*(z*a-x*c), 2*(x*b-y*a)
    return (a+w*u+y*t-z*v, b+w*v+z*u-x*t, c+w*t+x*v-y*u)


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def world(parents, rotations, positions):
    axes, points = [], []
    for i, parent in enumerate(parents):
        require(-1 <= parent < i, "expected parent-first skeleton")
        q, p = unit(rotations[i]), positions[i]
        if parent >= 0:
            q = mul(axes[parent], q)
            p = tuple(a+b for a, b in zip(points[parent], rotate(axes[parent], p)))
        require(len(p) == 3 and all(math.isfinite(v) for v in p), "invalid position")
        axes.append(q)
        points.append(p)
    return axes, points


def short_name(name):
    return name.rsplit(":", 1)[-1].removeprefix("mixamorig")


def identifier(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", short_name(name)).strip("_").upper()


def joints_for(motion, target):
    names = motion["names"]
    if target is None:
        target = [{"name": name, "source": name, "parent": parent}
                  for name, parent in zip(names, motion["parents"])]
    require(isinstance(target, list) and 1 <= len(target) <= 256,
            "supply a mapping with 1 to 256 joints")
    result, seen, used = [], set(), set()
    for i, spec in enumerate(target):
        require(isinstance(spec, dict) and set(spec) <= {"name","source","parent","offset"},
                "expected name, parent, optional source and offset")
        name, parent = spec["name"], spec["parent"]
        source = spec.get("source", name)
        require(isinstance(name, str) and isinstance(source, str), "expected a joint name")
        key = identifier(name)
        if not key and name:
            key = f"NODE_{i}"
        require(key and key not in seen, f"duplicate or empty joint identifier {key!r}, use --map")
        require(type(parent) is int and -1 <= parent < i, f"{name}: parent must precede child")
        matches = [j for j, n in enumerate(names) if n == source]
        if not matches:
            matches = [j for j, n in enumerate(names) if short_name(n) == short_name(source)]
        require(len(matches) == 1, f"missing or ambiguous bone {source!r}")
        index = matches[0]
        require(index not in used, f"repeated source bone {source!r}")
        if parent >= 0:
            ancestor = motion["parents"][index]
            while ancestor >= 0 and ancestor != result[parent][1]:
                ancestor = motion["parents"][ancestor]
            require(ancestor >= 0, f"{name}: mapped parent must be an ancestor")
        offset = spec.get("offset")
        if offset is not None:
            require(isinstance(offset, list) and len(offset) == 3 and
                    all(type(v) in (int, float) and math.isfinite(v) for v in offset),
                    f"{name}: expected a finite three-component offset")
        result.append((key, index, parent, offset))
        seen.add(key)
        used.add(index)
    return result


def retarget(motion, target=None, root="in-place"):
    rest, bind = world(motion["parents"], motion["rest"], motion["positions"])
    mapping = joints_for(motion, target)
    frames = motion["frames"]
    require(0 < len(frames) == len(motion["translations"]), "empty or inconsistent clip")
    require(len(mapping)*len(frames) <= 300000, "clip exceeds 300000 joint samples")
    require(root in ("in-place", "keep", "lock"), "unknown root policy")
    # Prefer hips over a static Armature or scene root. World-motion removal
    # is applied at the highest mapped ancestor so animated wrappers also work.
    hips = next((i for i, (_, j, _, _) in enumerate(mapping)
                 if short_name(motion["names"][j]).lower() == "hips"), 0)
    top = hips
    while mapping[top][2] >= 0:
        top = mapping[top][2]
    tracks = []
    for name, src, parent, offset in mapping:
        a = bind[src] if parent < 0 else sub(bind[src], bind[mapping[parent][1]])
        tracks.append(dict(name=name, parent=parent, offset=offset if offset is not None else a,
                           rotations=[], offsets=[], bind=a))
    origin = None
    for rotations, translations in zip(frames, motion["translations"]):
        axes, points = world(motion["parents"], rotations, translations)
        hip = points[mapping[hips][1]]
        if origin is None:
            origin = hip
        travel = sub(hip, origin)
        delta = [mul(axes[src], inverse(rest[src])) for _, src, _, _ in mapping]
        for i, (_, src, parent, fixed) in enumerate(mapping):
            q, p = delta[i], points[src]
            if parent >= 0:
                inv = inverse(delta[parent])
                q = mul(inv, q)
                p = rotate(inv, sub(p, points[mapping[parent][1]]))
            move = sub(p, tracks[i]["bind"])
            if fixed is not None and parent >= 0 and i != hips:
                move = (0.0, 0.0, 0.0)
            if i == top and root != "keep":
                move = sub(move, (travel[0], travel[1] if root == "lock" else 0.0, travel[2]))
            tracks[i]["rotations"].append(q)
            tracks[i]["offsets"].append(move)
    return tracks


def number(value):
    require(math.isfinite(value) and abs(value) <= 1e7, "position out of range")
    raw = f"{value:.9f}".rstrip("0") if abs(value) >= 1e-9 else "0."
    return raw + "0" if raw.endswith(".") else raw


def pack(sample):
    chars = []
    for value in sample:
        code = round(max(-1.0, min(1.0, value))*2047) + 2047
        for digit in divmod(code, 64):
            chars.append(chr(112 if digit == 44 else 48+digit))
    return "".join(chars)


def emit_data(lines, bone, values, scale=None):
    width = 8 if scale is None else 6
    method = "motion_rotation" if scale is None else "motion_offset"
    tail = "" if scale is None else ", " + number(scale)
    chunks = [pack(v) for v in values]
    if len(set(chunks)) == 1:
        chunks = chunks[:1]
    for start in range(0, len(chunks), 96):
        part = chunks[start:start+96]
        payload = "".join(part)
        assert len(payload) == len(part)*width
        frame = "0" if len(chunks) == 1 else f"frame - {start}"
        call = f'pose.bones[{bone}].{method}("{payload}", {frame}{tail});'
        if len(chunks) <= 96:
            lines.append("    " + call)
        else:
            lines.extend((f"    if (frame >= {start} && frame < {start+len(part)}) {{",
                          "        " + call, "    }"))


def generate(tracks, name, rate, stdlib, skin=""):
    require(re.fullmatch(r"[a-z][a-z0-9_]{0,39}", name), "use a short lowercase clip identifier")
    n = len(tracks)
    layout = [(t["name"], t["parent"], [number(v) for v in t["offset"]]) for t in tracks]
    signature = zlib.crc32(json.dumps(layout).encode()) & 0x7fffffff
    prefix = name.upper()
    end = len(tracks[0]["rotations"])-1
    lines = ['import "motion3d.stasis";', f'import "{stdlib}rig3d.stasis";']
    if skin:
        lines.extend(f'import "{stdlib}{module}.stasis";' for module in ("mesh3d","graphics3d","stdlib"))
    lines.extend(("", f"const {prefix}_JOINTS: i32 = {n};",
                  f"const {prefix}_TICKS: i32 = {end};",
                  f"const {prefix}_RATE: i32 = {rate};"))
    for i, (key, _, _) in enumerate(layout):
        lines.append(f"const {prefix}_BONE_{key}: i32 = {i};")
    lines.extend(("", f"function {name}_bind(rig: Rig3D<{n}>, actors: i32[]): bool {{",
                  f"    if (actors.max_length < {n}) {{", "        return false;", "    }",
                  "    rig.reset_rig();"))
    for i, (_, parent, coords) in enumerate(layout):
        lines.append(f"    rig.add_joint({parent}, actors[{i}], {', '.join(coords)});")
    lines.extend(("    return !rig.failed;", "}"))
    for start in range(0, n, 12):
        lines.extend(("", f"function {name}_part_{start}(pose: MotionPose3D, frame: i32): void {{"))
        for i in range(start, min(start+12,n)):
            t = tracks[i]
            for field, value in zip(("tx", "ty", "tz"), layout[i][2]):
                lines.append(f"    pose.bones[{i}].{field} = {value};")
            emit_data(lines, i, t["rotations"])
            scale = max(abs(c) for p in t["offsets"] for c in p)
            if scale > 1e-7:
                emit_data(lines, i, [tuple(v/scale for v in p) for p in t["offsets"]], scale)
        lines.append("}")
    lines.extend(("", f"function {name}_sample(pose: MotionPose3D, tick: i32, looping: bool): void {{",
                  f"    let frame: i32 = motion_tick(tick, {prefix}_TICKS, looping);",
                  f"    pose.count = {n};", f"    pose.skeleton = {signature};"))
    for start in range(0, n, 12):
        lines.append(f"    {name}_part_{start}(pose, frame);")
    lines.append("}")
    if skin:
        lines.extend(("", skin))
    return "\n".join(lines).rstrip()+"\n"
