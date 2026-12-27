"""Read local glTF 2.0 clips into parent-first Y-up, metre-space joint poses."""

import base64
from bisect import bisect_right
import json
import math
from pathlib import Path
import struct
from urllib.parse import unquote


MAX_BYTES = 64 * 1024 * 1024
MAX_SAMPLES = 1_000_000
_FORMATS = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}
_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _item(seq, index):
    _require(isinstance(seq, list) and type(index) is int and 0 <= index < len(seq),
             f"invalid glTF index {index!r}")
    return seq[index]


def _read(path):
    _require(path.is_file(), f"expected local file {path}")
    with path.open("rb") as src:
        data = src.read(MAX_BYTES + 1)
    _require(len(data) <= MAX_BYTES, "file exceeds 64 MiB")
    return data


def load(path):
    """Load JSON, GLB and bounded buffers under the source directory."""
    raw = _read(path)
    binary = None
    if raw.startswith(b"glTF"):
        _require(len(raw) >= 20 and struct.unpack_from("<II", raw, 4) == (2, len(raw)),
                 "invalid GLB header")
        offset = 12
        chunks = {}
        while offset < len(raw):
            _require(offset + 8 <= len(raw), "truncated GLB chunk")
            size, kind = struct.unpack_from("<I4s", raw, offset)
            offset += 8
            _require(size % 4 == 0 and offset + size <= len(raw), "invalid GLB chunk")
            _require(chunks or kind == b"JSON", "missing GLB JSON")
            _require(kind not in chunks and len(chunks) < 32, "invalid GLB chunk list")
            chunks[kind] = raw[offset:offset + size]
            offset += size
        raw = chunks[b"JSON"]
        binary = chunks.get(b"BIN\x00")
    doc = json.loads(raw)
    _require(isinstance(doc, dict) and isinstance(doc.get("asset"), dict)
             and doc["asset"].get("version") == "2.0", "expected glTF 2.0")
    _require(not doc.get("extensionsRequired"), "required glTF extensions unsupported")
    descriptors = doc.get("buffers")
    _require(isinstance(descriptors, list) and 0 < len(descriptors) <= 256, "invalid glTF buffers")
    buffers = []
    total = 0
    for index, desc in enumerate(descriptors):
        _require(isinstance(desc, dict), "invalid buffer")
        uri = desc.get("uri")
        if uri is None:
            _require(index == 0 and binary is not None, "missing GLB binary")
            data = binary
        elif isinstance(uri, str) and uri.startswith("data:"):
            header, _, payload = uri.partition(",")
            _require(header.endswith(";base64"), "expected base64 buffer URI")
            data = base64.b64decode(payload, validate=True)
        else:
            _require(isinstance(uri, str), "invalid buffer URI")
            name = unquote(uri)
            _require(name and ":" not in name and not name.startswith(("/", "\\")),
                     "expected local relative buffer path")
            source = (path.parent / name).resolve()
            _require(source.is_relative_to(path.parent.resolve()), "buffer outside model directory")
            data = _read(source)
        total += len(data)
        _require(total <= MAX_BYTES, "glTF buffers exceed 64 MiB")
        size = desc.get("byteLength")
        _require(type(size) is int and 0 < size <= len(data), "invalid glTF buffer length")
        buffers.append(data[:size])
    return doc, buffers


def accessor(doc, buffers, index):
    """Decode dense scalar, vector or MAT4 rows, including normalized integers."""
    a = _item(doc.get("accessors"), index)
    _require(isinstance(a, dict) and "sparse" not in a, "expected a dense accessor")
    component, kind = a.get("componentType"), a.get("type")
    _require(type(component) is int and component in _FORMATS
             and isinstance(kind, str) and kind in _WIDTHS, "unsupported accessor format")
    fmt = struct.Struct("<" + _FORMATS[component] * _WIDTHS[kind])
    normalized = a.get("normalized", False)
    _require(type(normalized) is bool and (not normalized or component < 5125),
             "invalid normalized component type")
    view = _item(doc.get("bufferViews"), a.get("bufferView"))
    _require(isinstance(view, dict), "invalid buffer view")
    data = _item(buffers, view.get("buffer"))
    offset, length = view.get("byteOffset", 0), view.get("byteLength")
    start, stride, count = a.get("byteOffset", 0), view.get("byteStride", fmt.size), a.get("count")
    _require(all(type(n) is int and n >= 0 for n in (offset, length, start, stride, count)),
             "invalid accessor range")
    unit = fmt.size // _WIDTHS[kind]
    _require(0 < count <= MAX_SAMPLES and fmt.size <= stride <= 252
             and stride % unit == start % unit == offset % unit == 0
             and start + (count - 1) * stride + fmt.size <= length <= len(data) - offset,
             "accessor exceeds view or size limit")
    rows = []
    for i in range(count):
        row = fmt.unpack_from(data, offset + start + i * stride)
        if normalized:
            divisor = {5120: 127, 5121: 255, 5122: 32767, 5123: 65535}[component]
            row = tuple(max(-1.0, x / divisor) for x in row)
        _require(all(map(math.isfinite, row)), "non-finite accessor")
        rows.append(row)
    return rows


def hierarchy(doc):
    """Return original indices in parent-first order and remapped parent indices."""
    nodes = doc.get("nodes")
    _require(isinstance(nodes, list) and 0 < len(nodes) <= 4096, "expected 1 to 4096 nodes")
    children = set()
    for node in nodes:
        _require(isinstance(node, dict) and isinstance(node.get("children", []), list),
                 "invalid node")
        for child in node.get("children", []):
            _item(nodes, child)
            _require(child not in children, "node has multiple parents")
            children.add(child)
    stack = [(i, -1) for i in reversed(range(len(nodes))) if i not in children]
    order, parents = [], []
    while stack:
        index, parent = stack.pop()
        stack.extend((child, len(order)) for child in reversed(nodes[index].get("children", [])))
        order.append(index)
        parents.append(parent)
    _require(len(order) == len(nodes), "cyclic glTF joint hierarchy")
    return order, parents


def _unit(q):
    length = math.hypot(*q)
    _require(1e-9 < length < math.inf, "invalid rotation quaternion")
    return tuple(x / length for x in q)


def _vector(values, size):
    _require(isinstance(values, (list, tuple)) and len(values) == size
             and all(type(x) in (int, float) and abs(x) <= 1e12 for x in values),
             "invalid node transform")
    return tuple(map(float, values))


def local_pose(node):
    """Return translation, XYZW rotation and positive uniform scale."""
    if "matrix" not in node:
        pos = _vector(node.get("translation", (0, 0, 0)), 3)
        rot = _vector(node.get("rotation", (0, 0, 0, 1)), 4)
        scale = _vector(node.get("scale", (1, 1, 1)), 3)
        _require(scale[0] > 0 and all(math.isclose(x, scale[0], rel_tol=1e-5) for x in scale),
                 "joint scale must be positive and uniform")
        return pos, _unit(rot), scale[0]
    m = _vector(node["matrix"], 16)
    _require(m[3::4] == (0, 0, 0, 1) and not {"rotation", "translation", "scale"}.intersection(node),
             "expected an affine node matrix without TRS")
    scale = math.hypot(*m[:3])
    _require(scale > 0, "singular node matrix")
    a, b, c = [tuple(x / scale for x in m[i:i+3]) for i in (0, 4, 8)]
    cross = (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
    _require(abs(math.hypot(*b)-1) < 1e-5 and abs(math.hypot(*c)-1) < 1e-5
             and abs(sum(x*y for x, y in zip(a, b))) < 1e-5 and math.dist(cross, c) < 1e-5,
             "joint matrix must be rigid with positive uniform scale")
    # Use the largest quaternion component as the divisor, including at 180 degrees.
    trace = a[0]+b[1]+c[2]
    rows = [(1+2*a[0]-trace, a[1]+b[0], a[2]+c[0], b[2]-c[1]),
            (a[1]+b[0], 1+2*b[1]-trace, b[2]+c[1], c[0]-a[2]),
            (a[2]+c[0], b[2]+c[1], 1+2*c[2]-trace, a[1]-b[0]),
            (b[2]-c[1], c[0]-a[2], a[1]-b[0], 1+trace)]
    largest = max(range(4), key=lambda i: rows[i][i])
    return m[12:15], _unit(rows[largest]), scale


def _sample(times, values, mode, rotation, time):
    i = max(0, bisect_right(times, time) - 1)
    cubic = mode == "CUBICSPLINE"
    a = values[3*i + 1 if cubic else i]
    if time <= times[i] or i == len(times)-1 or mode == "STEP":
        return _unit(a) if rotation else a
    dt = times[i+1] - times[i]
    t = (time - times[i]) / dt
    b = values[3*i + 4 if cubic else i+1]
    if cubic:
        # glTF tangents are derivatives per second, not unit quaternions.
        outgoing, incoming = values[3*i+2], values[3*i+3]
        value = tuple((1+2*t)*(1-t)**2*x + dt*t*(1-t)**2*u
                      + t*t*(3-2*t)*y + dt*t*t*(t-1)*v
                      for x, y, u, v in zip(a, b, outgoing, incoming))
        return _unit(value) if rotation else value
    if not rotation:
        return tuple(x + (y-x)*t for x, y in zip(a, b))
    # Slerp along the short arc even when keys use opposite quaternion signs.
    dot = sum(x*y for x, y in zip(a, b))
    if dot < 0:
        dot = -dot
        b = tuple(-x for x in b)
    left, right = 1-t, t
    if dot < 0.9995:
        angle = math.acos(dot)
        left, right = math.sin(left*angle), math.sin(right*angle)
    return _unit(tuple(left*x + right*y for x, y in zip(a, b)))


def _tracks(doc, buffers, clip):
    clips = doc.get("animations")
    _require(isinstance(clips, list) and clips and all(isinstance(a, dict) for a in clips),
             "expected glTF animations")
    choices = [a for a in clips if clip is None or a.get("name") == clip]
    if len(choices) != 1:
        names = [a.get("name") for a in clips]
        raise ValueError(f"select a unique glTF animation by name with --clip from {names}")
    anim = choices[0]
    channels = anim.get("channels")
    _require(isinstance(channels, list) and channels, "empty animation")
    tracks = {}
    total = 0
    for channel in channels:
        target = channel["target"]
        node, kind = target["node"], target["path"]
        _item(doc["nodes"], node)
        _require(kind in ("rotation", "translation", "scale"), "unsupported animation channel")
        _require((node, kind) not in tracks, "duplicate animation channel")
        sampler = _item(anim["samplers"], channel["sampler"])
        mode = sampler.get("interpolation", "LINEAR")
        _require(mode in ("STEP", "LINEAR", "CUBICSPLINE"), "unsupported interpolation")
        src = _item(doc["accessors"], sampler["input"])
        dst = _item(doc["accessors"], sampler["output"])
        rotation = kind == "rotation"
        _require(src["type"] == "SCALAR" and src["componentType"] == 5126
                 and dst["type"] == ("VEC4" if rotation else "VEC3")
                 and (dst["componentType"] == 5126 or (rotation and dst.get("normalized"))),
                 "invalid glTF channel format")
        _require(dst["count"] == src["count"] * (3 if mode == "CUBICSPLINE" else 1),
                 "inconsistent key count")
        total += dst["count"]
        _require(total <= MAX_SAMPLES, "animation key limit exceeded")
        times = [v for v, in accessor(doc, buffers, sampler["input"])]
        _require(times[0] >= 0 and all(a < b for a, b in zip(times, times[1:])),
                 "key times must increase")
        values = accessor(doc, buffers, sampler["output"])
        if rotation:
            if mode == "CUBICSPLINE":
                # Check even keys that fall between sampled ticks. Preserve
                # original magnitudes and signs for Hermite interpolation.
                for i in range(1, len(values), 3):
                    _unit(values[i])
            else:
                values = [_unit(v) for v in values]
        if kind == "scale":
            # Some exporters add redundant scale channels. A changing scale
            # cannot be represented by a rigid motion clip.
            scale = local_pose(doc["nodes"][node])[2]
            for i, v in enumerate(values):
                expected = 0.0 if mode == "CUBICSPLINE" and i % 3 != 1 else scale
                _require(all(math.isclose(x, expected, rel_tol=1e-5) for x in v),
                         "animated joint scale unsupported")
        tracks[node, kind] = (times, values, mode, rotation)
    return tracks


def read_gltf(path: Path, clip: str | None, rate: int) -> dict:
    """Sample local motion on a uniform tick grid including the final key."""
    _require(type(rate) is int and 1 <= rate <= 240, "expected a rate from 1 to 240")
    try:
        doc, buffers = load(path)
        order, parents = hierarchy(doc)
        tracks = _tracks(doc, buffers, clip)
    except (KeyError, IndexError, TypeError, AttributeError, RecursionError) as error:
        raise ValueError(f"malformed glTF document ({error})") from error
    duration = max(track[0][-1] for track in tracks.values())
    ticks = max(1, round(duration * rate))
    _require((ticks+1) * len(order) <= MAX_SAMPLES, "animation sample limit exceeded")
    names, rest, positions, scales = [], [], [], []
    used = set()
    for node, parent in zip(order, parents):
        n = doc["nodes"][node]
        name = n.get("name") or f"node_{node}"
        _require(isinstance(name, str) and len(name) <= 1024, "invalid node name")
        while name in used:
            name += f"_{node}"
        names.append(name)
        used.add(name)
        pos, rot, scale = local_pose(n)
        parent_scale = scales[parent] if parent != -1 else 1.0
        _require(1e-12 <= scale * parent_scale <= 1e12, "invalid accumulated scale")
        scales.append(scale * parent_scale)
        rest.append(rot)
        positions.append(tuple(x * parent_scale for x in pos))

    frames, translations = [], []
    indices = {node: i for i, node in enumerate(order)}
    for tick in range(ticks+1):
        time = duration * (tick / ticks)
        frame, translation = rest.copy(), positions.copy()
        for (node, kind), track in tracks.items():
            i = indices[node]
            if kind == "rotation":
                frame[i] = _sample(*track, time)
            elif kind == "translation":
                scale = scales[parents[i]] if parents[i] >= 0 else 1.0
                translation[i] = tuple(x * scale for x in _sample(*track, time))
        frames.append(frame)
        translations.append(translation)
    return dict(names=names, parents=parents, positions=positions, rest=rest,
                frames=frames, translations=translations)
