"""Offline FBX motion import. The optional ufbx binding never ships with games."""

import math
from pathlib import Path

from .gltf import MAX_SAMPLES, _read, local_pose


def read_fbx(path: Path, clip: str | None, rate: int) -> dict:
    """Read default local transforms and sample one FBX stack, including both ends."""
    if type(rate) is not int or not 1 <= rate <= 240:
        raise ValueError("expected sample rate from 1 to 240")
    try:
        import ufbx
    except ImportError as exc:
        raise ValueError("FBX import requires the stasis-animation[fbx] extra") from exc

    try:
        scene = ufbx.load_memory(
            _read(path), file_format=ufbx.FileFormat.FBX, load_external_files=False,
            ignore_geometry=True, ignore_embedded=True, node_depth_limit=256,
            target_axes=ufbx.axes_right_handed_y_up, target_unit_meters=1.0,
            space_conversion=ufbx.SpaceConversion.MODIFY_GEOMETRY,
        )
        return _sample(ufbx, scene, clip, rate)
    except ufbx.UfbxError as exc:
        raise ValueError(f"invalid FBX motion: {exc}") from exc


def _sample(ufbx, scene, clip, rate):
    if not 1 <= len(scene.anim_stacks) <= 256:
        raise ValueError("expected 1 to 256 FBX animation stacks")
    stacks = list(scene.anim_stacks)
    selected = [s for s in stacks if clip is None or s.name == clip]
    if len(selected) != 1:
        names = ", ".join(repr(s.name) for s in stacks)
        raise ValueError(f"select one FBX animation with --clip from {names}")
    stack = selected[0]
    start, stop = stack.time_begin, stack.time_end
    duration = stop - start
    if not 0 < duration <= 3600 or not stack.layers:
        raise ValueError("expected a nonempty FBX animation of at most one hour")

    # Keep native handles alive while accessing parents. Retain transform-only
    # ancestors (e.g. Armature) but omit the synthetic scene root and props.
    if not 2 <= len(scene.nodes) <= 4097:
        raise ValueError("expected 1 to 4096 FBX nodes")
    nodes = list(scene.nodes)
    keep = set()
    for node in nodes:
        if node.attrib_type == ufbx.ElementType.BONE:
            while not node.is_root and node.typed_id not in keep:
                keep.add(node.typed_id)
                node = node.parent
    if not keep:
        raise ValueError("FBX contains no skeleton bones")
    joints = sorted((n for n in nodes if n.typed_id in keep), key=lambda n: n.node_depth)
    indices = {n.typed_id: i for i, n in enumerate(joints)}
    parents = [indices.get(n.parent.typed_id, -1) for n in joints]
    names, used = [], set()
    for joint in joints:
        name = joint.name or f"node_{joint.typed_id}"
        while name in used:
            name += f"_{joint.typed_id}"
        if len(name) > 1024:
            raise ValueError("invalid FBX joint name")
        names.append(name)
        used.add(name)
    intervals = max(1, round(duration * rate))
    if (intervals + 1) * len(joints) > MAX_SAMPLES:
        raise ValueError("FBX motion exceeds joint sample limit")

    def pose(transforms):
        # Fold static uniform parent scale into local offsets. Rig3D carries
        # rotations and translations only, so reject animated scaling below.
        rotations, offsets, scales = [], [], []
        for parent, t in zip(parents, transforms):
            inherited = scales[parent] if parent >= 0 else 1.0
            pos, rot, scale = local_pose({
                "translation": tuple(x * inherited for x in t.translation),
                "rotation": t.rotation, "scale": t.scale,
            })
            rotations.append(rot)
            offsets.append(pos)
            if not 1e-12 <= inherited * scale <= 1e12:
                raise ValueError("invalid accumulated FBX scale")
            scales.append(inherited * scale)
        return rotations, offsets, scales

    rest, positions, scales = pose(n.local_transform for n in joints)
    frames, translations = [], []
    anim = stack.anim
    for tick in range(intervals + 1):
        time = stop if tick == intervals else start + duration * tick / intervals
        frame, offsets, current = pose(ufbx.evaluate_transform(anim, n, time) for n in joints)
        if any(not math.isclose(a, b, rel_tol=1e-5) for a, b in zip(current, scales)):
            raise ValueError("FBX animated scale is unsupported")
        frames.append(frame)
        translations.append(offsets)
    return dict(names=names, parents=parents, rest=rest,
                positions=positions, frames=frames, translations=translations)
