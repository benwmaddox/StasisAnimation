"""Check retargeting independently of either file format."""
import math
import unittest

from stasis_animation.convert import generate, pack, retarget


IDENTITY = (0, 0, 0, 1)
TURN = (0, 0, math.sqrt(.5), math.sqrt(.5))
ZERO = (0, 0, 0)


def clip():
    rest = [IDENTITY, TURN, IDENTITY]
    positions = [ZERO, (0, 1, 0), (1, 0, 0)]
    return dict(names=["mixamorig:Hips", "Helper", "Head"], parents=[-1, 0, 1],
                rest=rest, positions=positions, frames=[rest, [TURN, TURN, IDENTITY]],
                translations=[positions, [(2, 3, 4), *positions[1:]]])


class RetargetTests(unittest.TestCase):
    def test_skipped_parent_and_rotated_bind(self):
        target = [dict(name="Hips", parent=-1), dict(name="Head", parent=0)]
        head = retarget(clip(), target)[1]
        for actual, expected in zip(head["offset"], (0, 2, 0)):
            self.assertAlmostEqual(actual, expected)
        for pose in head["rotations"]:
            self.assertEqual(pose, IDENTITY)
        for v in head["offsets"][1]:
            self.assertAlmostEqual(v, 0)

    def test_root_modes(self):
        for mode, expected in [("lock", ZERO), ("keep", (2, 3, 4)), ("in-place", (0, 3, 0))]:
            self.assertEqual(retarget(clip(), root=mode)[0]["offsets"][1], expected)

    def test_invalid_mapping(self):
        for mapping in [[dict(name="Missing", parent=-1)],
                        [dict(name="Head", parent=-1), dict(name="Hips", parent=0)],
                        [dict(name="Hips", parent=-1, offset=[1, 2])]]:
            with self.assertRaises(ValueError):
                retarget(clip(), mapping)

    def test_all_packed_values_and_chunk_boundaries(self):
        for sample in range(-2047, 2048):
            encoded = pack([sample/2047])
            self.assertNotIn(chr(92), encoded)
            hi, lo = [44 if c == "p" else ord(c)-48 for c in encoded]
            self.assertEqual(hi * 64 + lo - 2047, sample)
        motion = clip()
        motion["frames"] *= 49
        motion["translations"] *= 49
        source = generate(retarget(motion), "walk", 60, "/")
        self.assertIn("frame >= 96 && frame < 98", source)
        self.assertIn("frame - 96", source)
        self.assertIn("WALK_TICKS: i32 = 97", source)
