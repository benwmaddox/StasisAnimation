"""Integration tests against an original two-joint ASCII FBX animation."""

from importlib.util import find_spec
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from stasis_animation.fbx import read_fbx


FIXTURE = Path(__file__).parent / "fixtures" / "hinge.fbx"


@unittest.skipUnless(find_spec("ufbx"), "install stasis-animation[fbx] to test FBX")
class FbxTests(unittest.TestCase):
    def variant(self, text):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "variant.fbx"
        path.write_text(text, encoding="ascii")
        return path

    def test_local_poses_in_metres(self):
        motion = read_fbx(FIXTURE, None, 2)
        self.assertEqual(motion["names"], ["mixamorig:Hips", "mixamorig:Spine"])
        self.assertEqual(motion["parents"], [-1, 0])
        self.assertEqual(motion["positions"], [(0, 1, 0), (0, 0.25, 0)])
        self.assertEqual(motion["rest"], [(0, 0, 0, 1)] * 2)
        self.assertEqual(len(motion["frames"]), 3)
        self.assertEqual(len(motion["translations"]), 3)
        for i, (frame, pos) in enumerate(zip(motion["frames"], motion["translations"])):
            self.assertEqual(pos, [(0.25 * i, 1, 0), (0, 0.25, 0)])
            self.assertEqual(frame[0], (0, 0, 0, 1))
            self.assertEqual(frame[1][:2], (0, 0))
            self.assertAlmostEqual(frame[1][2], math.sin(i * math.pi / 8))
            self.assertAlmostEqual(frame[1][3], math.cos(i * math.pi / 8))

    def test_nonzero_stack_start_is_independent_of_rest(self):
        source = FIXTURE.read_text(encoding="ascii")
        start = 'P: "LocalStart", "KTime", "Time", "", '
        path = self.variant(source.replace(start + "0", start + "23093079000"))
        motion = read_fbx(path, None, 2)
        self.assertEqual(motion["positions"][0], (0, 1, 0))
        self.assertEqual([f[0] for f in motion["translations"]], [(0.25, 1, 0), (0.5, 1, 0)])

    def test_choose_a_stack(self):
        source = FIXTURE.read_text(encoding="ascii")
        stack = source[source.index("    AnimationStack:"):source.index("    AnimationLayer:")]
        other = stack.replace("Stack: 5", "Stack: 15").replace("Hinge", "Other")
        path = self.variant(source.replace(stack, stack + other).replace(
            'C: "OO",6,5', 'C: "OO",6,5\n    C: "OO",6,15'))
        for name in (None, "Unknown"):
            with self.assertRaisesRegex(ValueError, "--clip"):
                read_fbx(path, name, 2)
        self.assertEqual(read_fbx(path, "Other", 2), read_fbx(FIXTURE, "Hinge", 2))

    def test_parent_uniform_scale_affects_only_child_offsets(self):
        source = FIXTURE.read_text(encoding="ascii")
        scaling = 'P: "Lcl Scaling", "Lcl Scaling", "", "A", 2,2,2'
        path = self.variant(source.replace('P: "Lcl Rotation"', scaling + '\nP: "Lcl Rotation"', 1))
        motion = read_fbx(path, None, 1)
        self.assertEqual(motion["positions"], [(0, 1, 0), (0, 0.5, 0)])
        self.assertEqual(motion["translations"][-1], [(0.5, 1, 0), (0, 0.5, 0)])
        with self.assertRaisesRegex(ValueError, "uniform"):
            read_fbx(self.variant(path.read_text().replace("2,2,2", "2,1,2")), None, 1)

    def test_invalid_and_oversized_motions(self):
        with self.assertRaisesRegex(ValueError, "FBX"):
            read_fbx(self.variant("junk"), None, 30)
        source = FIXTURE.read_text(encoding="ascii")
        path = self.variant(source.replace("46186158000", str(46186158000 * 3600)))
        with self.assertRaisesRegex(ValueError, "sample limit"):
            read_fbx(path, None, 240)
        with self.assertRaisesRegex(ValueError, "rate"):
            read_fbx(FIXTURE, None, 0)
