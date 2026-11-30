"""The actor sees published Harness source, never an entire checkout."""
import json
from pathlib import Path
import tempfile
import unittest

from auriga.cortex.session.actor_source import SOURCE_FILES, published_files, snapshot_actor_source

ROOT = Path(__file__).resolve().parents[1]
# Snapshot file lists of the reference trees: RoboDojo/RoboCasa a74e905, RoboColiseum Season II ff2208d.
REFERENCE_TREES = json.loads((ROOT / "tests" / "fixtures" / "actor_source_trees.json").read_text())


def tree(destination):
    return sorted(path.relative_to(destination).as_posix() for path in destination.rglob("*") if path.is_file())


class ActorSourceTest(unittest.TestCase):
    def test_snapshot_is_exact_and_rejects_unpublished_files_and_links(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "snapshot"
            snapshot_actor_source(destination)
            self.assertEqual({path.relative_to(destination).as_posix() for path in destination.rglob("*")
                              if path.is_file()}, {"auriga/" + name for name in SOURCE_FILES})
            path = destination / "auriga" / "robot/backends/robodojo/robot_worker.py"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("unpublished backend")
            with self.assertRaisesRegex(ValueError, "unpublished_files"):
                snapshot_actor_source(destination)
            path.unlink()
            path = destination / "auriga" / "runtime/harness.py"
            path.unlink()
            target = Path(directory) / "host-file"
            target.write_text("host sentinel")
            path.symlink_to(target)
            with self.assertRaisesRegex(ValueError, "unpublished_files"):
                snapshot_actor_source(destination)
            self.assertEqual(target.read_text(), "host sentinel")

    def test_each_environment_publishes_the_tree_of_its_reference_revision(self):
        # RoboDojo and RoboCasa publish exactly SOURCE_FILES (a74e905); RoboColiseum adds the files its backend
        # declares (actor_harness_source_files), giving the Season II tree (ff2208d). Copies are byte-identical.
        trees = {}
        with tempfile.TemporaryDirectory() as directory:
            for environment in ("robodojo", "robocasa", "robocoliseum", None):
                with self.subTest(environment=environment):
                    destination = Path(directory) / str(environment)
                    self.assertEqual(snapshot_actor_source(destination, environment), destination)
                    trees[environment] = tree(destination)
                    self.assertEqual(trees[environment], sorted("auriga/" + name
                                                                for name in published_files(environment)))
                    for relative in trees[environment]:
                        self.assertEqual((destination / relative).read_bytes(), (ROOT / relative).read_bytes())
        for environment in ("robodojo", "robocasa", "robocoliseum"):
            self.assertEqual(trees[environment], REFERENCE_TREES[environment], environment)
        self.assertEqual(trees[None], trees["robodojo"])
        self.assertEqual(published_files("robodojo"), SOURCE_FILES)
        self.assertEqual(sorted(set(trees["robocoliseum"]) - set(trees["robodojo"])), [
            "auriga/perception/depth/segmented_surface.py", "auriga/robot/backends/robocoliseum/contract.py",
            "auriga/robot/backends/robocoliseum/kinematics.py", "auriga/runtime/actions/robocoliseum.py"])
        self.assertFalse(any("robocoliseum" in name or "depth" in name for name in SOURCE_FILES))

    def test_a_snapshot_of_one_environment_is_refused_for_another(self):
        # The copy of a RoboColiseum run holds files a RoboDojo snapshot does not publish.
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "snapshot"
            snapshot_actor_source(destination, "robocoliseum")
            snapshot_actor_source(destination, "robocoliseum")        # refreshing the same run is idempotent
            with self.assertRaisesRegex(ValueError, "unpublished_files"):
                snapshot_actor_source(destination, "robodojo")


if __name__ == "__main__":
    unittest.main()
