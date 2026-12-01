"""Tests for dedupe_images.py. Run with:  python3 -m unittest -v"""

import contextlib
import io
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

import dedupe_images as d

SCRIPT = Path(__file__).with_name("dedupe_images.py")
THRESHOLD = d.DEFAULT_THRESHOLD


def photo(size=(320, 240)):
    """Smooth gradient with a circle. Behaves like a photo for hashing."""
    img = Image.new("RGB", size)
    px = img.load()
    w, h = size
    for y in range(h):
        for x in range(w):
            px[x, y] = (x * 255 // w, y * 255 // h, (x + y) * 255 // (w + h))
    ImageDraw.Draw(img).ellipse((w // 4, h // 4, 3 * w // 4, 3 * h // 4), fill=(240, 200, 30))
    return img


def stripes(size=(320, 240)):
    """Dark background with bright vertical bars. Clearly different from photo()."""
    img = Image.new("RGB", size, (20, 20, 20))
    draw = ImageDraw.Draw(img)
    for x in range(0, size[0], 40):
        draw.rectangle((x, 0, x + 20, size[1]), fill=(200, 50, 200))
    return img


def info(name="x.png", dhash=0, width=100, height=100, size_bytes=1000, sha="sha-a"):
    """Build an ImageInfo without touching a file, for grouping tests."""
    return d.ImageInfo(Path(name), size_bytes, width, height, dhash, sha)


class TempFolderTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def save(self, relative, img, **kwargs):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        img.save(path, **kwargs)
        return path


class HashTests(unittest.TestCase):
    def test_identical_images_have_identical_hash(self):
        self.assertEqual(d.difference_hash(photo()), d.difference_hash(photo()))

    def test_resized_copy_is_within_threshold(self):
        original = photo((320, 240))
        small = photo((320, 240)).resize((160, 120))
        self.assertLessEqual(d.hamming(d.difference_hash(original), d.difference_hash(small)), THRESHOLD)

    def test_grayscale_copy_is_within_threshold(self):
        original = photo()
        gray = original.convert("L")
        self.assertLessEqual(d.hamming(d.difference_hash(original), d.difference_hash(gray)), THRESHOLD)

    def test_unrelated_image_is_far_away(self):
        distance = d.hamming(d.difference_hash(photo()), d.difference_hash(stripes()))
        self.assertGreater(distance, THRESHOLD)

    def test_transparent_background_is_treated_as_white(self):
        # Same picture, once as RGB on white and once as RGBA with a transparent background.
        subject = photo()
        on_white = Image.new("RGB", subject.size, (255, 255, 255))
        on_white.paste(subject.crop((80, 60, 240, 180)), (80, 60))

        rgba = Image.new("RGBA", subject.size, (0, 0, 0, 0))
        rgba.paste(subject.crop((80, 60, 240, 180)).convert("RGBA"), (80, 60))

        self.assertEqual(d.difference_hash(on_white), d.difference_hash(rgba))

    def test_palette_image_hashes_close_to_original(self):
        original = photo()
        palette = original.convert("P", palette=Image.Palette.ADAPTIVE)
        self.assertLessEqual(d.hamming(d.difference_hash(original), d.difference_hash(palette)), THRESHOLD)

    def test_hamming_counts_differing_bits(self):
        self.assertEqual(d.hamming(0b1011, 0b0001), 2)
        self.assertEqual(d.hamming(0, 0), 0)
        self.assertEqual(d.hamming(0, (1 << 64) - 1), 64)


class GroupingTests(unittest.TestCase):
    def test_close_hashes_are_grouped(self):
        images = [info("a.png", dhash=0), info("b.png", dhash=0b11)]  # 2 bits apart
        groups = d.find_groups(images, threshold=5)
        self.assertEqual(len(groups), 1)
        self.assertEqual({img.path.name for img in groups[0]}, {"a.png", "b.png"})

    def test_hashes_beyond_threshold_are_not_grouped(self):
        images = [info("a.png", dhash=0), info("b.png", dhash=0b11)]  # 2 bits apart
        self.assertEqual(d.find_groups(images, threshold=1), [])

    def test_threshold_zero_needs_identical_hashes(self):
        images = [info("a.png", dhash=5), info("b.png", dhash=5), info("c.png", dhash=4)]
        groups = d.find_groups(images, threshold=0)
        self.assertEqual(len(groups), 1)
        self.assertEqual({img.path.name for img in groups[0]}, {"a.png", "b.png"})

    def test_grouping_is_transitive(self):
        # A-B are 3 bits apart, B-C are 3 bits apart, A-C are 6 bits apart.
        a, b, c = 0, 0b111, 0b111111
        images = [info("a.png", a), info("b.png", b), info("c.png", c)]
        groups = d.find_groups(images, threshold=3)
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]), 3)

    def test_images_with_no_duplicate_are_not_reported(self):
        images = [info("a.png", dhash=0), info("b.png", dhash=(1 << 64) - 1)]
        self.assertEqual(d.find_groups(images, threshold=5), [])

    def test_keeper_is_the_largest_resolution(self):
        small = info("small.png", dhash=0, width=100, height=100, size_bytes=99999)
        big = info("big.png", dhash=0, width=800, height=600, size_bytes=100)
        groups = d.find_groups([small, big], threshold=0)
        self.assertEqual(groups[0][0].path.name, "big.png")

    def test_keeper_tie_breaks_on_file_size(self):
        small_file = info("a.png", dhash=0, width=800, height=600, size_bytes=100)
        big_file = info("b.png", dhash=0, width=800, height=600, size_bytes=5000)
        groups = d.find_groups([small_file, big_file], threshold=0)
        self.assertEqual(groups[0][0].path.name, "b.png")

    def test_fast_grouping_matches_brute_force(self):
        # The chunked lookup must find exactly the same groups as comparing every pair.
        import random

        def brute_force(images, threshold):
            parent = list(range(len(images)))

            def root(i):
                while parent[i] != i:
                    i = parent[i]
                return i

            for i in range(len(images)):
                for j in range(i + 1, len(images)):
                    if d.hamming(images[i].dhash, images[j].dhash) <= threshold:
                        parent[root(i)] = root(j)
            buckets = {}
            for i in range(len(images)):
                buckets.setdefault(root(i), set()).add(i)
            return sorted(sorted(g) for g in buckets.values() if len(g) > 1)

        rng = random.Random(1234)
        for trial in range(20):
            seeds = [rng.getrandbits(64) for _ in range(15)]
            hashes = []
            for h in seeds:
                hashes.append(h)
                for _ in range(rng.randrange(3)):  # nearby hashes, 1-2 bits away
                    hashes.append(h ^ (1 << rng.randrange(64)))
            images = [info(f"{i}.png", dhash=h) for i, h in enumerate(hashes)]
            for threshold in (0, 1, 3, 5, 10, 64):
                with self.subTest(trial=trial, threshold=threshold):
                    fast = sorted(sorted(int(img.path.stem) for img in g)
                                  for g in d.find_groups(images, threshold))
                    self.assertEqual(fast, brute_force(images, threshold))

    def test_report_labels_identical_and_similar_copies(self):
        keep = info("keep.png", dhash=0, sha="same")
        exact = info("exact.png", dhash=0, sha="same")
        similar = info("similar.png", dhash=0, sha="other")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            extras = d.report([[keep, exact, similar]], keep.path.parent)
        text = out.getvalue()
        self.assertEqual(extras, 2)
        self.assertIn("KEEP", text)
        self.assertIn("identical file", text)
        self.assertIn("similar image", text)


class FileTests(TempFolderTestCase):
    def test_collect_paths_non_recursive_skips_subfolders(self):
        self.save("top.png", photo())
        self.save("sub/nested.png", photo())
        names = [p.name for p in d.collect_paths(self.root, recursive=False)]
        self.assertEqual(names, ["top.png"])

    def test_collect_paths_recursive_includes_subfolders(self):
        self.save("top.png", photo())
        self.save("sub/nested.png", photo())
        names = sorted(p.name for p in d.collect_paths(self.root, recursive=True))
        self.assertEqual(names, ["nested.png", "top.png"])

    def test_collect_paths_ignores_non_images_and_matches_extension_case(self):
        self.save("UPPER.JPG", photo(), format="JPEG")
        (self.root / "notes.txt").write_text("hello")
        (self.root / "data.pdf").write_bytes(b"%PDF")
        names = [p.name for p in d.collect_paths(self.root, recursive=False)]
        self.assertEqual(names, ["UPPER.JPG"])

    def test_read_image_returns_info_with_hash_and_size(self):
        path = self.save("photo.png", photo())
        info_ = d.read_image(path)
        self.assertIsNotNone(info_)
        self.assertEqual((info_.width, info_.height), (320, 240))
        self.assertEqual(info_.size_bytes, path.stat().st_size)
        self.assertEqual(len(info_.sha256), 64)

    def test_read_image_skips_corrupt_file(self):
        path = self.root / "broken.jpg"
        path.write_text("this is not an image")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertIsNone(d.read_image(path))
        self.assertIn("skipped", err.getvalue())

    def test_move_extras_keeps_keeper_and_mirrors_subfolders(self):
        src = self.root / "src"
        dest = self.root / "dest"
        keep = self.save("src/keep.png", photo())
        dupe = self.save("src/sub/dupe.png", photo().resize((160, 120)))  # smaller, so it's the extra
        groups = d.find_groups([d.read_image(keep), d.read_image(dupe)], threshold=THRESHOLD)
        moved = d.move_extras(groups, src, dest)
        self.assertEqual(moved, 1)
        self.assertTrue(keep.exists())
        self.assertFalse(dupe.exists())
        self.assertTrue((dest / "sub" / "dupe.png").exists())

    def test_move_extras_does_not_overwrite_existing_file(self):
        src = self.root / "src"
        dest = self.root / "dest"
        keep = self.save("src/keep.png", photo())
        dupe = self.save("src/dupe.png", photo().resize((160, 120)))
        self.save("dest/dupe.png", stripes())  # already there, must survive
        groups = d.find_groups([d.read_image(keep), d.read_image(dupe)], threshold=THRESHOLD)
        d.move_extras(groups, src, dest)
        self.assertTrue((dest / "dupe.png").exists())
        self.assertTrue((dest / "dupe_1.png").exists())
        with Image.open(dest / "dupe.png") as existing:
            self.assertEqual(existing.size, (320, 240))  # the stripes image, untouched


class CommandLineTests(TempFolderTestCase):
    def run_script(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *map(str, args)],
            capture_output=True, text=True,
        )

    def test_report_only_changes_nothing(self):
        keep = self.save("a.png", photo())
        dupe = self.save("b.png", photo().resize((160, 120)))
        result = self.run_script(self.root)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Report only", result.stdout)
        self.assertTrue(keep.exists())
        self.assertTrue(dupe.exists())

    def test_move_to_moves_extras_only(self):
        keep = self.save("a.png", photo())
        dupe = self.save("b.png", photo().resize((160, 120)))
        dest = self.root.parent / (self.root.name + "_out")
        self.addCleanup(shutil.rmtree, dest, True)
        result = self.run_script(self.root, "--move-to", dest)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(keep.exists())
        self.assertFalse(dupe.exists())
        self.assertTrue((dest / "b.png").exists())

    def test_no_duplicates_message(self):
        self.save("only.png", photo())
        result = self.run_script(self.root)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("No duplicates found", result.stdout)

    def test_move_to_inside_scanned_folder_is_refused(self):
        self.save("a.png", photo())
        result = self.run_script(self.root, "--move-to", self.root / "inside")
        self.assertEqual(result.returncode, 2)
        self.assertIn("outside", result.stderr)

    def test_threshold_out_of_range_is_refused(self):
        self.save("a.png", photo())
        result = self.run_script(self.root, "--threshold", "99")
        self.assertEqual(result.returncode, 2)
        self.assertIn("between 0 and 64", result.stderr)

    def test_missing_folder_is_refused(self):
        result = self.run_script(self.root / "does-not-exist")
        self.assertEqual(result.returncode, 2)
        self.assertIn("not a folder", result.stderr)


if __name__ == "__main__":
    unittest.main()
