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


def names_in(folder):
    return sorted(p.name for p in folder.iterdir())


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
        images = [info("a.png", dhash=0, sha="a"), info("b.png", dhash=0b11, sha="b")]  # 2 bits apart
        groups = d.find_groups(images, threshold=5)
        self.assertEqual(len(groups), 1)
        self.assertEqual({img.path.name for img in groups[0]}, {"a.png", "b.png"})

    def test_hashes_beyond_threshold_are_not_grouped(self):
        images = [info("a.png", dhash=0, sha="a"), info("b.png", dhash=0b11, sha="b")]  # 2 bits apart
        self.assertEqual(d.find_groups(images, threshold=1), [])

    def test_threshold_zero_needs_identical_hashes(self):
        images = [info("a.png", dhash=5, sha="a"), info("b.png", dhash=5, sha="b"),
                  info("c.png", dhash=4, sha="c")]
        groups = d.find_groups(images, threshold=0)
        self.assertEqual(len(groups), 1)
        self.assertEqual({img.path.name for img in groups[0]}, {"a.png", "b.png"})

    def test_grouping_is_not_transitive(self):
        # A-B are 3 bits apart, B-C are 3 bits apart, A-C are 6 bits apart.
        a, b, c = 0, 0b111, 0b111111
        images = [info("a.png", a, sha="a"), info("b.png", b, sha="b"), info("c.png", c, sha="c")]
        groups = d.find_groups(images, threshold=3)
        self.assertEqual([[img.path.name for img in g] for g in groups], [["a.png", "b.png"]])

    def test_images_with_no_duplicate_are_not_reported(self):
        images = [info("a.png", dhash=0, sha="a"), info("b.png", dhash=(1 << 64) - 1, sha="b")]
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
            left = sorted(images, key=d.best_first)
            groups = []
            while left:
                keep = left[0]
                group = [i for i in left if d.hamming(keep.dhash, i.dhash) <= threshold]
                left = [i for i in left if i not in group]
                if len(group) > 1:
                    groups.append(sorted(int(i.path.stem) for i in group))
            return sorted(groups)

        rng = random.Random(1234)
        for trial in range(20):
            seeds = [rng.getrandbits(64) for _ in range(15)]
            hashes = []
            for h in seeds:
                hashes.append(h)
                for _ in range(rng.randrange(3)):  # nearby hashes, 1-2 bits away
                    hashes.append(h ^ (1 << rng.randrange(64)))
            images = [info(f"{i}.png", dhash=h, sha=str(i)) for i, h in enumerate(hashes)]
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
        moved = d.move_extras(groups, src, dest, include_similar=True)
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
        d.move_extras(groups, src, dest, include_similar=True)
        self.assertTrue((dest / "dupe.png").exists())
        self.assertTrue((dest / "dupe_1.png").exists())
        with Image.open(dest / "dupe.png") as existing:
            self.assertEqual(existing.size, (320, 240))  # the stripes image, untouched


class SafetyTests(TempFolderTestCase):
    """Different pictures that an earlier version would have moved as duplicates."""

    def group_names(self, threshold=THRESHOLD):
        images = [d.read_image(p) for p in d.collect_paths(self.root, recursive=True)]
        return [[img.path.name for img in g] for g in d.find_groups(images, threshold)]

    def burst(self, shift):
        img = photo((640, 480))
        ImageDraw.Draw(img).ellipse((60 + shift, 380, 130 + shift, 450), fill=(255, 255, 255))
        return img

    def exif(self, **fields):
        exif = Image.Exif()
        if "orientation" in fields:
            exif[0x0112] = fields["orientation"]
        if "taken" in fields:
            exif.get_ifd(d.EXIF_IFD)[d.EXIF_DATETIME_ORIGINAL] = fields["taken"]
        if "subsec" in fields:
            exif.get_ifd(d.EXIF_IFD)[d.EXIF_SUBSEC_ORIGINAL] = fields["subsec"]
        return exif

    def test_chain_of_similar_images_does_not_join_different_pictures(self):
        first, last = photo(), stripes()
        for step in range(41):
            self.save(f"{step:02}.png", Image.blend(first, last, step / 40))
        images = {p.name: d.read_image(p) for p in d.collect_paths(self.root, False)}
        for group in d.find_groups(list(images.values()), THRESHOLD):
            for img in group[1:]:
                self.assertTrue(d.is_similar(group[0], img, THRESHOLD))
        self.assertFalse(any("00.png" in g and "40.png" in g for g in self.group_names()))

    def test_plain_images_of_different_colours_are_not_grouped(self):
        for colour in ("red", "blue", "black", "white"):
            self.save(f"{colour}.png", Image.new("RGB", (200, 200), colour))
        self.assertEqual(self.group_names(), [])

    def test_plain_image_still_matches_its_own_resized_copy(self):
        self.save("big.png", Image.new("RGB", (200, 200), "red"))
        self.save("small.png", Image.new("RGB", (100, 100), "red"))
        self.assertEqual(self.group_names(), [["big.png", "small.png"]])

    def test_burst_with_moving_subject_is_not_grouped(self):
        a, b = self.burst(0), self.burst(40)
        self.assertLessEqual(d.hamming(d.difference_hash(a), d.difference_hash(b)), THRESHOLD)
        self.save("a.jpg", a, quality=92)
        self.save("b.jpg", b, quality=92)
        self.assertEqual(self.group_names(), [])

    def test_different_capture_times_are_not_grouped(self):
        for name, taken, subsec in (("a", "10:00:00", "10"), ("b", "10:00:00", "35"), ("c", "10:00:01", "10")):
            exif = self.exif(taken=f"2026:01:01 {taken}", subsec=subsec)
            self.save(f"{name}.jpg", self.burst(0), exif=exif)
        self.assertEqual(self.group_names(), [])

    def test_copy_without_capture_time_still_matches(self):
        self.save("a.jpg", photo(), exif=self.exif(taken="2026:01:01 10:00:00"), quality=95)
        self.save("b.jpg", photo().resize((160, 120)), quality=80)
        self.assertEqual(self.group_names(), [["a.jpg", "b.jpg"]])

    def test_exif_rotated_copy_matches_upright_copy(self):
        sideways = photo().transpose(Image.Transpose.ROTATE_90)
        path = self.save("tagged.jpg", sideways, exif=self.exif(orientation=6), quality=95)
        self.save("upright.jpg", photo(), quality=95)
        info_ = d.read_image(path)
        self.assertEqual((info_.width, info_.height), (320, 240))
        self.assertEqual([sorted(g) for g in self.group_names()], [["tagged.jpg", "upright.jpg"]])

    def test_resaved_copies_still_match(self):
        self.save("a.png", photo((640, 480)))
        self.save("low.jpg", photo((640, 480)), quality=20)
        self.save("tiny.jpg", photo((640, 480)).resize((160, 120)), quality=60)
        self.save("gray.png", photo((640, 480)).convert("L"))
        self.save("web.gif", photo((640, 480)))
        groups = self.group_names()
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]), 5)

    def test_symlink_is_not_treated_as_a_copy(self):
        real = self.save("in/z.png", photo())
        link = self.root / "in" / "a.png"
        try:
            link.symlink_to(real)
        except OSError:
            self.skipTest("symlinks not allowed here")
        self.assertEqual(d.collect_paths(self.root / "in", recursive=False), [real])

    def test_exact_copies_of_a_similar_image_keep_one_in_place(self):
        # a is kept; b1 and b2 are identical to each other but only similar to a.
        images = [info("a.png", sha="a", width=200), info("b1.png", sha="b"), info("b2.png", sha="b")]
        (group,) = d.find_groups(images, threshold=0)
        exact, similar = d.split_extras(group)
        self.assertEqual([i.path.name for i in exact], ["b2.png"])
        self.assertEqual([i.path.name for i in similar], ["b1.png"])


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

    def test_move_to_leaves_similar_images_by_default(self):
        self.save("in/a.png", photo())
        self.save("in/exact.png", photo())
        self.save("in/similar.png", photo().resize((160, 120)))
        result = self.run_script(self.root / "in", "--move-to", self.root / "out")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(names_in(self.root / "in"), ["a.png", "similar.png"])
        self.assertEqual(names_in(self.root / "out"), ["exact.png"])
        self.assertIn("--include-similar", result.stdout)

    def test_include_similar_needs_move_to(self):
        result = self.run_script(self.root, "--include-similar")
        self.assertEqual(result.returncode, 2)
        self.assertIn("needs --move-to", result.stderr)

    def test_move_to_with_include_similar_moves_extras_only(self):
        keep = self.save("a.png", photo())
        dupe = self.save("b.png", photo().resize((160, 120)))
        dest = self.root.parent / (self.root.name + "_out")
        self.addCleanup(shutil.rmtree, dest, True)
        result = self.run_script(self.root, "--move-to", dest, "--include-similar")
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
