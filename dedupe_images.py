#!/usr/bin/env python3
"""Find duplicate images in a folder.

Two kinds of duplicates are detected:
  * exact   - the files are byte-for-byte identical
  * similar - the images look the same even if one was resized, re-saved,
              or converted to another format

By default nothing is changed: the script only prints the groups. Add
--move-to DIR to move the exact duplicates into DIR. "Similar" is a judgement,
not a proof (two burst shots can look the same to it), so similar images are
only moved if you also add --include-similar. The best copy of each group
(largest resolution, then largest file) always stays where it is. Files are
moved, never deleted.

Requires Pillow:  pip3 install pillow

Examples:
  python3 dedupe_images.py ~/Pictures                      # report only
  python3 dedupe_images.py ~/Pictures -r --move-to ~/dupes  # move exact duplicates
  python3 dedupe_images.py ~/Pictures -r --move-to ~/dupes --include-similar
  python3 dedupe_images.py ./downloads --threshold 0       # near-identical only
"""

import argparse
import hashlib
import shutil
import sys
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from PIL import Image, ImageChops, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tif", ".tiff"}
DEFAULT_THRESHOLD = 5

# Second check for similar images: both are shrunk to THUMB_SIZE x THUMB_SIZE and
# no single cell may differ by more than this (0-255). On generated images, re-saved
# and resized copies stayed at 15 or below; a small moved subject gave 39 or more.
THUMB_SIZE = 16
MAX_CELL_DIFF = 24
GRAY_SPREAD = 8  # channels this close together count as grayscale

EXIF_IFD = 0x8769
EXIF_DATETIME_ORIGINAL = 0x9003
EXIF_SUBSEC_ORIGINAL = 0x9291


@dataclass
class ImageInfo:
    path: Path
    size_bytes: int
    width: int
    height: int
    dhash: int
    sha256: str
    thumb: Image.Image | None = None  # small RGB copy, None = not available
    taken: tuple[str, str] | None = None  # EXIF capture time and sub-second part

    @property
    def pixels(self):
        return self.width * self.height

    @cached_property
    def thumb_gray(self):
        return self.thumb.convert("L")

    @cached_property
    def is_gray(self):
        r, g, b = self.thumb.split()
        pairs = ((r, g), (g, b), (r, b))
        return all(ImageChops.difference(x, y).getextrema()[1] <= GRAY_SPREAD for x, y in pairs)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def flatten(img):
    """Put transparent areas on white so they don't turn black."""
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        background.alpha_composite(rgba)
        img = background
    return img


def difference_hash(img):
    """64-bit dHash: for each pixel, is it brighter than its right-hand neighbour?"""
    img = flatten(img)
    gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    px = gray.tobytes()  # one byte per pixel, row by row
    bits = 0
    for row in range(8):
        for col in range(8):
            i = row * 9 + col
            bits = (bits << 1) | (px[i] > px[i + 1])
    return bits


def make_thumb(img):
    return flatten(img).convert("RGB").resize((THUMB_SIZE, THUMB_SIZE), Image.Resampling.BOX)


def capture_time(img):
    """(date and time, sub-second) the camera recorded, or None."""
    try:
        exif = img.getexif().get_ifd(EXIF_IFD)
        taken = str(exif.get(EXIF_DATETIME_ORIGINAL, "")).strip(" \0")
        subsec = str(exif.get(EXIF_SUBSEC_ORIGINAL, "")).strip(" \0")
    except Exception:  # damaged metadata must not hide a readable image
        return None
    return (taken, subsec) if taken else None


def upright(img):
    """Apply the EXIF rotation flag, so the image is compared the way it is displayed."""
    try:
        return ImageOps.exif_transpose(img)
    except Exception:  # damaged metadata
        return img


def read_image(path):
    try:
        with Image.open(path) as img:
            taken = capture_time(img)
            img.load()
            shown = upright(img)
            width, height = shown.size
            dhash = difference_hash(shown)
            thumb = make_thumb(shown)
    except Exception as exc:  # corrupt, truncated or unsupported file
        print(f"  skipped (cannot read): {path} ({exc})", file=sys.stderr)
        return None
    return ImageInfo(path, path.stat().st_size, width, height, dhash, sha256_of(path), thumb, taken)


def hamming(a, b):
    return bin(a ^ b).count("1")


def best_first(img):
    # Biggest resolution first, then biggest file, then alphabetical.
    return (-img.pixels, -img.size_bytes, str(img.path).lower())


def candidate_pairs(images, threshold):
    """Yield index pairs (i, j) that could be within `threshold` bits of each other.

    Pigeonhole trick: split the 64 bits into threshold+1 chunks. Two hashes that
    differ in at most `threshold` bits must match exactly on at least one chunk.
    So we only need to compare images that share a chunk, not every pair.
    Some pairs may be yielded more than once; the caller checks the real distance.
    """
    n = len(images)
    if threshold >= 64:
        # Too many bits to split: fall back to comparing every pair.
        for i in range(n):
            for j in range(i + 1, n):
                yield i, j
        return

    chunks = threshold + 1
    bounds = [round(64 * k / chunks) for k in range(chunks + 1)]
    for c in range(chunks):
        lo, hi = bounds[c], bounds[c + 1]
        mask = (1 << (hi - lo)) - 1
        buckets = {}
        for idx, img in enumerate(images):
            key = (img.dhash >> (64 - hi)) & mask
            buckets.setdefault(key, []).append(idx)
        for members in buckets.values():
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    # Equal hashes share every chunk: yield those pairs only once.
                    if c == 0 or images[members[a]].dhash != images[members[b]].dhash:
                        yield members[a], members[b]


def thumbs_match(a, b):
    """Compare actual brightness and colour, which dHash ignores.

    dHash only records which neighbour is brighter, so all plain images share one
    hash and a small moved subject does not change it.
    """
    if ImageChops.difference(a.thumb_gray, b.thumb_gray).getextrema()[1] > MAX_CELL_DIFF:
        return False
    if a.is_gray or b.is_gray:  # a grayscale copy of a colour photo still counts
        return True
    return max(hi for _, hi in ImageChops.difference(a.thumb, b.thumb).getextrema()) <= MAX_CELL_DIFF


def taken_at_different_times(a, b):
    """True if both files carry a capture time and the times differ (burst shots)."""
    if a.taken is None or b.taken is None:
        return False
    if a.taken[0] != b.taken[0]:
        return True
    return bool(a.taken[1] and b.taken[1]) and a.taken[1] != b.taken[1]


def is_similar(a, b, threshold):
    if a.sha256 == b.sha256:
        return True
    if hamming(a.dhash, b.dhash) > threshold or taken_at_different_times(a, b):
        return False
    return a.thumb is None or b.thumb is None or thumbs_match(a, b)


def find_groups(images, threshold):
    """Group each image with the best copy it directly matches.

    Every member matches the first image of its group, the one that is kept.
    Grouping is deliberately not transitive: in a chain where A~B and B~C, A and C
    can be clearly different pictures, and C must not count as a copy of A.
    """
    images = sorted(images, key=best_first)
    matches = [[] for _ in images]  # for each image, the later ones that match it
    for i, j in candidate_pairs(images, threshold):
        if is_similar(images[i], images[j], threshold):
            matches[i].append(j)

    grouped = [False] * len(images)
    groups = []
    for i, keep in enumerate(images):
        if grouped[i]:
            continue
        group = [keep]
        for j in sorted(set(matches[i])):
            if not grouped[j]:
                grouped[j] = True
                group.append(images[j])
        if len(group) > 1:
            groups.append(group)
    return groups


def split_extras(group):
    """Return (exact, similar) extras of a group, leaving out the keeper.

    exact:   an identical file stays in the group.
    similar: not identical to anything before it; moving it relies on the comparison.
    """
    seen = {group[0].sha256}
    exact, similar = [], []
    for img in group[1:]:
        (exact if img.sha256 in seen else similar).append(img)
        seen.add(img.sha256)
    return exact, similar


def report(groups, folder):
    extras = 0
    for number, group in enumerate(groups, 1):
        exact, _ = split_extras(group)
        print(f"\nGroup {number}:")
        for index, img in enumerate(group):
            if index == 0:
                tag = "KEEP"
            elif any(img is e for e in exact):
                tag = "dupe (identical file)"
            else:
                tag = "dupe (similar image)"
            name = img.path.relative_to(folder)
            print(f"  {tag:<22} {name}  {img.width}x{img.height}  {img.size_bytes / 1024:,.0f} KB")
        extras += len(group) - 1
    return extras


def move_extras(groups, folder, dest, include_similar=False):
    moved = 0
    for group in groups:
        exact, similar = split_extras(group)
        for img in exact + (similar if include_similar else []):
            target = dest / img.path.relative_to(folder)
            target.parent.mkdir(parents=True, exist_ok=True)
            candidate = target
            n = 1
            while candidate.exists():
                candidate = target.with_name(f"{target.stem}_{n}{target.suffix}")
                n += 1
            shutil.move(str(img.path), str(candidate))
            moved += 1
    return moved


def collect_paths(folder, recursive):
    """Image files directly in `folder`, or anywhere below it if recursive."""
    candidates = folder.rglob("*") if recursive else folder.glob("*")
    # A link is not a copy: keeping the link and moving the real file would break it.
    return sorted(p for p in candidates if p.is_file() and not p.is_symlink()
                  and p.suffix.lower() in IMAGE_EXTENSIONS)


def main():
    parser = argparse.ArgumentParser(
        description="Find duplicate images in a folder. Report only, unless --move-to is given."
    )
    parser.add_argument("folder", type=Path, help="folder to scan")
    parser.add_argument("-r", "--recursive", action="store_true", help="also scan sub-folders")
    parser.add_argument(
        "--threshold", type=int, default=DEFAULT_THRESHOLD,
        help="how different 'similar' images may be, 0-64 (0 = near-identical only; default 5)",
    )
    parser.add_argument(
        "--move-to", type=Path, metavar="DIR",
        help="move exact duplicates into DIR instead of only reporting them",
    )
    parser.add_argument(
        "--include-similar", action="store_true",
        help="with --move-to: also move similar images; check the report first",
    )
    args = parser.parse_args()

    folder = args.folder.expanduser().resolve()
    if not folder.is_dir():
        parser.error(f"not a folder: {folder}")
    if not 0 <= args.threshold <= 64:
        parser.error("--threshold must be between 0 and 64")

    if args.include_similar and not args.move_to:
        parser.error("--include-similar needs --move-to")

    dest = None
    if args.move_to:
        dest = args.move_to.expanduser().resolve()
        if dest == folder or folder in dest.parents:
            parser.error("--move-to must be outside the scanned folder")

    paths = collect_paths(folder, args.recursive)

    print(f"Scanning {len(paths)} image file(s) in {folder} ...")
    images = [info for info in (read_image(p) for p in paths) if info is not None]

    groups = find_groups(images, args.threshold)
    if not groups:
        print("No duplicates found.")
        return

    extras = report(groups, folder)
    word = "copy" if extras == 1 else "copies"
    print(f"\n{len(groups)} group(s), {extras} extra {word}.")

    if dest is None:
        print("Report only - nothing was moved. Add --move-to DIR to move exact duplicates.")
        return

    moved = move_extras(groups, folder, dest, args.include_similar)
    print(f"Moved {moved} file(s) to {dest}. The KEEP copy of each group stayed in place.")
    if extras > moved:
        print(f"Left {extras - moved} similar image(s) in place. "
              "If the report looks right, add --include-similar to move them too.")


if __name__ == "__main__":
    main()
