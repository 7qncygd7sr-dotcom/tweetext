#!/usr/bin/env python3
"""Find duplicate images in a folder.

Two kinds of duplicates are detected:
  * exact   - the files are byte-for-byte identical
  * similar - the images look the same even if one was resized, re-saved,
              or converted to another format (perceptual "difference hash")

By default nothing is changed: the script only prints the groups. Add
--move-to DIR to move the extra copies into DIR. The best copy of each group
(largest resolution, then largest file) always stays where it is. Files are
moved, never deleted.

Requires Pillow:  pip3 install pillow

Examples:
  python3 dedupe_images.py ~/Pictures                      # report only
  python3 dedupe_images.py ~/Pictures -r --move-to ~/dupes
  python3 dedupe_images.py ./downloads --threshold 0       # near-identical only
"""

import argparse
import hashlib
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tif", ".tiff"}
DEFAULT_THRESHOLD = 5


@dataclass
class ImageInfo:
    path: Path
    size_bytes: int
    width: int
    height: int
    dhash: int
    sha256: str

    @property
    def pixels(self):
        return self.width * self.height


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def difference_hash(img):
    """64-bit dHash: for each pixel, is it brighter than its right-hand neighbour?"""
    if img.mode in ("RGBA", "LA", "P"):
        # Put transparent areas on white so they don't turn black.
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        background.alpha_composite(rgba)
        img = background
    gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    px = gray.tobytes()  # one byte per pixel, row by row
    bits = 0
    for row in range(8):
        for col in range(8):
            i = row * 9 + col
            bits = (bits << 1) | (px[i] > px[i + 1])
    return bits


def read_image(path):
    try:
        with Image.open(path) as img:
            width, height = img.size
            dhash = difference_hash(img)
    except Exception as exc:  # corrupt, truncated or unsupported file
        print(f"  skipped (cannot read): {path} ({exc})", file=sys.stderr)
        return None
    return ImageInfo(path, path.stat().st_size, width, height, dhash, sha256_of(path))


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
                    yield members[a], members[b]


def find_groups(images, threshold):
    """Group images whose dHash differs by at most `threshold` bits.

    Grouping is transitive (A~B and B~C puts A, B, C together), which is what
    you want for chains of resized copies.
    """
    parent = list(range(len(images)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in candidate_pairs(images, threshold):
        if hamming(images[i].dhash, images[j].dhash) <= threshold:
            parent[root(i)] = root(j)

    buckets = {}
    for i, img in enumerate(images):
        buckets.setdefault(root(i), []).append(img)
    return [sorted(g, key=best_first) for g in buckets.values() if len(g) > 1]


def report(groups, folder):
    extras = 0
    for number, group in enumerate(groups, 1):
        keep = group[0]
        print(f"\nGroup {number}:")
        for index, img in enumerate(group):
            if index == 0:
                tag = "KEEP"
            elif img.sha256 == keep.sha256:
                tag = "dupe (identical file)"
            else:
                tag = "dupe (similar image)"
            name = img.path.relative_to(folder)
            print(f"  {tag:<22} {name}  {img.width}x{img.height}  {img.size_bytes / 1024:,.0f} KB")
        extras += len(group) - 1
    return extras


def move_extras(groups, folder, dest):
    moved = 0
    for group in groups:
        for img in group[1:]:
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
    return sorted(p for p in candidates if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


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
        help="move the extra copies into DIR instead of only reporting them",
    )
    args = parser.parse_args()

    folder = args.folder.expanduser().resolve()
    if not folder.is_dir():
        parser.error(f"not a folder: {folder}")
    if not 0 <= args.threshold <= 64:
        parser.error("--threshold must be between 0 and 64")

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
        print("Report only - nothing was moved. Add --move-to DIR to move the extra copies.")
        return

    moved = move_extras(groups, folder, dest)
    print(f"Moved {moved} file(s) to {dest}. The KEEP copy of each group stayed in place.")


if __name__ == "__main__":
    main()
