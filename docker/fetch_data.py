"""Download the weights and the NYUCAD test set and lay them out for test.py.

Usage: python docker/fetch_data.py <data dir>      (about 1.05 GB, no login)

test.py reads three files per sample: <name>.bin (labels and camera pose),
<name>.png (depth) and <name>.npz (the array "tsdf"). The Google Drive archive
of the README holds only <name>_voxels.npz, the authors' preprocessed arrays.
The .bin and .png files come from SSCNet, the origin of the data named in the
README (only the NYUCADtest folder is read, with HTTP range requests); the
.npz is written from the authors' array "tsdf_hr".

The released checkpoint was saved from nn.DataParallel ("module." before every
name), which test.py does not load. PALNet_weights.pth.tar is a copy of it with
the same tensors and that prefix removed.
"""
import hashlib
import os
import sys
import zipfile

import numpy as np
import torch

try:
    from urllib.request import Request, urlopen
except ImportError:
    from urllib2 import Request, urlopen

DRIVE = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
WEIGHTS = ("PALNet_weights_NYUCAD.pth.tar", "1FjVYYwfGd2locP6SU6SkZ2owzUgQ6X3P", 903482,
           "994deb89f8f2fef3b699378f561b3e662cb206d464a09472b5057aad5f4a250a")
ARCHIVE = ("NYUCADtest_npz.zip", "1ygk9_Aw_8YeKLelC058G0JGQUg-pwyXi", 977250217,
           "eca30846b8f0794c4b7d364e747af8c0ac6f43efccd376d84ddc89d7ed5b1bac")
SSCNET = "https://sscnet.cs.princeton.edu/sscnet_release/data/depthbin_eval.zip"
SSCNET_SIZE = 1186708784
BLOCK = 1 << 22


def read_range(url, first, last):
    request = Request(url, headers={"Range": "bytes={}-{}".format(first, last)})
    for attempt in range(5):
        try:
            data = urlopen(request, timeout=120).read()
        except IOError as error:
            print("retry {}: {}".format(attempt + 1, error))
            continue
        if len(data) == last - first + 1:
            return data
    sys.exit("download failed: " + url)


class RemoteFile(object):
    """Read-only file on an HTTP server, fetched in blocks (for zipfile)."""

    def __init__(self, url, size):
        self.url, self.size, self.position = url, size, 0
        self.number, self.block = None, b""

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def read(self, count=-1):
        end = self.size if count is None or count < 0 else min(self.size, self.position + count)
        parts = []
        while self.position < end:
            number = self.position // BLOCK
            if number != self.number:
                first = number * BLOCK
                self.block = read_range(self.url, first, min(first + BLOCK, self.size) - 1)
                self.number = number
            start = self.position - number * BLOCK
            part = self.block[start:start + end - self.position]
            parts.append(part)
            self.position += len(part)
        return b"".join(parts)


def download(out, name, file_id, size, expected):
    path = os.path.join(out, name)
    have = os.path.getsize(path) if os.path.exists(path) else 0
    if have < size:
        print("downloading {} ({:.0f} MB)".format(name, size / 1e6))
        with open(path, "ab") as stream:
            for first in range(have, size, 8 * BLOCK):
                stream.write(read_range(DRIVE.format(file_id), first, min(first + 8 * BLOCK, size) - 1))
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        sys.exit("wrong checksum: " + path)
    print("ok " + name)
    return path


def strip_prefix(source, target):
    weights = torch.load(source, map_location="cpu")["state_dict_G"]
    prefix = "module."
    if not all(name.startswith(prefix) for name in weights):
        sys.exit("unexpected names in " + source)
    torch.save({"state_dict_G": type(weights)((name[len(prefix):], value) for name, value in weights.items())},
               target)


def main():
    out = sys.argv[1]
    test_dir = os.path.join(out, "NYUCADtest")
    if not os.path.isdir(test_dir):
        os.makedirs(test_dir)
    strip_prefix(download(out, *WEIGHTS), os.path.join(out, "PALNet_weights.pth.tar"))
    archive_path = download(out, *ARCHIVE)

    print("reading NYUCADtest from the SSCNet archive (45 MB)")
    with zipfile.ZipFile(RemoteFile(SSCNET, SSCNET_SIZE)) as archive:
        members = [m for m in archive.infolist()
                   if m.filename.startswith("depthbin/NYUCADtest/") and not m.filename.endswith("/")]
        for member in sorted(members, key=lambda m: m.header_offset):
            target = os.path.join(test_dir, os.path.basename(member.filename))
            if not os.path.exists(target) or os.path.getsize(target) != member.file_size:
                data = archive.read(member)
                with open(target, "wb") as stream:
                    stream.write(data)

    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.namelist():
            if not member.endswith("_voxels.npz"):
                continue
            target = os.path.join(test_dir, os.path.basename(member).replace("_voxels.npz", ".npz"))
            if os.path.exists(target):
                continue
            with archive.open(member) as stream, open(target + ".part", "wb") as copy:
                copy.write(stream.read())
            with np.load(target + ".part") as arrays:
                tsdf = arrays["tsdf_hr"]
            os.remove(target + ".part")
            np.savez_compressed(target, tsdf=tsdf)

    names = os.listdir(test_dir)
    for extension in (".bin", ".png", ".npz"):
        print("{} {} files".format(len([n for n in names if n.endswith(extension)]), extension))


if __name__ == "__main__":
    main()
