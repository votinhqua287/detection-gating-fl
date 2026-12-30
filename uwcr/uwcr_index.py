"""Read the table of contents of the remote UWCR zip by range requests. Usage: python uwcr/uwcr_index.py INDEX.csv"""

import collections
import csv
import io
import sys
import urllib.request
import zipfile

URL = "https://drive.usercontent.google.com/download?id=1OfqXXgoFg6xRYZkRqPJye4cQ29Fomh3l&export=download&confirm=t"
SIZE = 15798165115


def get(a, b):
    r = urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b - 1}"}), timeout=60)
    assert r.status == 206, r.status
    d = r.read()
    assert len(d) == b - a
    return d


class Tail(io.RawIOBase):
    """Seekable view of the remote file that keeps only its last part in memory."""

    def __init__(self, n):
        self.a, self.d, self.p = SIZE - n, get(SIZE - n, SIZE), 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.p

    def seek(self, o, w=0):
        self.p = o + (0, self.p, SIZE)[w]
        return self.p

    def read(self, n=-1):
        n = SIZE - self.p if n < 0 else n
        assert self.p >= self.a, "tail too short"
        d = self.d[self.p - self.a : self.p - self.a + n]
        self.p += len(d)
        return d


if __name__ == "__main__":
    z = zipfile.ZipFile(Tail(24_000_000))
    L = [i for i in z.infolist() if not i.is_dir()]
    with open(sys.argv[1], "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(("name", "offset", "csize", "size", "method", "crc"))
        w.writerows((i.filename, i.header_offset, i.compress_size, i.file_size, i.compress_type, i.CRC) for i in L)
    k = collections.defaultdict(lambda: [0, 0, 0])
    s = collections.defaultdict(collections.Counter)
    for i in L:
        p = i.filename.split("/")
        e = p[-2] if len(p) > 1 else "."
        k[e, p[-1].rsplit(".", 1)[-1]][0] += 1
        k[e, p[-1].rsplit(".", 1)[-1]][1] += i.compress_size
        k[e, p[-1].rsplit(".", 1)[-1]][2] += i.file_size
        s["/".join(p[:-2])][e] += 1
    for a, b in k.items():
        print(a, b[0], f"{b[1] / 1e9:.2f} GB zipped {b[2] / 1e9:.2f} GB")
    print(len(s), "folders")
    [print(a, dict(b)) for a, b in sorted(s.items())]
