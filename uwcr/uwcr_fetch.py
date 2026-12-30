"""Download only the members of the remote UWCR zip that a folder name selects, check size and CRC, keep finished files.
Usage: python uwcr/uwcr_fetch.py INDEX.csv OUT_DIR text_labels|radar_raw_frame [RUN ...]"""

import csv
import struct
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from uwcr_index import get

idx, out, kind, runs = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
R = sorted(
    (int(r["offset"]), int(r["csize"]), int(r["size"]), int(r["method"]), int(r["crc"]), r["name"])
    for r in csv.DictReader(open(idx, encoding="utf-8"))
)
GAP, CHUNK = 400, 32_000_000


def target(name):
    p = PurePosixPath(name)
    assert not p.is_absolute() and ".." not in p.parts, name
    return out.joinpath(*p.parts[1:])


def block(rows):
    a = rows[0][0]
    b = rows[-1][0] + rows[-1][1] + 30 + 2 * len(rows[-1][5]) + 200
    for k in range(6):
        try:
            d = get(a, min(b, 15798165115))
            break
        except Exception:
            if k == 5:
                raise
            time.sleep(5 * 2**k)
    for off, cs, sz, m, crc, name in rows:
        h = d[off - a : off - a + 30]
        assert h[:4] == b"PK\x03\x04", name
        n, x = struct.unpack("<HH", h[26:30])
        s = off - a + 30 + n + x
        c = d[s : s + cs]
        assert len(c) == cs, name
        c = zlib.decompress(c, -15) if m == 8 else c
        assert m in (0, 8) and len(c) == sz and zlib.crc32(c) == crc, name
        t = target(name)
        t.parent.mkdir(parents=True, exist_ok=True)
        q = t.with_suffix(".part")
        q.write_bytes(c)
        q.replace(t)
    return sum(r[2] for r in rows)


want = [r for r in R if f"/{kind}/" in r[5] and (not runs or r[5].split("/")[1] in runs)]
want = [r for r in want if not (target(r[5]).exists() and target(r[5]).stat().st_size == r[2])]
blocks = []
for r in want:
    if blocks and r[0] - (blocks[-1][-1][0] + blocks[-1][-1][1]) < GAP and r[0] + r[1] - blocks[-1][0][0] < CHUNK:
        blocks[-1].append(r)
    else:
        blocks.append([r])
t0, n = time.time(), 0
with ThreadPoolExecutor(3) as ex:
    for i, k in enumerate(ex.map(block, blocks), 1):
        n += k
        if i % 20 == 0 or i == len(blocks):
            print(f"{i}/{len(blocks)} blocks {n / 1e9:.2f} GB {time.time() - t0:.0f} s", flush=True)
print("done", len(want), "files")
