"""Are radar misses real, or did the point just fall outside a small box? (nuScenes keyframe radar)

For every row of miss_table.npz: bird's-eye distance from the box edge to the nearest radar point.
A point counts only for the annotated box (any category) it is closest to. The same count at an empty
place at the same range (box shifted sideways) gives the chance rate of picking up clutter.
Run:  python -I scripts/check_miss_box_tolerance.py <meta v1.0-trainval> <radar dir> <miss_table.npz> <out.npz>
"""
import glob
import json
import sys
import tarfile
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

ROOT, RADAR, TABLE, OUT = sys.argv[1:5]
TOL = (0.0, 0.25, 0.5, 1.0)
SHIFT = 4.0                                    # m, sideways displacement of the empty control box


def stream(name, keep):
    buf = []
    for line in open(f"{ROOT}/{name}.json", encoding="utf8"):
        if line.startswith("{"):
            buf = ["{"]
        elif line.startswith("}"):
            txt = "".join(buf) + "}"
            if keep(txt):
                yield json.loads(txt)
        else:
            buf.append(line)


def rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_pcd(b):
    k = b.index(b"DATA binary\n") + len(b"DATA binary\n")
    h = {l.split()[0]: l.split()[1:] for l in b[:k].decode().splitlines() if l and l[0] != "#"}
    dt = np.dtype([(f, {"F": "f", "I": "i", "U": "u"}[t] + s) for f, s, t in zip(h["FIELDS"], h["SIZE"], h["TYPE"])])
    a = np.frombuffer(b, dt, int(h["POINTS"][0]), k)
    p = np.c_[a["x"], a["y"], a["z"]].astype(float)
    return p[np.isfinite(p).all(1)]


def edge_dist(P, B):
    """Distance of points P (n,2) to rectangles B (m; x,y,l,w,yaw), 0 inside -> (n,m)."""
    d = P[:, None] - B[None, :, :2]
    c, s = np.cos(B[:, 4]), np.sin(B[:, 4])
    u = np.abs(d[..., 0] * c + d[..., 1] * s) - B[:, 2] / 2
    v = np.abs(-d[..., 0] * s + d[..., 1] * c) - B[:, 3] / 2
    return np.hypot(np.maximum(u, 0), np.maximum(v, 0))


def work(a):
    tar, info, boxes = a
    pts = defaultdict(list)
    with tarfile.open(tar, "r|gz") as t:
        for m in t:
            if m.name in info:
                smp, Rs, ts, Re, te = info[m.name]
                p = read_pcd(t.extractfile(m).read())
                pts[smp].append(((p @ Rs.T + ts) @ Re.T + te)[:, :2])
    out = []
    for smp, l in pts.items():
        if smp not in boxes:
            continue
        ids, B, ego = boxes[smp]
        P = np.concatenate(l)
        r = np.full((len(ids), 2 + 2 * len(TOL)), np.nan)
        D = edge_dist(P, B) if len(P) else np.full((1, len(B)), 1e9)
        own = np.where(np.arange(len(B)) == D.argmin(1)[:, None], D, np.inf)
        r[:, 0], r[:, 1] = len(l), D.min(0)
        for k, x in enumerate(TOL):
            r[:, 2 + k] = (own <= x).sum(0)
        # empty control: same box, moved sideways at (nearly) constant range, kept only if clear of all boxes
        los = B[:, :2] - ego
        n = np.c_[-los[:, 1], los[:, 0]] / np.maximum(np.hypot(*los.T), 1e-6)[:, None]
        C = B.copy()
        C[:, :2] += n * (SHIFT + B[:, 2:3] / 2) * np.where(np.arange(len(B)) % 2, 1, -1)[:, None]
        gap = np.hypot(*(C[:, None, :2] - B[None, :, :2]).transpose(2, 0, 1)) - np.hypot(C[:, 2], C[:, 3])[:, None] / 2 - np.hypot(B[:, 2], B[:, 3])[None] / 2
        E = edge_dist(P, C) if len(P) else np.full((1, len(B)), 1e9)
        for k, x in enumerate(TOL):
            r[:, 2 + len(TOL) + k] = np.where(gap.min(1) > 1.0, (E <= x).sum(0), np.nan)
        out.append((np.array(ids), r))
    return out


if __name__ == "__main__":
    cal = {c["token"]: (rot(c["rotation"]), np.array(c["translation"])) for c in json.load(open(f"{ROOT}/calibrated_sensor.json"))}
    sd = [(r["filename"], r["sample_token"], r["ego_pose_token"], r["calibrated_sensor_token"])
          for r in stream("sample_data", lambda t: '"samples/' in t and ("samples/RADAR" in t or "samples/LIDAR" in t))]
    want = {x[2] for x in sd}
    pose = {r["token"]: (rot(r["rotation"]), np.array(r["translation"])) for r in stream("ego_pose", lambda t: True) if r["token"] in want}
    info = {f: (s, *cal[c], *pose[e]) for f, s, e, c in sd if "RADAR" in f}
    ego = {s: pose[e][1][:2] for f, s, e, c in sd if "LIDAR" in f}

    cat = {c["token"]: c["name"] for c in json.load(open(f"{ROOT}/category.json"))}
    inst = {i["token"]: cat[i["category_token"]] for i in json.load(open(f"{ROOT}/instance.json"))}
    skip = ("stroller", "wheelchair", "personal_mobility")
    in_table = lambda n: n in ("vehicle.car", "vehicle.bicycle") or (n.startswith("human.pedestrian") and n.split(".")[-1] not in skip)
    tab = dict(np.load(TABLE))
    boxes, row, nr = defaultdict(lambda: ([], [])), 0, []
    for a in json.load(open(f"{ROOT}/sample_annotation.json")):
        q = a["rotation"]
        yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        i = -1
        if in_table(inst[a["instance_token"]]):
            i, row = row, row + 1
            nr.append(a["num_radar_pts"])
        b = boxes[a["sample_token"]]
        b[0].append(i)
        b[1].append((*a["translation"][:2], a["size"][1], a["size"][0], yaw))
    assert (np.array(nr) == tab["nr"]).all(), "row order differs from the miss table"
    boxes = {s: (i, np.array(b), ego[s]) for s, (i, b) in boxes.items()}
    tars = sorted(glob.glob(f"{RADAR}/*_blobs_radar.tgz"))
    res = np.full((row, 2 + 2 * len(TOL)), np.nan)
    with Pool(min(10, len(tars))) as po:
        for o in po.imap_unordered(work, [(t, info, boxes) for t in tars]):
            for ids, r in o:
                k = ids >= 0
                res[ids[k]] = r[k]
    tab["n_radar"], tab["dmin"] = res[:, 0], res[:, 1]
    for k, x in enumerate(TOL):
        tab[f"hit{x:g}"], tab[f"ctl{x:g}"] = res[:, 2 + k], res[:, 2 + len(TOL) + k]
    np.savez_compressed(OUT, **tab)

    ok = (tab["range"] <= 50) & (tab["nl"] >= 5) & (tab["n_radar"] == 5)
    print(f"rows {ok.sum()} with all 5 radars, of {((tab['range'] <= 50) & (tab['nl'] >= 5)).sum()}")
    a, b = tab["nr"][ok] == 0, tab["hit0"][ok] == 0
    print(f"check against the dataset's own count: same miss verdict {np.mean(a == b):.4f}")
    for c, n in enumerate(("pedestrian", "cyclist", "car")):
        k = ok & (tab["cls"] == c)
        v = k & np.isfinite(tab["ctl0"])
        print(f"{n:10s} dataset miss {np.mean(tab['nr'][k] == 0):.3f} | " + " | ".join(
            f"tol {x:g} m: miss {np.mean(tab[f'hit{x:g}'][k] == 0):.3f}, empty-place hit {np.mean(tab[f'ctl{x:g}'][v] > 0):.3f}" for x in TOL))
