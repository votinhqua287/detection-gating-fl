"""Compact per-annotation table for the radar-miss measurement (nuScenes trainval metadata).

One row per annotated 3-D box of a car, pedestrian or bicycle at a 2 Hz keyframe.
Run:  python -I scripts/build_nuscenes_miss_table.py <v1.0-trainval dir> <out.npz>
"""
import json
import sys

import numpy as np

ROOT, OUT = sys.argv[1], sys.argv[2]
load = lambda n: json.load(open(f"{ROOT}/{n}.json", encoding="utf8"))


def stream(name, keep):
    """Yield records of a pretty-printed table without loading the whole file."""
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


ego_of = {}                                   # sample token -> ego pose token
for r in stream("sample_data", lambda t: "samples/LIDAR_TOP/" in t):
    ego_of[r["sample_token"]] = r["ego_pose_token"]
want = set(ego_of.values())
pose = {}
for r in stream("ego_pose", lambda t: True):
    if r["token"] in want:
        pose[r["token"]] = (r["translation"], r["rotation"])
assert len(pose) == len(want), (len(pose), len(want))

samples = {s["token"]: s for s in load("sample")}
scenes = {s["token"]: i for i, s in enumerate(load("scene"))}
cat = {c["token"]: c["name"] for c in load("category")}
inst = {}
for i, r in enumerate(load("instance")):
    inst[r["token"]] = (i, cat[r["category_token"]])
attr = {a["token"]: a["name"] for a in load("attribute")}


def cls(name):
    if name == "vehicle.car":
        return 2
    if name == "vehicle.bicycle":
        return 1
    if name.startswith("human.pedestrian") and name.split(".")[-1] not in ("stroller", "wheelchair", "personal_mobility"):
        return 0
    return -1


yaw = lambda q: np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
rows = []
for a in load("sample_annotation"):
    k, name = inst[a["instance_token"]]
    c = cls(name)
    if c < 0:
        continue
    s = samples[a["sample_token"]]
    t, q = pose[ego_of[a["sample_token"]]]
    d = np.array(a["translation"][:2]) - np.array(t[:2])
    bearing = np.arctan2(d[1], d[0])
    at = [attr[x] for x in a["attribute_tokens"]]
    moving = 1 if any(x in ("vehicle.moving", "pedestrian.moving", "cycle.with_rider") for x in at) else 0 if at else -1
    rows.append((scenes[s["scene_token"]], k, s["timestamp"] / 1e6, c, np.hypot(*d),
                 bearing - yaw(q), yaw(a["rotation"]) - bearing, int(a["visibility_token"] or 0),
                 *a["size"], a["num_lidar_pts"], a["num_radar_pts"], moving))
cols = "scene inst t cls range az aspect vis w l h nl nr moving".split()
M = np.array(rows, float)
np.savez_compressed(OUT, **{c: M[:, i] for i, c in enumerate(cols)})
print("rows", len(M), "scenes", len(np.unique(M[:, 0])), "instances", len(np.unique(M[:, 1])),
      "by class ped/cyc/car", [int((M[:, 3] == c).sum()) for c in range(3)])
