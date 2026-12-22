"""
Are nuScenes radar misses, and their persistence, caused by the 125-point limit of the radar list?

Stage 1: number of points and range of the farthest point of every radar keyframe file
  python scripts/check_point_limit.py read <radar tgz dir>
Stage 2: each box gets the radar whose boresight is closest; miss rates and rho with and without full lists
  python scripts/check_point_limit.py <v1.0-trainval dir> <miss_table_tol.npz>
The table comes from scripts/check_miss_box_tolerance.py. Intermediate file: outputs/sat_frames.npz.
"""
import glob, json, os, re, sys, tarfile
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.paths import OUT as H
os.makedirs(H, exist_ok=True)
S = ["RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT", "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT"]


def work(tar):
    out = []
    with tarfile.open(tar, "r|gz") as t:
        for m in t:
            if m.name.startswith("samples/") and m.name.endswith(".pcd"):
                b = t.extractfile(m).read(); k = b.index(b"DATA binary\n") + 12; n = int(re.search(rb"POINTS (\d+)", b)[1])
                a = np.frombuffer(b, np.dtype([("x", "<f4"), ("y", "<f4"), ("r", "V35")]), n, k); r = np.hypot(a["x"], a["y"]); r = r[np.isfinite(r)]
                out.append((m.name, n, r.max() if len(r) else 0, np.mean(np.diff(r) >= 0) if len(r) > 1 else np.nan))
    return out


if __name__ == "__main__" and "read" in sys.argv:
    from multiprocessing import Pool
    with Pool(8) as po:
        R = [x for o in po.imap_unordered(work, sorted(glob.glob(f"{sys.argv[2]}/*.tgz"))) for x in o]
    np.savez(f"{H}/sat_frames.npz", f=np.array([x[0] for x in R]), v=np.array([x[1:] for x in R], float)); print("files", len(R)); sys.exit()

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    MD, TABLE = sys.argv[1:3]
    import measure_miss_persistence as M
    z = np.load(TABLE); ok = (z["range"] <= 50) & (z["nl"] >= 5) & (z["n_radar"] == 5); d = {k: z[k][ok] for k in z.files}
    q = np.load(f"{H}/sat_frames.npz"); sc = {s["token"]: i for i, s in enumerate(json.load(open(f"{MD}/scene.json")))}
    smp = {s["token"]: (sc[s["scene_token"]], round(s["timestamp"] / 1e6, 3)) for s in json.load(open(f"{MD}/sample.json"))}
    f2s, cal, buf = {}, {}, []
    for line in open(f"{MD}/sample_data.json", encoding="utf8"):
        if line.startswith("{"): buf = []
        elif line.startswith("}"):
            x = "".join(buf)
            if '"samples/RADAR' in x: r = json.loads("{" + x + "}"); f2s[r["filename"]] = r["sample_token"]; cal[r["filename"].split("/")[1]] = r["calibrated_sensor_token"]
        else: buf.append(line)
    cs = {c["token"]: c for c in json.load(open(f"{MD}/calibrated_sensor.json"))}
    yaw = lambda q: np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    pos = np.array([cs[cal[s]]["translation"][:2] for s in S]); th = np.array([yaw(cs[cal[s]]["rotation"]) for s in S]); print("boresight deg", dict(zip(S, np.degrees(th).round())))
    T = {}
    for f, v in zip(q["f"], q["v"]): T.setdefault(smp[f2s[f]], np.full((5, 3), np.nan))[S.index(f.split("/")[1])] = v
    A = np.array([T.get((int(a), round(b, 3)), np.full((5, 3), np.nan)) for a, b in zip(d["scene"], d["t"])]); print("boxes matched to frames", np.isfinite(A[:, 0, 0]).mean().round(4))
    for i, s in enumerate(S): v = q["v"][[f.split("/")[1] == s for f in q["f"]]]; print(f"{s:18s} full {np.mean(v[:, 0] >= 125):.3f} | points in order of range {np.nanmean(v[:, 2]):.2f} | farthest point, full lists: median {np.median(v[v[:, 0] >= 125, 1]):.0f} m, 5% {np.quantile(v[v[:, 0] >= 125, 1], .05):.0f} m")
    B = np.c_[d["range"] * np.cos(d["az"]), d["range"] * np.sin(d["az"])][:, None] - pos; off = np.abs((np.arctan2(B[..., 1], B[..., 0]) - th + np.pi) % (2 * np.pi) - np.pi); w = off.argmin(1); ix = np.arange(len(w))
    n, far, rng_s, off = A[ix, w, 0], A[ix, w, 1], np.hypot(B[ix, w, 0], B[ix, w, 1]), off[ix, w]; full = n >= 125; cut = full & (rng_s > far)
    m = (d["hit0.5"] == 0).astype(int); base = np.c_[d["cls"], d["range"], np.sin(d["az"]), np.cos(d["az"]), np.cos(2 * d["aspect"]), np.abs(np.sin(d["aspect"])), d["vis"], d["w"], d["l"], d["h"], np.log1p(d["nl"]), d["moving"]]
    p0 = M.crossfit(base, m, d["scene"]); p1 = np.clip(M.crossfit(np.c_[base, n, far - rng_s, off, w], m, d["scene"]), 1e-4, 1 - 1e-4)
    from sklearn.metrics import roc_auc_score as auc
    print(f"AUC without / with list state {auc(m, p0):.3f} / {auc(m, p1):.3f}; box beyond the farthest point of a full list: {cut.mean():.3f} of boxes")
    for c, name in enumerate(("pedestrian", "cyclist", "car")):
        k = d["cls"] == c; e = {a: v[k] for a, v in d.items()}; mk, fk, ck = m[k], full[k], cut[k]
        print(f"{name:10s} miss: list full {mk[fk].mean():.3f} (n={fk.sum()}), not full {mk[~fk].mean():.3f} (n={(~fk).sum()}), beyond last point {mk[ck].mean() if ck.any() else np.nan:.3f}")
        for lag in (1, 10):
            i, j = M.pairs(e, lag); u = ~fk[i] & ~fk[j]; F = lambda p, a, b: "%.2f [%.2f, %.2f]" % M.estimate(mk, np.clip(p[k], 1e-4, 1 - 1e-4), e, a, b)
            print(f"   lag {lag*.5:3.1f} s rho: covariates only {F(p0, i, j)} | plus list state {F(p1, i, j)} | both lists not full {F(p1, i[u], j[u])} (pairs {u.sum()})")
