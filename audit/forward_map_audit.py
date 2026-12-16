"""Independent audit of the forward-map ambiguity analysis (05_Analysis.ipynb, Section 6.3).

Added Dec 2026 as a check on the finished study. It changes no notebook, result
or checkpoint. It loads the simulator, model and scoring code straight from
05_Analysis.ipynb (exec of those cells), so it tests the code as committed.

Run from the repository root:  python audit/forward_map_audit.py
Needs numpy, pandas, torch, scikit-learn. CPU is enough (about a minute).
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = json.load(open(os.path.join(REPO, "05_Analysis.ipynb")))


def cell(i):
    return "".join(NB["cells"][i]["source"])


# ---- 1. Simulator and sensors, exactly as committed ---------------------------
ns = {}
exec(cell(6), ns)  # MTSS simulator
SimulatorConfig, TimeSeriesSimulator, SourceType = (
    ns["SimulatorConfig"], ns["TimeSeriesSimulator"], ns["SourceType"])
df = pd.read_fwf(os.path.join(REPO, "L058.txt"),
                 names=["Station", "Lshell", "M_Lat", "M_Lon", "G_lat", "G_lon"],
                 skiprows=1).sort_values("Station")
R = 6371.0
la, lo = np.radians(df.G_lat), np.radians(df.G_lon)
S = np.c_[R * np.cos(la) * np.cos(lo), R * np.cos(la) * np.sin(lo), R * np.sin(la)]

# ---- 2. Re-run Section 6.3 as written ------------------------------------------
g = dict(ns)
g["sensors_xyz_locations"] = S
exec(cell(30).split("# ── Figure")[0], g)  # prints the committed result
sim, NF = g["_sim"], g["NOISE_FLOOR"]
A_all, pinv_all, a_all, aa = g["A_all"], g["pinv_all"], g["a_all"], g["aa"]
LO, HI = 1e12, 1e14


def shell(n, rng):
    v = rng.standard_normal((n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v * rng.uniform(R + 800, R + 3100, n)[:, None]


def fractions(stype, B, scale=1.0):
    """Three versions of 'fraction of the shell consistent with reading B'.

    as_written        : the notebook's test (least-squares strength must lie in the prior)
    residual_only     : residual below the noise floor, any strength
    feasible_in_prior : some strength inside the prior reaches the noise floor
                        (least-squares strength clipped into the prior; an upper
                        bound on the constrained minimum residual)
    """
    lo, hi = LO * scale, HI * scale
    if stype == SourceType.DIPOLE:
        M = np.einsum("jab,b->ja", pinv_all, B)
        res = np.linalg.norm(B - np.einsum("jfa,ja->jf", A_all, M), axis=1)
        s = np.linalg.norm(M, axis=1)
        Mc = M * (np.clip(s, lo, hi) / np.maximum(s, 1e-300))[:, None]
        resc = np.linalg.norm(B - np.einsum("jfa,ja->jf", A_all, Mc), axis=1)
    else:
        q = (a_all @ B) / aa
        res = np.linalg.norm(B - q[:, None] * a_all, axis=1)
        s = np.abs(q)
        resc = np.linalg.norm(B - np.clip(q, lo, hi)[:, None] * a_all, axis=1)
    return {"as_written": ((res < NF) & (s >= lo) & (s <= hi)).mean(),
            "residual_only": (res < NF).mean(),
            "feasible_in_prior": (resc < NF).mean()}


def run(stype, n=300, scale=1.0, seed=5):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        p0 = shell(1, rng)[0]
        d = rng.standard_normal(3)
        d /= np.linalg.norm(d)
        B = sim.compute_fields(p0, d * rng.uniform(LO, HI) * scale, stype)
        f = fractions(stype, B, scale)
        f["snr"] = np.linalg.norm(B) / NF
        f["no_source_fits"] = float(np.linalg.norm(B) < NF)
        rows.append(f)
    return pd.DataFrame(rows)


print("\n=== Audit A: Section 6.3 variants (300 references each) ===")
cases = [("monopole", SourceType.MONOPOLE, 1), ("dipole", SourceType.DIPOLE, 1)]
cases += [(f"dipole, moment x{k}", SourceType.DIPOLE, k) for k in (10, 100, 1000, 4000, 10000)]
rows = []
for name, st, k in cases:
    d = run(st, scale=k)
    rows.append({"case": name, "SNR median": d.snr.median(),
                 "no-source fits": d.no_source_fits.mean(),
                 "as written (median)": d.as_written.median(),
                 "residual only (median)": d.residual_only.median(),
                 "feasible in prior (median)": d.feasible_in_prior.median(),
                 "feasible in prior (mean)": d.feasible_in_prior.mean()})
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4g}"))

# ---- 2b. Dipole vs monopole at exactly matched SNR (isolates the unknown moment)
cand = g["cand"]
u_c = cand / np.linalg.norm(cand, axis=1, keepdims=True)


def at_snr(stype, target, n=300, seed=11):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        p0 = shell(1, rng)[0]
        d = rng.standard_normal(3)
        d /= np.linalg.norm(d)
        B = sim.compute_fields(p0, d * rng.uniform(LO, HI), stype)
        B = B * (target * NF / np.linalg.norm(B))  # rescale to the exact SNR
        if stype == SourceType.DIPOLE:
            M = np.einsum("jab,b->ja", pinv_all, B)
            res = np.linalg.norm(B - np.einsum("jfa,ja->jf", A_all, M), axis=1)
        else:
            q = np.clip((a_all @ B) / aa, 0, None)
            res = np.linalg.norm(B - q[:, None] * a_all, axis=1)
        ok = res < NF
        u0 = p0 / np.linalg.norm(p0)
        ang = np.degrees(np.arccos(np.clip(u_c[ok] @ u0, -1, 1)))
        rows.append((ok.mean(), ang.max() if ok.any() else np.nan))
    return np.array(rows)


print("\n=== Audit A2: matched SNR, residual test only (300 references each) ===")
print("SNR | mono mean%  width deg | dip mean%  width deg | dip/mono")
for s in (2, 3, 5, 10, 20):
    mo, di = at_snr(SourceType.MONOPOLE, s), at_snr(SourceType.DIPOLE, s)
    print(f"{s:3d} | {mo[:, 0].mean() * 100:6.2f} {np.nanmedian(mo[:, 1]):6.1f} | "
          f"{di[:, 0].mean() * 100:6.2f} {np.nanmedian(di[:, 1]):6.1f} | "
          f"{di[:, 0].mean() / max(mo[:, 0].mean(), 1e-9):.2f}")

# ---- 3. Checkpoints on the seed-123 clean test set -----------------------------
import torch  # noqa: E402
import __main__  # noqa: E402

mg = dict(ns)
for i in (10, 11, 12, 16):
    exec(cell(i), mg)
for k, v in mg.items():  # let torch.load unpickle ModelConfig etc.
    if isinstance(v, type):
        setattr(__main__, k, v)

cfg = SimulatorConfig(sensor_positions=S, magnetic_constant=1e-7,
                      default_moment_range=(1e12, 1e14), noise_std=0.01)
tsim = TimeSeriesSimulator(S, cfg)
np.random.seed(123)  # same procedure as 05_Analysis.ipynb Section 2
pos = []
for _ in range(int(3 * 64000 / 34)):
    v = np.random.randn(3)
    v /= np.linalg.norm(v)
    pos.append(v * np.random.uniform(R + 800, R + 3100))
X, Y = [], []
for p in pos:
    for st in (SourceType.MONOPOLE, SourceType.DIPOLE):
        _, m = tsim.generate_source()
        X.append(tsim.compute_fields(p, m, st))
        Y.append(np.r_[p, [st == SourceType.MONOPOLE, st == SourceType.DIPOLE]])
X, Y = np.array(X), np.array(Y, float)
snr = np.linalg.norm(X, axis=1) / NF

print("\n=== Audit B: checkpoints on the clean test set (n = %d) ===" % len(X))
for e in (1, 2, 3, 4):
    r = mg["evaluate_experiment"](os.path.join(REPO, f"winners/magnetic_model_experiment{e}.pt"),
                                  X, Y, torch.device("cpu"))
    t, dk = r["type_true"], r["dist_km"]
    dip = t == 1
    pr = np.linalg.norm(r["loc_pred_km"][dip], axis=1)
    spread = r["loc_pred_km"][dip].std(0)
    wrong = (t == 0) & (r["type_pred"] == 1)
    print(f"Exp {e}: acc {r['accuracy']:.4f} | monopole median {np.median(dk[t == 0]):,.0f} km"
          f" | dipole median {np.median(dk[dip]):,.0f} km, RMSE {np.sqrt(np.mean(dk[dip] ** 2)):,.0f} km")
    print(f"        dipole predictions: |pred| median {np.median(pr):,.0f} km,"
          f" xyz std {spread.round(0)} km (one fixed point)")
    print(f"        monopoles called dipole: {wrong.sum()}; their SNR median {np.median(snr[wrong]):.3g}"
          f" vs {np.median(snr[(t == 0) & ~wrong]):.3g} for correct; share with SNR<1: {(snr[wrong] < 1).mean():.2f}")

rng = np.random.default_rng(0)
a, b = shell(200000, rng), shell(200000, rng)
c = shell(200000, rng)
c = c / np.linalg.norm(c, axis=1, keepdims=True) * (R + 800)
d_rand, d_inner = np.linalg.norm(a - b, axis=1), np.linalg.norm(c - a, axis=1)
print("\nReference distances (Monte Carlo, 200,000 pairs):")
print(f"  two random shell points   : mean {d_rand.mean():,.0f}  median {np.median(d_rand):,.0f}"
      f"  RMS {np.sqrt(np.mean(d_rand ** 2)):,.0f} km")
print(f"  fixed point at r = 7,171 km: mean {d_inner.mean():,.0f}  median {np.median(d_inner):,.0f}"
      f"  RMS {np.sqrt(np.mean(d_inner ** 2)):,.0f} km")
