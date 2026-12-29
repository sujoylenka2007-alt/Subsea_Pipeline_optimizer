"""
optimum_design.py  -  best diameter and longest pipeline for any flow rate and conditions.
Needs only pipeline_optimizer_v2.py in the same folder.

  python optimum_design.py build                     make the datasets, train the model, draw the charts
  python optimum_design.py ask --Q 25000 --GOR 800   answer one case (direct simulation, no ML)
  python optimum_design.py ask --Q 25000 --L 40      also: smallest diameter that works at 40 km

"Best diameter" = the one that reaches furthest; if several tie (e.g. all reach 100 km), the smallest.
Feasible = P_in <= 120 bar, T_arr >= 25 degC, erosion ratio <= 1, mixture velocity >= 1 m/s.
"""
import argparse, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import qmc
import pipeline_optimizer_v2 as po

OUT = "out"
LIM = dict(P_max=120.0, T_arr_min=25.0, ero_max=1.0, v_min=1.0)          # same as run_pipeline_v2.py
FIXED = dict(gas_sg=0.72, U=4.0, T_sea=4.0, T_in=85.0)
SEABED = dict(n=3, A=60.0)                                               # rolling seabed, as in design_map.py
BASE = dict(GOR=500.0, WC=0.35, API=30.0, P_arr=20.0, riser_H=900.0, dz=150.0)
LEVELS = dict(GOR=[100, 250, 500, 1200, 2500], WC=[0, .2, .35, .6, .9], API=[18, 24, 30, 36, 42],
              P_arr=[10, 15, 20, 35, 50], riser_H=[100, 500, 900, 1200, 1500], dz=[-300, -100, 150, 300, 500])
INPUTS = ["Q"] + list(BASE)
DIAMS = np.array([4, 5, 6, 8, 10, 12, 14, 16, 20, 24], float)
L_MIN, L_MAX = 2.0, 100.0
COARSE = np.append(np.arange(2.0, 100, 4.0), 100.0)                      # 4 km sweep, then 1 km refinement


def run(c, D, L):
    """Simulate designs. c = dict of condition arrays (INPUTS), D and L same length."""
    n = len(D)
    p = {k: np.full(n, v) for k, v in FIXED.items()}
    p.update({k: c[k] for k in INPUTS if k != "dz"}, D_in=D, L_km=L)
    z = po.make_profile(c["dz"], np.full(n, SEABED["A"]), np.full(n, float(SEABED["n"])), np.zeros(n))
    return po.simulate(p, z)


def checks(r):
    return {"backpressure": r["P_in"] > LIM["P_max"], "arrival T": r["T_arr"] < LIM["T_arr_min"],
            "erosion": r["ero_ratio"] > LIM["ero_max"], "low velocity": r["v_min"] < LIM["v_min"]}


def ok_of(r):
    return ~np.logical_or.reduce(list(checks(r).values()))


def names_of(r, i):
    return "+".join(k for k, v in checks(r).items() if v[i]) or "OK"


def solve(sc):
    """sc: DataFrame of scenarios (INPUTS). Returns longest feasible length per diameter and the optimum."""
    n, nd = len(sc), len(DIAMS)
    rep = {k: np.repeat(sc[k].to_numpy(float), nd) for k in INPUTS}      # one row per (scenario, diameter)
    D = np.tile(DIAMS, n)
    m = len(D)

    def sweep(idx, L):                                                   # L: (len(idx), k) lengths
        k = L.shape[1]
        r = run({key: np.repeat(v[idx], k) for key, v in rep.items()}, np.repeat(D[idx], k), L.ravel())
        return ok_of(r).reshape(len(idx), k)

    ok = sweep(np.arange(m), np.tile(COARSE, (m, 1)))
    reach = np.where(ok, COARSE, 0.0).max(1)
    idx = np.where(reach < L_MAX)[0]                                     # refine above the last coarse hit
    start = np.where(reach[idx] > 0, reach[idx], np.nan)
    idx, start = idx[~np.isnan(start)], start[~np.isnan(start)]
    if len(idx):
        fine = np.minimum(start[:, None] + np.arange(1.0, 4.0), L_MAX)
        reach[idx] = np.maximum(reach[idx], np.where(sweep(idx, fine), fine, 0).max(1))
    reach = reach.reshape(n, nd)

    out = sc[INPUTS].reset_index(drop=True).copy()
    for j, d in enumerate(DIAMS):
        out[f"reach_km_{d:.0f}in"] = reach[:, j]
    best = reach.max(1)
    out["best_D_in"] = np.where(best > 0, DIAMS[reach.argmax(1)], np.nan)
    out["best_reach_km"] = best
    out["n_feasible_diameters"] = (reach > 0).sum(1)
    # which limit stops the best diameter going 1 km further
    lim = np.array(["no feasible size"] * n, dtype=object)
    lim[best >= L_MAX] = "not reached by 100 km"
    i = np.where((best > 0) & (best < L_MAX))[0]
    if len(i):
        r = run({k: sc[k].to_numpy(float)[i] for k in INPUTS}, out.best_D_in.to_numpy()[i], best[i] + 1)
        lim[i] = [names_of(r, a) for a in range(len(i))]
    out["limit_beyond_reach"] = lim
    return out


def solve_parallel(sc, chunk=200):
    parts = [sc.iloc[i:i + chunk] for i in range(0, len(sc), chunk)]
    with Pool(os.cpu_count()) as pool:
        return pd.concat(pool.map(solve, parts), ignore_index=True)


# ------------------------------------------------------------------ datasets
def one_at_a_time():
    """30 flow rates; each input moved alone, others at BASE."""
    rows = []
    for q in np.geomspace(2000, 60000, 30):                              # same rates as design_reach_by_rate
        rows.append(dict(varied="base", Q=q, **BASE))
        for name, vals in LEVELS.items():
            rows += [dict(varied=name, Q=q, **{**BASE, name: float(v)}) for v in vals if v != BASE[name]]
    sc = pd.DataFrame(rows)
    res = solve_parallel(sc)
    res.insert(0, "varied", sc.varied)
    return res


def combined(n=20000, seed=11):
    """All inputs varied together (Latin hypercube)."""
    rng = dict(Q=(2000, 60000, True), GOR=(50, 2500, True), WC=(0, .9, False), API=(18, 42, False),
               P_arr=(10, 60, False), riser_H=(100, 1500, False), dz=(-300, 500, False))
    u = qmc.LatinHypercube(d=len(INPUTS), seed=seed).random(n)
    sc = pd.DataFrame({k: (np.exp(np.log(lo) + u[:, i] * np.log(hi / lo)) if lg else lo + u[:, i] * (hi - lo))
                       for i, (k, (lo, hi, lg)) in enumerate((k, rng[k]) for k in INPUTS)})
    return solve_parallel(sc)


# ------------------------------------------------------------------ ML optimizer
def long_features(sc):
    nd = len(DIAMS)
    f = pd.DataFrame({k: np.repeat(sc[k].to_numpy(float), nd) for k in INPUTS})
    f["D_in"] = np.tile(DIAMS, len(sc))
    f["vel_idx"] = f.Q / f.D_in ** 2
    f["gas_idx"] = f.Q * (1 - f.WC) * f.GOR / (f.P_arr * f.D_in ** 2)
    f["fric_idx"] = f.Q ** 2 / f.D_in ** 5
    rho = (1 - f.WC) * 999 * 141.5 / (131.5 + f.API) + f.WC * 1020
    f["head_bar"] = rho * 9.81 * (f.riser_H + f.dz) / 1e5
    return f


def train(df):
    from sklearn.ensemble import HistGradientBoostingClassifier as HGC
    cols = [f"reach_km_{d:.0f}in" for d in DIAMS]
    idx = np.random.default_rng(0).permutation(len(df))
    tr, te = df.iloc[idx[:int(.8 * len(df))]], df.iloc[idx[int(.8 * len(df)):]]
    X, y = long_features(tr), tr[cols].to_numpy().ravel()
    kw = dict(max_iter=1500, learning_rate=0.06, max_leaf_nodes=127, random_state=0)
    clf = HGC(**kw).fit(X, y > 0)                                        # is this size usable at all?
    reg = po.HGB(**kw).fit(X[y > 0], y[y > 0])                           # if so, how far?
    Xt = long_features(te)
    pred = np.where(clf.predict(Xt), np.clip(np.round(reg.predict(Xt)), L_MIN, L_MAX), 0).reshape(len(te), -1)
    true = te[cols].to_numpy()
    has_t, has_p = true.max(1) > 0, pred.max(1) > 0
    both = has_t & has_p
    jt, jp = true.argmax(1), pred.argmax(1)
    got = true[np.arange(len(te)), jp]                                   # real reach of the recommended size
    m = {"test scenarios": len(te),
         "feasible/none call correct %": 100 * (has_t == has_p).mean(),
         "best diameter exact %": 100 * (jt == jp)[both].mean(),
         "best diameter within one size %": 100 * (np.abs(jt - jp) <= 1)[both].mean(),
         "max length mean error km": np.abs(pred.max(1) - true.max(1))[both].mean(),
         "max length median error km": np.median(np.abs(pred.max(1) - true.max(1))[both]),
         "recommended size not actually usable %": 100 * (got[both] == 0).mean(),
         "reach lost by following the model, mean km": (true.max(1) - got)[both].mean()}
    return m


# ------------------------------------------------------------------ charts
def charts(oat):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    titles = dict(GOR="Gas-oil ratio (scf/STB)", WC="Water cut (fraction)", API="Oil gravity (API)",
                  P_arr="Arrival pressure (bar)", riser_H="Riser height (m)", dz="Seabed rise (+) or fall (-) (m)")
    for col, ylab, fname, head in (("best_reach_km", "Longest pipeline (km)", "chart8_inputs_vs_max_length.png",
                                    "Longest feasible pipeline with the best diameter"),
                                   ("best_D_in", "Best diameter (in)", "chart9_inputs_vs_best_diameter.png",
                                    "Diameter that reaches furthest")):
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), dpi=150, sharex=True, sharey=True)
        for ax, (name, vals) in zip(axes.ravel(), LEVELS.items()):
            for v, c, ls in zip((vals[0], BASE[name], vals[-1]), ("#2a78d6", "#1baf7a", "#eb6834"), ("-", "--", "-")):
                kind = "base" if v == BASE[name] else name
                s = oat[(oat.varied == kind) & (oat[name] == v)].sort_values("Q")
                ax.plot(s.Q, s[col], color=c, ls=ls, lw=2, marker="o", ms=3, label=f"{v:g}")
            ax.set_title(titles[name], loc="left", fontsize=10)
            ax.legend(fontsize=8, frameon=False)
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator([2000, 5000, 10000, 20000, 60000]))
            ax.xaxis.set_major_formatter(FixedFormatter(["2k", "5k", "10k", "20k", "60k"]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.grid(color="#e6e6e6", lw=.8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        for ax in axes[:, 0]: ax.set_ylabel(ylab)
        for ax in axes[1]: ax.set_xlabel("Total liquid rate (stb/d, log scale)")
        fig.suptitle(f"{head}: one input changed at a time, others at base", x=.01, ha="left", fontsize=12)
        fig.tight_layout()
        fig.savefig(f"{OUT}/{fname}")
        plt.close(fig)


def ask(a):
    sc = pd.DataFrame([{k: float(getattr(a, k)) for k in INPUTS}])
    r = solve(sc).iloc[0]
    print("\nlongest feasible pipeline by diameter (km):")
    for d in DIAMS:
        v = r[f"reach_km_{d:.0f}in"]
        print(f"  {d:>2.0f} in : {'not feasible' if v == 0 else f'{v:.0f}'}")
    if r.best_reach_km == 0:
        print("no diameter is feasible at these conditions")
    else:
        print(f"BEST: {r.best_D_in:.0f} in, up to {r.best_reach_km:.0f} km ({r.limit_beyond_reach})")
    if a.L is not None:
        res = run({k: np.repeat(sc[k].to_numpy(), len(DIAMS)) for k in INPUTS}, DIAMS, np.full(len(DIAMS), a.L))
        good = DIAMS[ok_of(res)]
        print(f"at {a.L:g} km: " + (f"smallest feasible diameter {good[0]:.0f} in" if len(good) else "no feasible diameter"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "ask"])
    ap.add_argument("--Q", type=float, default=25000)
    for k, v in BASE.items():
        ap.add_argument(f"--{k}", type=float, default=v)
    ap.add_argument("--L", type=float)
    a = ap.parse_args()
    if a.cmd == "ask":
        ask(a)
    else:
        os.makedirs(OUT, exist_ok=True)
        oat = one_at_a_time()
        oat.to_csv(f"{OUT}/design_reach_by_rate_and_inputs.csv", index=False)
        df = combined()
        df.to_csv(f"{OUT}/optimum_design_dataset.csv", index=False)
        charts(oat)
        for k, v in train(df).items():
            print(f"{k:45s} {v:,.2f}")
