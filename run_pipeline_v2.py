"""Train the backpressure surrogate, then optimize pipeline diameter and route/length.   (v2)
Run:  python run_pipeline_v2.py      (needs numpy, pandas, scipy, scikit-learn, matplotlib;
                                      pipeline_optimizer_v2.py must be in the same folder)

Changes compared with run_pipeline.py
  1. Backpressure = P_arr + friction part + gravity part, each with its own model (and 3 seeds in the final model).
  2. 14 + 2 features instead of 22 (weak and redundant inputs removed, hydrostatic-head features added).
  3. Arrival temperature comes from the closed-form thermal() when labels come from the simulator
     (a model is still trained for T_arr when labels come from PIPESIM, whose heat transfer differs).
  4. Bigger dataset (150,000 scenarios, backpressure <= 300 bar), because simulating is cheap.
  5. Metrics are reported where decisions are made (<= 160 bar) and as agreement on the feasibility call.
  6. Permutation importance uses a model that did NOT see the test rows, and shuffles the raw inputs.
  7. New chart 5: friction part vs length (the length effect hidden inside total backpressure).
  8. P_MARGIN: optional safety margin (bar) added to predicted backpressure when judging feasibility.
"""
import sys, json, os
sys.path.insert(0, ".")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_percentage_error as mape, mean_absolute_error as mae
import pipeline_optimizer_v2 as po

OUT = "out"
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ settings you may want to edit
BASE = dict(GOR=500, WC=0.35, API=30, gas_sg=0.72, U=4.0, T_sea=4.0, T_in=85.0, P_arr=20.0, riser_H=900.0)
LIM = dict(P_max=120.0, T_arr_min=25.0, ero_max=1.0, v_min=1.0)     # constraints (assumptions: edit!)
P_MARGIN = 0.0        # bar added to predicted backpressure before checking the limit (e.g. 5.0 = conservative)
D_LIST = [6, 8, 10, 12, 14, 16, 20, 24]
def cost_MM(D, L_km): return (1.0 + 0.12 * D) * L_km                # placeholder CAPEX proxy, MMUSD

# ------------------------------------------------------------------ 1. dataset
USE_PIPESIM = os.path.exists("pipesim_dataset.csv")
if USE_PIPESIM:                                       # made by pipesim_batch.py merge -> train on PIPESIM results
    df = pd.read_csv("pipesim_dataset.csv"); n_req = len(df)
    print("using pipesim_dataset.csv")
else:                                                 # default: the simplified simulator
    df, n_req = po.build_dataset(150000, seed=7, p_max=300.0)
    df.to_csv(f"{OUT}/pipeline_dataset.csv", index=False)
print(f"dataset: {len(df)} feasible rows kept of {n_req} sampled")
HAS_SPLIT = {"dP_fric", "dP_grav"}.issubset(df.columns)   # PIPESIM data needs these two columns for the split model
if not HAS_SPLIT:
    print("note: no dP_fric / dP_grav columns -> backpressure is learned with a single model")
X = po.add_features(df)


def fit_bp(d, seeds=(0,)):
    if HAS_SPLIT:
        return po.fit_backpressure(d, seeds)
    Xd = po.add_features(d)
    return {"single": [po._hgb(s).fit(Xd, np.log(d["P_in"])) for s in seeds]}


def predict_bp(models, d):
    if "single" in models:
        Xd = po.add_features(d)
        return np.mean([np.exp(m.predict(Xd)) for m in models["single"]], axis=0)
    return po.predict_backpressure(models, d)[0]


# ------------------------------------------------------------------ 2. train surrogate
TARGETS = {"ero_ratio": "log", "v_min": "log"}
if USE_PIPESIM:
    TARGETS["T_arr"] = "raw"
def fwd(name, y): return np.log(y) if TARGETS[name] == "log" else y
def inv(name, y): return np.exp(y) if TARGETS[name] == "log" else y
def make(): return po._hgb()

rng = np.random.default_rng(0)
idx = rng.permutation(len(df)); cut = int(0.8 * len(df)); tr, te = idx[:cut], idx[cut:]
metrics, models = {}, {}
for t in TARGETS:
    m = make().fit(X.iloc[tr], fwd(t, df[t].iloc[tr]))
    p = inv(t, m.predict(X.iloc[te])); y = df[t].iloc[te].values
    metrics[t] = {"R2": r2_score(y, p), "MAPE_%": 100 * mape(y, p), "MAE": mae(y, p)}
    models[t] = make().fit(X, fwd(t, df[t]))          # final model on all data for the optimizer

# backpressure: evaluate on held-out rows, then fit the final (3-seed) model on all data
bp_eval = fit_bp(df.iloc[tr])
y_te = df.P_in.iloc[te].values
pred_te = predict_bp(bp_eval, df.iloc[te])
region, near = y_te <= 160, (y_te >= 90) & (y_te <= 150)
feas_true, feas_pred = y_te <= LIM["P_max"], pred_te <= LIM["P_max"]
metrics["P_in"] = {"R2": r2_score(y_te, pred_te), "MAPE_%": 100 * mape(y_te, pred_te), "MAE": mae(y_te, pred_te),
                   "feasibility_agree_%": 100 * (feas_true == feas_pred).mean()}
if region.any():
    metrics["P_in"].update({"MAE_<=160_bar": mae(y_te[region], pred_te[region]),
                            "MAPE_<=160_%": 100 * mape(y_te[region], pred_te[region])})
if near.any():
    metrics["P_in"]["feasibility_agree_90-150_%"] = 100 * (feas_true[near] == feas_pred[near]).mean()
bp_final = fit_bp(df, seeds=(0, 1, 2))

# length-extrapolation test for backpressure: train on L<=60 km, test on L>60 km
a, b = np.where(df.L_km <= 60)[0], np.where(df.L_km > 60)[0]
pe = predict_bp(fit_bp(df.iloc[a]), df.iloc[b]); ye = df.P_in.iloc[b].values
metrics["P_in_length_extrapolation(L>60 test)"] = {"R2": r2_score(ye, pe), "MAPE_%": 100 * mape(ye, pe), "MAE": mae(ye, pe)}
for k, v in metrics.items():
    print(f"{k:42s}", {a_: round(float(b_), 3) for a_, b_ in v.items()})
json.dump(metrics, open(f"{OUT}/model_metrics.json", "w"), indent=1)

# permutation importance for backpressure: shuffle each RAW input, using the model that never saw these rows
sub = df.iloc[rng.choice(te, min(3000, len(te)), replace=False)].reset_index(drop=True)
base_err = mae(sub.P_in, predict_bp(bp_eval, sub))
imp = {}
for col in ["D_in", "L_km", "Q", "GOR", "WC", "API", "P_arr", "riser_H", "net_dz", "gas_sg", "U", "T_in", "T_sea"]:
    errs = []
    for _ in range(3):
        shuffled = sub.copy(); shuffled[col] = rng.permutation(shuffled[col].to_numpy())
        errs.append(mae(sub.P_in, predict_bp(bp_eval, shuffled)))
    imp[col] = np.mean(errs) - base_err
imp = pd.Series(imp).sort_values(ascending=False)
imp.to_csv(f"{OUT}/backpressure_feature_importance.csv", header=["MAE_increase_bar_when_shuffled"])
print("top drivers (bar of extra error when shuffled):", imp.head(8).round(2).to_dict())

# ------------------------------------------------------------------ 3. optimizer helpers
def rows(route, D, Q):
    """Build design rows. route = dict(L_km, dz, n, A) ; D, Q arrays (broadcast)."""
    D, Q = np.broadcast_arrays(np.atleast_1d(np.asarray(D, float)), np.atleast_1d(np.asarray(Q, float)))
    N = len(D)
    p = {k: np.full(N, float(v)) for k, v in BASE.items()}
    p.update(D_in=D, Q=Q, L_km=np.full(N, float(route["L_km"])))
    z = po.make_profile(np.full(N, route["dz"], float), np.full(N, route["A"], float),
                        np.full(N, route["n"], float), np.full(N, route.get("phi", 0.0)))
    return p, z

def design_frame(p, z):
    d = pd.DataFrame({k: p[k] for k in ["D_in", "L_km", "Q", "GOR", "WC", "API", "gas_sg", "U", "T_sea", "T_in", "P_arr", "riser_H"]})
    return pd.concat([d, po.bathy_features(z)], axis=1)

def surrogate(p, z):
    d = design_frame(p, z)
    F = po.add_features(d)
    out = {t: inv(t, models[t].predict(F)) for t in TARGETS}
    out["P_in"] = predict_bp(bp_final, d)
    if "T_arr" not in out:
        out["T_arr"] = po.thermal(d)[0].to_numpy()       # closed form: matches the simulator
    return out

def feasible(r):
    return (r["P_in"] + P_MARGIN <= LIM["P_max"]) & (r["T_arr"] >= LIM["T_arr_min"]) & \
           (r["ero_ratio"] <= LIM["ero_max"]) & (r["v_min"] >= LIM["v_min"])

def binding(r):
    out = []
    for i in range(len(r["P_in"])):
        f = []
        if r["P_in"][i] + P_MARGIN > LIM["P_max"]: f.append("backpressure")
        if r["T_arr"][i] < LIM["T_arr_min"]: f.append("arrival T")
        if r["ero_ratio"][i] > LIM["ero_max"]: f.append("erosion")
        if r["v_min"][i] < LIM["v_min"]: f.append("low velocity")
        out.append("+".join(f) if f else "OK")
    return out

# ------------------------------------------------------------------ 4. Case A: size optimization on a fixed route
Q_TARGET = 25000
ROUTE_A = dict(L_km=40, dz=100, n=2, A=40)
p, z = rows(ROUTE_A, D_LIST, Q_TARGET)
rs, rp = surrogate(p, z), po.simulate(p, z)
caseA = pd.DataFrame({"D_in": D_LIST, "P_in_ML": rs["P_in"], "P_in_sim": rp["P_in"], "T_arr_ML": rs["T_arr"],
                      "ero_ML": rs["ero_ratio"], "v_min_ML": rs["v_min"], "cost_MM": [cost_MM(d, 40) for d in D_LIST],
                      "ML_feasible": feasible(rs), "sim_feasible": feasible(rp), "limit": binding(rs)})
caseA.to_csv(f"{OUT}/caseA_size_optimization.csv", index=False)
print("\nCASE A  (L=40 km, Q=25000 stb/d)\n", caseA.round(2).to_string(index=False))

# ------------------------------------------------------------------ 5. Case B: route/length x size, plus operating window
ROUTES = {"R1 20km steep": dict(L_km=20, dz=350, n=6, A=100),
          "R2 35km rolling": dict(L_km=35, dz=150, n=3, A=60),
          "R3 50km gentle": dict(L_km=50, dz=0, n=1, A=30),
          "R4 70km flat": dict(L_km=70, dz=-100, n=0, A=0)}
QGRID = np.geomspace(500, 80000, 80)   # stays inside the training range of Q
recs = []
for name, rt in ROUTES.items():
    for D in D_LIST:
        p, z = rows(rt, D, QGRID)
        r = surrogate(p, z)
        ok = feasible(r)
        at = rows(rt, D, Q_TARGET)
        rt_ = surrogate(*at); sim_t = po.simulate(*at)
        recs.append(dict(route=name, L_km=rt["L_km"], D_in=D, cost_MM=cost_MM(D, rt["L_km"]),
                         P_in_at_target_ML=rt_["P_in"][0], P_in_at_target_sim=sim_t["P_in"][0],
                         feasible_at_target=bool(feasible(rt_)[0]), sim_feasible_at_target=bool(feasible(sim_t)[0]),
                         limit_at_target=binding(rt_)[0],
                         Q_min_feasible=QGRID[ok].min() if ok.any() else np.nan,
                         Q_max_feasible=QGRID[ok].max() if ok.any() else np.nan))
caseB = pd.DataFrame(recs)
caseB.to_csv(f"{OUT}/caseB_route_and_size.csv", index=False)
agree = (caseB.feasible_at_target == caseB.sim_feasible_at_target).mean()
print(f"\nCASE B: surrogate vs simulator feasibility agreement at target rate: {100*agree:.0f}%")
feas = caseB[caseB.feasible_at_target]
best_cost = feas.sort_values("cost_MM").head(5)
print("cheapest feasible at Q=25000:\n", best_cost[["route", "D_in", "cost_MM", "P_in_at_target_ML", "P_in_at_target_sim", "sim_feasible_at_target"]].round(1).to_string(index=False))
best_rate = caseB.dropna(subset=["Q_max_feasible"]).sort_values("Q_max_feasible", ascending=False).head(5)
print("highest Q_max:\n", best_rate[["route", "D_in", "cost_MM", "Q_min_feasible", "Q_max_feasible"]].round(0).to_string(index=False))

# ------------------------------------------------------------------ 6. charts (palette: blue, orange, aqua, yellow; direct labels)
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, MUTE, GRID = "#191919", "#666666", "#e6e6e6"
def style(ax):
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]: ax.spines[s].set_color("#bbbbbb")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(colors=MUTE, labelsize=9); ax.xaxis.label.set_color(INK); ax.yaxis.label.set_color(INK)

# Chart 1: backpressure vs length (flat seabed + 900 m riser), simulator lines vs surrogate dots
fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
Ls = np.linspace(5, 100, 40); Ds = [8, 12, 16, 20]
for c, D in zip(C, Ds):
    rt = dict(L_km=0, dz=0, n=0, A=0)
    N = len(Ls)
    p, z = rows(rt, np.full(N, D), np.full(N, Q_TARGET)); p["L_km"] = Ls
    sim = po.simulate(p, z)["P_in"]; ml = surrogate(p, z)["P_in"]
    ax.plot(Ls, sim, color=c, lw=2); ax.plot(Ls[::3], ml[::3], "o", color=c, ms=5, mec="white", mew=1.2)
    nud = {12: 6, 16: -7, 20: 4}.get(D, 0)      # nudge labels that would collide
    ax.annotate(f'{D}"', (Ls[-1], sim[-1]), xytext=(6, nud), textcoords="offset points", color=INK, va="center", fontsize=10)
ax.axhline(LIM["P_max"], color=MUTE, lw=1, ls=(0, (4, 3)))
ax.text(62, LIM["P_max"] + 3, f'allowable backpressure {LIM["P_max"]:.0f} bar', color=MUTE, fontsize=9)
ax.set_xlabel("Pipeline length (km)"); ax.set_ylabel("Backpressure at inlet (bar)")
ax.set_title("Backpressure vs length at 25,000 stb/d  (lines: simulator, dots: ML surrogate)", loc="left", fontsize=11, color=INK)
ax.set_xlim(0, 108); style(ax); fig.tight_layout(); fig.savefig(f"{OUT}/chart1_backpressure_vs_length.png"); plt.close(fig)

# Chart 2: Case A, backpressure vs diameter with feasibility
fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
ax.plot(caseA.D_in, caseA.P_in_sim, color=C[0], lw=2)
ax.plot(caseA.D_in, caseA.P_in_ML, "o", color=C[0], ms=6, mec="white", mew=1.2)
ax.axhline(LIM["P_max"], color=MUTE, lw=1, ls=(0, (4, 3)))
ax.text(15.5, LIM["P_max"] + 6, "allowable backpressure", color=MUTE, fontsize=9)
short = {"backpressure+erosion": "back-\npressure\n+ erosion", "backpressure": "back-\npressure", "low velocity": "low\nvelocity",
         "arrival T+low velocity": "arrival T\n+ low vel."}
for _, r in caseA.iterrows():
    ok = r.sim_feasible
    if ok: ax.axvspan(r.D_in - 0.7, r.D_in + 0.7, color=C[2], alpha=0.18, lw=0)
    ax.text(r.D_in, 8, "feasible" if ok else short.get(r.limit, r.limit), ha="center", va="bottom", fontsize=8,
            color=INK if ok else MUTE)
ax.set_xticks(caseA.D_in)
ax.set_xlabel("Pipeline inner diameter (in)"); ax.set_ylabel("Backpressure at inlet (bar)")
ax.set_title("Case A: size optimization, 40 km route, 25,000 stb/d  (line: simulator, dots: ML)", loc="left", fontsize=11, color=INK)
ax.set_ylim(0, 310); style(ax); fig.tight_layout()
fig.savefig(f"{OUT}/chart2_caseA_size.png"); plt.close(fig)

# Chart 3: Case B operating windows (Q_min..Q_max feasible) by route and diameter
fig, ax = plt.subplots(figsize=(8.5, 5), dpi=150)
ypos = 0; yt, yl = [], []
for ri, (name, g) in enumerate(caseB.groupby("route", sort=False)):
    for _, r in g.iterrows():
        if not np.isnan(r.Q_max_feasible):
            ax.barh(ypos, r.Q_max_feasible - r.Q_min_feasible, left=r.Q_min_feasible, height=0.7, color=C[ri % 4])
        yt.append(ypos); yl.append(f'{r.D_in}"'); ypos += 1
    ax.text(84000, ypos - len(g) / 2 - 0.5, name, va="center", fontsize=9, color=INK)
    ypos += 1
ax.axvline(Q_TARGET, color=MUTE, lw=1, ls=(0, (4, 3)))
ax.text(Q_TARGET * 1.05, -1.2, "target 25,000", color=MUTE, fontsize=8, va="center")
fig.text(0.02, 0.015, "Bars reaching 80,000 are capped at the edge of the training range.", color=MUTE, fontsize=8)
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=8); ax.invert_yaxis()
ax.set_xscale("log"); ax.set_xlim(500, 80000)
from matplotlib.ticker import NullLocator, NullFormatter, FixedLocator, FixedFormatter
ax.xaxis.set_major_locator(FixedLocator([1000, 3000, 10000, 30000, 80000]))
ax.xaxis.set_major_formatter(FixedFormatter(["1,000", "3,000", "10,000", "30,000", "80,000"]))
ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("Feasible production rate window (stb/d, log scale)")
ax.set_title("Case B: allowable rate window by route and diameter", loc="left", fontsize=11, color=INK)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.tick_params(colors=MUTE, labelsize=8); ax.xaxis.grid(color=GRID); ax.set_axisbelow(True)
fig.subplots_adjust(right=0.78, bottom=0.16); fig.savefig(f"{OUT}/chart3_caseB_rate_windows.png"); plt.close(fig)

# Chart 4: parity plot, held-out test set
fig, ax = plt.subplots(figsize=(5.5, 5.5), dpi=150)
ax.scatter(y_te, pred_te, s=3, alpha=0.35, color=C[0], linewidths=0)
top = float(max(y_te.max(), pred_te.max())) * 1.05
lim = [0, top]; ax.plot(lim, lim, color=MUTE, lw=1)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("Simulator backpressure (bar)"); ax.set_ylabel("ML predicted (bar)")
note = f'MAE {metrics["P_in"].get("MAE_<=160_bar", metrics["P_in"]["MAE"]):.1f} bar below 160 bar'
ax.set_title(f'Held-out test: R\u00b2={metrics["P_in"]["R2"]:.2f}, {note}', loc="left", fontsize=10, color=INK)
style(ax); fig.tight_layout(); fig.savefig(f"{OUT}/chart4_parity.png"); plt.close(fig)

# Chart 5: friction part vs length. Total backpressure hides this because the riser head dominates.
if HAS_SPLIT:
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for c, D in zip(C, Ds):
        N = len(Ls)
        p, z = rows(dict(L_km=0, dz=0, n=0, A=0), np.full(N, D), np.full(N, Q_TARGET)); p["L_km"] = Ls
        sim = po.simulate(p, z)["dP_fric"]
        ml = po.predict_backpressure(bp_final, design_frame(p, z))[1]
        ax.plot(Ls, sim, color=c, lw=2); ax.plot(Ls[::3], ml[::3], "o", color=c, ms=5, mec="white", mew=1.2)
        ax.annotate(f'{D}"', (Ls[-1], sim[-1]), xytext=(6, 0), textcoords="offset points", color=INK, va="center", fontsize=10)
    ax.set_xlabel("Pipeline length (km)"); ax.set_ylabel("Friction pressure drop (bar)")
    ax.set_title("Friction part of backpressure vs length at 25,000 stb/d  (lines: simulator, dots: ML)", loc="left", fontsize=11, color=INK)
    ax.set_xlim(0, 108); style(ax); fig.tight_layout(); fig.savefig(f"{OUT}/chart5_friction_vs_length.png"); plt.close(fig)
print("done")
