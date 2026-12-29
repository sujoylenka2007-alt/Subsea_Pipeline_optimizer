"""optimum_design.py, but driven by models trained on your PIPESIM results.

Needs in the same folder: optimum_design.py, pipeline_optimizer_v2.py, pipesim_dataset.csv
    python optimum_design_pipesim.py ,for original limits(used this one for the simulator app)
    python optimum_design_pipesim.py --t_min 0 --v_min 0   without arrival temperature and velocity limits
Outputs go to out_pipesim (or --out).
"""
import argparse
import os

import numpy as np
import pandas as pd

import optimum_design as od
import pipeline_optimizer_v2 as po

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--t_min", type=float, default=od.LIM["T_arr_min"])
ap.add_argument("--v_min", type=float, default=od.LIM["v_min"])
ap.add_argument("--out", default="out_pipesim")
a = ap.parse_args()
od.LIM.update(T_arr_min=a.t_min, v_min=a.v_min)
od.OUT = a.out
os.makedirs(a.out, exist_ok=True)

data = pd.read_csv("pipesim_dataset.csv")
print(f"training on {len(data)} PIPESIM rows")
X = po.add_features(data)
backpressure = po.fit_backpressure(data)
t_model = po._hgb().fit(X, data["T_arr"])
ero_model = po._hgb().fit(X, np.log(data["ero_ratio"]))
v_model = po._hgb().fit(X, np.log(data["v_min"]))


def run(c, D, L):
    """Same inputs and outputs as od.run, but predicted by the PIPESIM-trained models."""
    n = len(D)
    p = {k: np.full(n, v) for k, v in od.FIXED.items()}
    p.update({k: c[k] for k in od.INPUTS if k != "dz"}, D_in=D, L_km=L)
    z = po.make_profile(c["dz"], np.full(n, od.SEABED["A"]), np.full(n, float(od.SEABED["n"])), np.zeros(n))
    d = pd.concat([pd.DataFrame(p), po.bathy_features(z)], axis=1)
    F = po.add_features(d)
    return {"P_in": po.predict_backpressure(backpressure, d)[0], "T_arr": t_model.predict(F),
            "ero_ratio": np.exp(ero_model.predict(F)), "v_min": np.exp(v_model.predict(F))}


def solve_in_chunks(sc, chunk=200):
    parts = []
    for i in range(0, len(sc), chunk):
        parts.append(od.solve(sc.iloc[i:i + chunk]))
        print(f"  {min(i + chunk, len(sc))}/{len(sc)} scenarios")
    return pd.concat(parts, ignore_index=True)


od.run = run
od.solve_parallel = solve_in_chunks

sweep = od.one_at_a_time()
sweep.to_csv(f"{a.out}/design_reach_by_rate_and_inputs.csv", index=False)
od.charts(sweep)
full = od.combined(a.n)
full.to_csv(f"{a.out}/optimum_design_dataset.csv", index=False)
print(f"{(full.best_reach_km > 0).mean():.0%} of scenarios have a feasible diameter. Saved in {a.out}")
