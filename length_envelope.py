#!/usr/bin/env python
# coding: utf-8

# In[1]:


"""
length_envelope.py
------------------
Answers: for a given diameter and seabed shape, how long can the pipeline be?

Run it in the SAME notebook session, after run_pipeline_v2.py has been executed, with:
    %run -i length_envelope.py
The "-i" is important: it lets this file use what is already in memory (the trained surrogate and helpers).
Edit DIAMS, SHAPES or LENGTHS below if you want other cases. Q_TARGET and LIM come from run_pipeline_v2.py.

Outputs (in the "out" folder): length_envelope.csv, chart6_length_envelope.png
"""


# In[3]:


import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

DIAMS = [8, 10, 12, 14]
SHAPES = {
    "flat seabed":   dict(dz=-100, n=0, A=0),
    "gentle":        dict(dz=0,    n=1, A=30),
    "rolling":       dict(dz=150,  n=3, A=60),
    "steep":         dict(dz=350,  n=6, A=100),
}
LENGTHS = np.linspace(2, 100, 99)          # km; stay inside the 2-100 km training range
MAP_SHAPE = "rolling"                      # seabed shape drawn in the constraint map

records, maps = [], {}
for shape_name, shp in SHAPES.items():
    for D in DIAMS:
        N = len(LENGTHS)
        p, z = rows(dict(L_km=0, **shp), np.full(N, float(D)), np.full(N, float(Q_TARGET)))
        p["L_km"] = LENGTHS.copy()
        r_ml, r_sim = surrogate(p, z), po.simulate(p, z)
        ok_ml, ok_sim = feasible(r_ml), feasible(r_sim)
        why_ml = np.array(binding(r_ml))
        why_sim = np.array(binding(r_sim))
        maps[(shape_name, D)] = why_ml

        def window(ok, why):
            if not ok.any():
                return np.nan, np.nan, "never feasible (" + why[0] + " at 2 km)"
            first, last = np.where(ok)[0][[0, -1]]
            beyond = why[last + 1] if last + 1 < len(ok) else "not reached by 100 km"
            return LENGTHS[first], LENGTHS[last], beyond

        l_min, l_max, ends_with = window(ok_ml, why_ml)
        s_min, s_max, s_ends = window(ok_sim, why_sim)
        records.append({"seabed": shape_name, "D_in": D,
                        "L_min_km_ML": l_min, "L_max_km_ML": l_max, "ends_with_ML": ends_with,
                        "L_max_km_sim": s_max, "ends_with_sim": s_ends,
                        "contiguous_window": bool(ok_ml.sum() == 0 or np.all(np.diff(np.where(ok_ml)[0]) == 1))})

env = pd.DataFrame(records)
env.to_csv(f"{OUT}/length_envelope.csv", index=False)
print(f"LENGTH ENVELOPE at Q = {Q_TARGET:,} stb/d   (limits: {LIM}, margin {P_MARGIN} bar)")
print(env.round(1).to_string(index=False))

# which diameters work at each length, for the chosen seabed shape
print(f"\nDiameters that are feasible at each length ({MAP_SHAPE} seabed, surrogate):")
for L in (10, 20, 30, 40, 50, 60, 70, 80, 90, 100):
    j = int(np.argmin(np.abs(LENGTHS - L)))
    works = [D for D in DIAMS if maps[(MAP_SHAPE, D)][j] == "OK"]
    print(f"  {L:>3d} km: {works if works else 'none of ' + str(DIAMS)}")

# ---------------------------------------------------------------- chart 6
fig, axes = plt.subplots(1, 2, figsize=(15, 5), dpi=150)

ax = axes[0]
width = 0.2
for i, shape_name in enumerate(SHAPES):
    sub = env[env.seabed == shape_name].set_index("D_in").reindex(DIAMS)
    xs = np.arange(len(DIAMS)) + (i - 1.5) * width
    ax.bar(xs, sub.L_max_km_ML.fillna(0), width=width, color=C[i % 4], label=shape_name)
    ax.plot(xs, sub.L_max_km_sim.fillna(0), "k_", ms=10, mew=2)
ax.plot([], [], "k_", ms=10, mew=2, label="simulator")
ax.set_xticks(np.arange(len(DIAMS))); ax.set_xticklabels([f'{d}"' for d in DIAMS])
ax.set_xlabel("Pipeline inner diameter"); ax.set_ylabel("Longest feasible pipeline (km)")
ax.set_title(f"Reach at {Q_TARGET:,} stb/d (bars: surrogate, ticks: simulator)", loc="left", fontsize=11, color=INK)
ax.legend(fontsize=8); style(ax)

ax = axes[1]
labels = sorted({w for D in DIAMS for w in maps[(MAP_SHAPE, D)]}, key=lambda s: (s != "OK", s))
code = {w: i for i, w in enumerate(labels)}
grid = np.array([[code[w] for w in maps[(MAP_SHAPE, D)]] for D in DIAMS])
palette = ["#00b894", "#257de0", "#f47230", "#f2a600", "#9b59b6", "#e74c3c", "#7f8c8d", "#34495e"]
cmap = ListedColormap(palette[:len(labels)])
ax.imshow(grid, aspect="auto", cmap=cmap, vmin=-0.5, vmax=len(labels) - 0.5,
          extent=[LENGTHS[0], LENGTHS[-1], len(DIAMS) - 0.5, -0.5], interpolation="nearest")
ax.set_yticks(range(len(DIAMS))); ax.set_yticklabels([f'{d}"' for d in DIAMS])
ax.set_xlabel("Pipeline length (km)"); ax.set_ylabel("Diameter")
ax.set_title(f"What limits each design ({MAP_SHAPE} seabed, surrogate)", loc="left", fontsize=11, color=INK)
ax.legend(handles=[Patch(color=palette[i], label=("feasible" if w == "OK" else w)) for w, i in code.items()],
          fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
for s in ["top", "right"]: ax.spines[s].set_visible(False)

fig.tight_layout()
fig.savefig(f"{OUT}/chart6_length_envelope.png", bbox_inches="tight")
plt.close(fig)
print(f"\nSaved {OUT}/length_envelope.csv and {OUT}/chart6_length_envelope.png")


# In[ ]:




