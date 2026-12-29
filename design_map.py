#!/usr/bin/env python
# coding: utf-8

# In[1]:


"""
design_map.py
-------------
Design map over production rate and pipeline length:
  * for every (rate, length): the cheapest diameter that satisfies all limits (or "none")
  * for every rate: the longest pipeline each diameter can reach, and the best diameter for reach

Run it in the SAME notebook session, after run_pipeline_v2.py has been executed (through Case A at least):
    %run -i design_map.py
The "-i" lets it use the trained surrogate and helpers already in memory.

Rates are TOTAL LIQUID (oil + water) in stb/d, as everywhere in this project.
"Cheapest" uses your placeholder cost_MM(), which grows with diameter, so it means the smallest feasible diameter.
Edit MAP_SHAPE, Q_GRID, L_GRID, DESIGN_D below to try other cases.

Outputs (folder "out"): design_map_grid.csv, design_reach_by_rate.csv, chart7_design_map.png
"""


# In[2]:


from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

SHAPE_NAME = "rolling seabed"
MAP_SHAPE = dict(dz=150, n=3, A=60)           # net rise (m), undulations, amplitude (m)
Q_GRID = np.geomspace(2000, 60000, 30)        # stb/d, inside the 1,000-80,000 training range
L_GRID = np.linspace(5, 100, 40)              # km, inside the 2-100 training range
DESIGN_D = [4, 5] + list(D_LIST)              # inches; 4-24 is the trained range of the surrogate

Darr = np.array(DESIGN_D, float)
QQ, LL, DD = np.meshgrid(Q_GRID, L_GRID, Darr, indexing="ij")
shape3 = QQ.shape                              # (rates, lengths, diameters)
p, z = rows(dict(L_km=0, **MAP_SHAPE), DD.ravel(), QQ.ravel())
p["L_km"] = LL.ravel()
ok_ml = np.asarray(feasible(surrogate(p, z))).reshape(shape3)
ok_sim = np.asarray(feasible(po.simulate(p, z))).reshape(shape3)
print(f"Design map for {SHAPE_NAME}: {ok_ml.size:,} designs checked; "
      f"surrogate and simulator agree on feasibility for {100 * (ok_ml == ok_sim).mean():.1f}% of them")


def cheapest(ok):
    has, first = ok.any(axis=2), ok.argmax(axis=2)
    return np.where(has, Darr[first], np.nan)


def reach(ok):
    return np.where(ok, L_GRID[None, :, None], 0.0).max(axis=1)      # 0 = never feasible


best_ml, best_sim = cheapest(ok_ml), cheapest(ok_sim)
reach_ml, reach_sim = reach(ok_ml), reach(ok_sim)
best_reach_D = np.where(reach_ml.max(axis=1) > 0, Darr[reach_ml.argmax(axis=1)], np.nan)
best_reach = reach_ml.max(axis=1)

# ------------------------------------------------------------------ tables
grid = pd.DataFrame({"Q_stbd": QQ[:, :, 0].ravel(), "L_km": LL[:, :, 0].ravel(),
                     "cheapest_D_in_ML": best_ml.ravel(), "cheapest_D_in_sim": best_sim.ravel(),
                     "n_feasible_diameters_ML": ok_ml.sum(axis=2).ravel()})
grid.to_csv(f"{OUT}/design_map_grid.csv", index=False)
by_rate = pd.DataFrame({"Q_stbd": Q_GRID})
for j, D in enumerate(DESIGN_D):
    by_rate[f"reach_km_{D}in_ML"] = reach_ml[:, j]
    by_rate[f"reach_km_{D}in_sim"] = reach_sim[:, j]
by_rate["best_D_for_reach_ML"] = best_reach_D
by_rate["best_reach_km_ML"] = best_reach
by_rate.to_csv(f"{OUT}/design_reach_by_rate.csv", index=False)

print("\nBEST DIAMETER FOR REACH at selected rates (reach 100 km = not limited inside the 100 km range; 0 = never feasible)")
for q in (2000, 5000, 10000, 15000, 25000, 40000, 60000):
    i = int(np.argmin(np.abs(Q_GRID - q)))
    d_txt = f'{best_reach_D[i]:.0f} in' if best_reach[i] > 0 else "none"
    print(f"  {Q_GRID[i]:>7,.0f} stb/d: best {d_txt:>6}, reach {best_reach[i]:>5.1f} km")

print("\nCHEAPEST FEASIBLE DIAMETER (inches) at selected rates and lengths (surrogate / simulator; '-' = none)")
Ls_show = (20, 40, 60, 80)
print("  rate stb/d | " + " | ".join(f"{L} km".center(9) for L in Ls_show))
for q in (2000, 5000, 10000, 15000, 25000, 40000, 60000):
    i = int(np.argmin(np.abs(Q_GRID - q)))
    cells = []
    for L in Ls_show:
        j = int(np.argmin(np.abs(L_GRID - L)))
        f = lambda v: "-" if np.isnan(v) else f"{v:.0f}"
        cells.append(f"{f(best_ml[i, j])} / {f(best_sim[i, j])}".center(9))
    print(f"  {Q_GRID[i]:>10,.0f} | " + " | ".join(cells))

# ------------------------------------------------------------------ chart 7
palette = plt.cm.viridis(np.linspace(0.05, 0.95, len(DESIGN_D)))
cmap = ListedColormap(["#d9d9d9"] + list(palette))
norm = BoundaryNorm(np.arange(-1.5, len(DESIGN_D) + 0.5, 1.0), cmap.N)
code = np.where(np.isnan(best_ml), -1, np.searchsorted(Darr, np.nan_to_num(best_ml)))

fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=150)
ax = axes[0]
ax.pcolormesh(L_GRID, Q_GRID, code, cmap=cmap, norm=norm, shading="nearest")
mismatch = ~((best_ml == best_sim) | (np.isnan(best_ml) & np.isnan(best_sim)))
qi, lj = np.where(mismatch)
ax.scatter(L_GRID[lj], Q_GRID[qi], s=4, color="white", edgecolor="black", linewidth=0.4, zorder=3)
ax.set_yscale("log")
ax.set_xlabel("Pipeline length (km)"); ax.set_ylabel("Total liquid rate (stb/d, log scale)")
ax.set_title(f"Cheapest feasible diameter ({SHAPE_NAME}, surrogate)", loc="left", fontsize=11, color=INK)
handles = [Patch(color="#d9d9d9", label="no feasible size")] + \
          [Patch(color=palette[i], label=f'{d}"') for i, d in enumerate(DESIGN_D)]
handles.append(plt.Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec="black", label="simulator disagrees"))
ax.legend(handles=handles, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=5, frameon=False)
for s in ["top", "right"]: ax.spines[s].set_visible(False)

ax = axes[1]
for i, D in enumerate(DESIGN_D):
    ax.plot(Q_GRID, np.where(reach_ml[:, i] > 0, reach_ml[:, i], np.nan), color=palette[i], lw=2, label=f'{D}"')
ax.plot(Q_GRID, np.where(best_reach > 0, best_reach, np.nan), color="black", lw=2.5, ls=(0, (4, 2)),
        label="best diameter")
ax.set_xscale("log")
ax.set_xlabel("Total liquid rate (stb/d, log scale)"); ax.set_ylabel("Longest feasible pipeline (km)")
ax.set_title("Reach by diameter and rate (surrogate)", loc="left", fontsize=11, color=INK)
ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)
style(ax)
fig.tight_layout()
fig.savefig(f"{OUT}/chart7_design_map.png", bbox_inches="tight")
plt.close(fig)
print(f"\nSaved {OUT}/design_map_grid.csv, {OUT}/design_reach_by_rate.csv and {OUT}/chart7_design_map.png")


# In[ ]:




