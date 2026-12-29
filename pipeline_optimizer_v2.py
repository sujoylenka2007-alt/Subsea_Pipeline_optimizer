#!/usr/bin/env python
# coding: utf-8

# In[1]:


"""
pipeline_optimizer_v2.py
------------------------
Your physics engine (unchanged equations) plus four changes that were measured to help:
  1. simulate() also returns dP_fric and dP_grav (friction and gravity parts of the pressure drop).
  2. add_features(): 9 raw inputs + engineered physics features (the 8 weak inputs are gone).
  3. fit_backpressure() / predict_backpressure(): backpressure = P_arr + friction part + gravity part,
     each learned by its own model.
  4. thermal() is exact enough to replace the T_arr model (median difference 0.000 degC vs simulator).
The last line of add_features() in the file you pasted was cut off; it is completed here.
"""
import numpy as np
import pandas as pd
from scipy.stats import qmc
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

G = 9.81
NSEG = 120
NRISER = 12
SIGMA = 0.03
ROUGH = 45e-6


# In[2]:


def make_profile(dz, A, n, phi):
    s = np.linspace(0, 1, NSEG + 1)[None, :]
    waves = A[:, None] * np.sin(2 * np.pi * n[:, None] * s + phi[:, None]) * np.sin(np.pi * s)
    return dz[:, None] * s + waves


# In[3]:


def bathy_features(z):
    d = np.diff(z, axis=1)
    interior = z[:, 1:-1]
    is_min = (interior < z[:, :-2]) & (interior < z[:, 2:])
    return pd.DataFrame({
        "net_dz": z[:, -1] - z[:, 0],
        "total_up": np.clip(d, 0, None).sum(1),
        "total_down": -np.clip(d, None, 0).sum(1),
        "low_depth": np.clip(np.minimum(z[:, 0], z[:, -1]) - z.min(1), 0, None),
        "n_undul": is_min.sum(1),
    })


# In[4]:


def _seg_props(Pa, TK, p, sinth, D, Ar):
    API, gsg, GOR = p["API"], p["gas_sg"], p["GOR"]
    Pa = np.clip(Pa, 1e5, 2e8)
    qo_stb = p["Q"] * (1 - p["WC"])
    qw_stb = p["Q"] * p["WC"]
    P_psia = Pa / 6894.757
    TF = (TK - 273.15) * 1.8 + 32
    TR = TK * 1.8
    g_o = 141.5 / (131.5 + API)

    Rs = gsg * (((P_psia / 18.2) + 1.4) * 10 ** (0.0125 * API - 0.00091 * TF)) ** 1.2048
    Rs = np.minimum(Rs, GOR)
    Bo = 0.9759 + 0.00012 * (Rs * np.sqrt(gsg / g_o) + 1.25 * TF) ** 1.2
    rho_o = (62.4 * g_o + 0.0136 * Rs * gsg) / Bo * 16.0185
    mu_od = np.maximum(10 ** (10 ** (3.0324 - 0.02023 * API) * TF ** -1.163) - 1, 0.1)
    Rv = np.minimum(Rs, 2000)
    mu_o = 10.715 * (Rv + 100) ** -0.515 * mu_od ** (5.44 * (Rv + 150) ** -0.338) * 1e-3
    rho_w = 1020.0
    mu_w = 2.414e-5 * 10 ** (247.8 / (TK - 140))
    Ppc = 756.8 - 131 * gsg - 3.6 * gsg ** 2
    Tpc = 169.2 + 349.5 * gsg - 74 * gsg ** 2
    Pr, Tr = P_psia / Ppc, TR / Tpc
    z = np.clip(1 - 3.52 * Pr / 10 ** (0.9813 * Tr) + 0.274 * Pr ** 2 / 10 ** (0.8157 * Tr), 0.3, 1.2)
    rho_g = Pa * 28.97 * gsg / (z * 8314.5 * TK)
    M = 28.97 * gsg
    K = (9.4 + 0.02 * M) * TR ** 1.5 / (209 + 19 * M + TR)
    X = 3.5 + 986 / TR + 0.01 * M
    mu_g = 1e-4 * K * np.exp(X * (rho_g / 1000) ** (2.4 - 0.2 * X)) * 1e-3

    free_scf = np.maximum(GOR - Rs, 0) * qo_stb
    Bg = 0.02827 * z * TR / P_psia
    qg = free_scf * Bg * 0.0283168 / 86400
    qo = qo_stb * 0.158987 * Bo / 86400
    qw = qw_stb * 0.158987 / 86400
    ql = qo + qw
    phiw = qw / ql
    rho_L = (1 - phiw) * rho_o + phiw * rho_w
    mu_lo = mu_o * np.exp(3.0 * np.minimum(phiw, 0.5))
    mu_hi = mu_w * (1 + 2.5 * (1 - np.maximum(phiw, 0.8)))
    t = np.clip((phiw - 0.5) / 0.3, 0, 1)
    mu_mid = np.exp((1 - t) * np.log(mu_o * np.exp(1.5)) + t * np.log(mu_w * 1.5))
    mu_L = np.where(phiw <= 0.5, mu_lo, np.where(phiw >= 0.8, mu_hi, mu_mid))

    vsl, vsg = ql / Ar, qg / Ar
    vm = vsl + vsg
    lam = np.clip(vsl / vm, 1e-6, 1 - 1e-6)
    Fr = vm ** 2 / (G * D)
    NLv = vsl * (rho_L / (G * SIGMA)) ** 0.25

    L1 = 316 * lam ** 0.302
    L2 = 0.0009252 * lam ** -2.4684
    L3 = 0.10 * lam ** -1.4516
    L4 = 0.5 * lam ** -6.738
    seg = ((lam < 0.01) & (Fr < L1)) | ((lam >= 0.01) & (Fr < L2))
    trn = (lam >= 0.01) & (Fr >= L2) & (Fr <= L3)
    inter = ((lam >= 0.01) & (lam < 0.4) & (Fr > L3) & (Fr <= L1)) | ((lam >= 0.4) & (Fr > L3) & (Fr <= L4))

    def hl0(a, b, c):
        return np.clip(a * lam ** b / Fr ** c, lam, 1.0)

    def corr(d, e, f, g):
        return np.maximum((1 - lam) * np.log(np.maximum(d * lam ** e * NLv ** f * Fr ** g, 1e-12)), 0)

    th = np.arcsin(np.clip(sinth, -1, 1))
    up = sinth >= 0
    sn = np.sin(1.8 * th)
    shape = sn - 0.333 * sn ** 3
    C_dn = corr(4.7, -0.3692, 0.1244, -0.5056)
    C_seg = np.where(up, corr(0.011, -3.768, 3.539, -1.614), C_dn)
    C_int = np.where(up, corr(2.96, 0.305, -0.4473, 0.0978), C_dn)
    C_dis = np.where(up, 0.0, C_dn)
    HL_seg = np.clip(hl0(0.98, 0.4846, 0.0868) * (1 + C_seg * shape), 0, 1)
    HL_int = np.clip(hl0(0.845, 0.5351, 0.0173) * (1 + C_int * shape), 0, 1)
    HL_dis = np.clip(hl0(1.065, 0.5824, 0.0609) * (1 + C_dis * shape), 0, 1)
    Aw = np.clip((L3 - Fr) / (L3 - L2), 0, 1)
    HL_trn = Aw * HL_seg + (1 - Aw) * HL_int
    HL = np.where(seg, HL_seg, np.where(trn, HL_trn, np.where(inter, HL_int, HL_dis)))
    HL = np.clip(HL, lam * 0.999, 1.0)

    rho_ns = rho_L * lam + rho_g * (1 - lam)
    mu_ns = mu_L * lam + mu_g * (1 - lam)
    Re = rho_ns * vm * D / mu_ns
    fn = 0.25 / np.log10(ROUGH / (3.7 * D) + 5.74 / np.maximum(Re, 1) ** 0.9) ** 2
    y = lam / HL ** 2
    ly = np.log(y)
    S_a = np.log(np.clip(2.2 * y - 1.2, 1e-6, None))
    S_b = ly / (-0.0523 + 3.182 * ly - 0.8725 * ly ** 2 + 0.01853 * ly ** 4)
    S = np.where((y > 1) & (y < 1.2), S_a, S_b)
    S = np.clip(np.nan_to_num(S), -1.5, 3.0)
    ftp = fn * np.exp(S)
    dpf = ftp * rho_ns * vm ** 2 / (2 * D)
    rho_s = rho_L * HL + rho_g * (1 - HL)
    dpg = rho_s * G * sinth
    Ek = np.minimum(rho_s * vm * vsg / Pa, 0.9)
    return (dpf + dpg) / (1 - Ek), vm, rho_ns, HL, dpf / (1 - Ek), dpg / (1 - Ek)


# In[5]:


def simulate(p, z):
    n = len(p["D_in"])
    D = p["D_in"] * 0.0254
    Ar = np.pi * D ** 2 / 4
    dx = p["L_km"] * 1000 / NSEG
    dzs = np.diff(z, axis=1)
    pipe_len = np.hypot(dx[:, None], dzs)
    pipe_sin = dzs / pipe_len
    ris_len = np.repeat((p["riser_H"] / NRISER)[:, None], NRISER, axis=1)
    seglen = np.hstack([pipe_len, ris_len])
    sinth = np.hstack([pipe_sin, np.ones((n, NRISER))])
    xmid = np.cumsum(seglen, axis=1) - 0.5 * seglen

    qo_stb = p["Q"] * (1 - p["WC"])
    g_o = 141.5 / (131.5 + p["API"])
    m_o = qo_stb * 0.158987 * 999 * g_o / 86400
    m_w = p["Q"] * p["WC"] * 0.158987 * 1020 / 86400
    m_g = p["GOR"] * qo_stb * 0.0283168 * 1.225 * p["gas_sg"] / 86400
    mcp = m_o * 2100 + m_w * 4180 + m_g * 2300
    Lc = mcp / (np.pi * D * p["U"])
    Ts, Ti = p["T_sea"] + 273.15, p["T_in"] + 273.15
    T = Ts[:, None] + (Ti - Ts)[:, None] * np.exp(-xmid / Lc[:, None])
    T_arr = Ts + (Ti - Ts) * np.exp(-(xmid[:, -1] + 0.5 * seglen[:, -1]) / Lc)

    Pdown = p["P_arr"] * 1e5
    ero_max = np.zeros(n)
    v_min = np.full(n, np.inf)
    hl_sum = np.zeros(n)
    fric_sum = np.zeros(n)
    grav_sum = np.zeros(n)
    bad = np.zeros(n, dtype=bool)
    for j in range(seglen.shape[1] - 1, -1, -1):
        dp = np.zeros(n)
        for _ in range(3):
            Pavg = np.maximum(Pdown + 0.5 * dp, 1e5)
            dpdx, vm, rho_ns, HL, dpf_, dpg_ = _seg_props(Pavg, T[:, j], p, sinth[:, j], D, Ar)
            dp = dpdx * seglen[:, j]
        Pdown = Pdown + dp
        fric_sum += dpf_ * seglen[:, j]
        grav_sum += dpg_ * seglen[:, j]
        bad |= Pdown < 1e5
        Pdown = np.maximum(Pdown, 1e5)
        ero_max = np.maximum(ero_max, vm * np.sqrt(rho_ns) / 122.0)
        v_min = np.minimum(v_min, vm)
        hl_sum += HL * seglen[:, j]
    return {
        "P_in": Pdown / 1e5,
        "T_arr": T_arr - 273.15,
        "ero_ratio": ero_max,
        "v_min": v_min,
        "HL_mean": hl_sum / seglen.sum(1),
        "dP_fric": fric_sum / 1e5,
        "dP_grav": grav_sum / 1e5,
        "valid": ~bad & np.isfinite(Pdown),
    }


# In[6]:


RANGES = {
    "D_in": (4, 24, False), "L_km": (2, 100, False), "Q": (1000, 80000, True),
    "GOR": (50, 2500, True), "WC": (0.0, 0.9, False), "API": (18, 42, False),
    "gas_sg": (0.6, 0.9, False), "U": (2, 25, False), "T_sea": (2, 15, False),
    "T_in": (45, 110, False), "P_arr": (10, 60, False), "riser_H": (100, 1500, False),
    "dz": (-300, 500, False), "n_und": (0, 8.99, False), "A": (5, 120, False), "phi": (0, 2 * np.pi, False),
}


# In[7]:


def build_dataset(n=8000, seed=42, p_max=700.0):
    names = list(RANGES)
    u = qmc.LatinHypercube(d=len(names), seed=seed).random(n)
    p = {}
    for i, k in enumerate(names):
        lo, hi, lg = RANGES[k]
        p[k] = np.exp(np.log(lo) + u[:, i] * (np.log(hi) - np.log(lo))) if lg else lo + u[:, i] * (hi - lo)
    p["n_und"] = np.floor(p["n_und"])
    p["A"] = np.where(p["n_und"] == 0, 0.0, p["A"])
    z = make_profile(p["dz"], p["A"], p["n_und"], p["phi"])
    out = simulate(p, z)
    df = pd.DataFrame({k: p[k] for k in ["D_in", "L_km", "Q", "GOR", "WC", "API", "gas_sg", "U", "T_sea",
                                         "T_in", "P_arr", "riser_H"]})
    df = pd.concat([df, bathy_features(z)], axis=1)
    for k, v in out.items():
        df[k] = v
    keep = df["valid"] & (df["P_in"] <= p_max) & np.isfinite(df["P_in"])
    return df[keep].drop(columns="valid").reset_index(drop=True), len(df)

INPUTS = ["D_in", "L_km", "Q", "GOR", "WC", "API", "gas_sg", "U", "T_sea", "T_in", "P_arr", "riser_H",
          "net_dz", "total_up", "total_down", "low_depth", "n_undul"]


# In[8]:


def thermal(df):
    qo = df.Q * (1 - df.WC)
    g_o = 141.5 / (131.5 + df.API)
    mcp = (qo * 0.158987 * 999 * g_o * 2100 + df.Q * df.WC * 0.158987 * 1020 * 4180
           + df.GOR * qo * 0.0283168 * 1.225 * df.gas_sg * 2300) / 86400
    Lc = mcp / (np.pi * df.D_in * 0.0254 * df.U)
    Ltot = df.L_km * 1000 + df.riser_H
    T_arr = df.T_sea + (df.T_in - df.T_sea) * np.exp(-Ltot / Lc)
    T_mean = df.T_sea + (df.T_in - df.T_sea) * Lc / Ltot * (1 - np.exp(-Ltot / Lc))
    return T_arr, T_mean


# In[9]:


def add_features_v1(df):   # your original 22-feature version, kept for comparison
    f = df[INPUTS].copy()
    f["vel_idx"] = f.Q / f.D_in ** 2
    f["fric_idx"] = f.Q ** 2 * f.L_km / f.D_in ** 5
    f["gas_idx"] = f.Q * (1 - f.WC) * f.GOR / (f.P_arr * f.D_in ** 2)
    f["T_arr_est"], f["T_mean_est"] = thermal(df)
    return f


# In[10]:


REDUCED_INPUTS = ["D_in", "L_km", "Q", "GOR", "WC", "API", "P_arr", "riser_H", "net_dz"]


# In[11]:


def add_features(df):
    """Reduced feature set: 9 inputs + physics-motivated combinations (needs U, T_in, T_sea in df for thermal())."""
    f = df[REDUCED_INPUTS].copy()
    f["vel_idx"] = f.Q / f.D_in ** 2
    f["fric_idx"] = f.Q ** 2 * f.L_km / f.D_in ** 5
    f["gas_idx"] = f.Q * (1 - f.WC) * f.GOR / (f.P_arr * f.D_in ** 2)
    f["T_arr_est"], f["T_mean_est"] = thermal(df)
    rho_oil = 999.0 * 141.5 / (131.5 + df.API)
    rho_liq = (1 - df.WC) * rho_oil + df.WC * 1020.0              # liquid column density, kg/m3
    f["head_liq_bar"] = rho_liq * G * (df.riser_H + df.net_dz) / 1e5   # hydrostatic head if the line were full of liquid
    f["riser_liq_bar"] = rho_liq * G * df.riser_H / 1e5
    return f


# In[12]:


def _hgb(seed=0):
    return HGB(max_iter=2000, learning_rate=0.05, max_leaf_nodes=63, l2_regularization=1.0,
               early_stopping=True, random_state=seed)


# In[13]:


def fit_backpressure(df, seeds=(0,)):
    """Two models: friction part (log scale) and gravity part. Use several seeds for an ensemble."""
    X = add_features(df)
    models = {"fric": [], "grav": []}
    for s in seeds:
        models["fric"].append(_hgb(s).fit(X, np.log(np.maximum(df["dP_fric"], 0.01))))
        models["grav"].append(_hgb(s).fit(X, df["dP_grav"]))
    return models


# In[14]:


def predict_backpressure(models, df):
    """Returns (P_in, friction part, gravity part) in bar for the rows of df."""
    X = add_features(df)
    fric = np.mean([np.exp(m.predict(X)) for m in models["fric"]], axis=0)
    grav = np.mean([m.predict(X) for m in models["grav"]], axis=0)
    return df["P_arr"].to_numpy() + fric + grav, fric, grav






