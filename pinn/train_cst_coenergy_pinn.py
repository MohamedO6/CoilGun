"""
Physics-Informed Co-Energy Neural Network v2 (Regularized + Physics Features)
=============================================================================
Adds dimensionless electromagnetic shape features directly from C3-3_Coil_Gun_Theory.pdf:
  - u = (zc / z_scale)^2              (guarantees exact even Wco & odd Fz!)
  - fill_ratio = (rs / rin)^2         (bore flux capture)
  - slug_aspect = Ls / (2 * rs)       (controls demagnetizing factor Nm)
  - coil_aspect = Lc / (rin + rout)   (controls Biot-Savart field shape)
  - log10(mur)                        (material permeability)
  - log(rs), log(rin), log(rout/rin), log(Lc), log(Ls)

Tunes L2 regularization on VAL (holding out whole designs) and evaluates cleanly on TEST + 49-pt Design 0 sweep.
"""

import json
import os
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "cst_data")
OUT_DIR = os.path.join(BASE_DIR, "out")
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(os.path.join(DATA_DIR, "coil_gun_dataset.csv"))
sweep0 = pd.read_csv(os.path.join(DATA_DIR, "baseline_full_sweep.csv")).dropna()
cst_mean_solve_s = float(df["solve_s"].mean())

rng = np.random.default_rng(42)
other_ids = np.arange(1, 121)
rng.shuffle(other_ids)
train_ids = set(other_ids[:96].tolist())
val_ids = set(other_ids[96:108].tolist())
test_ids = set(other_ids[108:].tolist()) | {0}

df_train = df[df["design_id"].isin(train_ids)].copy()
df_val = df[df["design_id"].isin(val_ids)].copy()
df_test = df[df["design_id"].isin(test_ids)].copy()


def build_features(d):
    rs = d["rs"].values
    rin = d["rin"].values
    rout = d["rout"].values
    Lc = d["Lc"].values
    Ls = d["Ls"].values
    mur = d["mur"].values
    zc = d["zc"].values

    z_scale = 0.5 * (Lc + Ls)
    u = (zc / z_scale) ** 2
    # Approximate closed-form Nd (Eq. 16 of C3-3 PDF) & chi_eff as physics-informed input!
    Nd = 1.0 - (np.sqrt(Ls**2 + rs**2) - rs) / Ls
    chi_eff = (mur - 1.0) / (1.0 + Nd * (mur - 1.0))

    X = np.column_stack([
        u,
        np.log(rs),
        np.log(rin),
        np.log(rout),
        np.log(Lc),
        np.log(Ls),
        (rs / rin) ** 2,
        np.log(chi_eff),
        np.log10(mur),
    ]).astype(np.float64)

    du_dz_m = (2.0 * zc / (z_scale ** 2)) * 1000.0
    NI2 = (d["Nt"].values * d["Icoil"].values) ** 2
    y_logW = np.log(d["Wco"].values / NI2)
    return X, du_dz_m, NI2, y_logW, d["Fz"].values, d["Wco"].values


X_tr_raw, du_tr, NI2_tr, y_tr, F_tr, W_tr = build_features(df_train)
X_va_raw, du_va, NI2_va, y_va, F_va, W_va = build_features(df_val)
X_te_raw, du_te, NI2_te, y_te, F_te, W_te = build_features(df_test)

x_mean = X_tr_raw.mean(axis=0)
x_std = X_tr_raw.std(axis=0)
y_mean = float(y_tr.mean())
y_std = float(y_tr.std())

X_tr = (X_tr_raw - x_mean) / x_std
X_va = (X_va_raw - x_mean) / x_std
X_te = (X_te_raw - x_mean) / x_std
dx0_tr, dx0_va, dx0_te = du_tr / x_std[0], du_va / x_std[0], du_te / x_std[0]

LAYER_DIMS = [9, 40, 40, 1]


def unpack(theta):
    Ws, bs = [], []
    idx = 0
    for d_in, d_out in zip(LAYER_DIMS[:-1], LAYER_DIMS[1:]):
        nW = d_in * d_out
        Ws.append(theta[idx:idx + nW].reshape(d_in, d_out))
        idx += nW
        bs.append(theta[idx:idx + d_out])
        idx += d_out
    return Ws, bs


def pack(Ws, bs):
    return np.concatenate([p.ravel() for pair in zip(Ws, bs) for p in pair])


def init_theta(seed):
    r = np.random.default_rng(seed)
    Ws, bs = [], []
    for d_in, d_out in zip(LAYER_DIMS[:-1], LAYER_DIMS[1:]):
        lim = np.sqrt(6.0 / (d_in + d_out))
        Ws.append(r.uniform(-lim, lim, size=(d_in, d_out)))
        bs.append(np.zeros(d_out))
    return pack(Ws, bs)


def forward_and_deriv(theta, X, dx0_dz, NI2):
    Ws, bs = unpack(theta)
    L = len(Ws)
    a = [X]
    da = [np.zeros_like(X)]
    da[0][:, 0] = 1.0
    dt_list, d2t_list = [], []
    for l in range(L - 1):
        z = a[-1] @ Ws[l] + bs[l]
        dz = da[-1] @ Ws[l]
        t = np.tanh(z)
        sech2 = 1.0 - t * t
        a.append(t)
        da.append(sech2 * dz)
        dt_list.append(sech2)
        d2t_list.append(-2.0 * t * sech2)

    y_norm = (a[-1] @ Ws[-1] + bs[-1]).ravel()
    dy_norm = (da[-1] @ Ws[-1]).ravel()
    y_logW = y_mean + y_std * y_norm
    W_hat = NI2 * np.exp(np.clip(y_logW, -40.0, 10.0))
    F_hat = W_hat * (y_std * dy_norm) * dx0_dz
    return y_logW, W_hat, F_hat, (Ws, bs, a, da, dt_list, d2t_list)


def loss_and_grad(theta, X, dx0_dz, NI2, y_true, F_true, lam_F=15.0, lam_reg=2e-4):
    y_logW, W_hat, F_hat, (Ws, bs, a, da, dt_list, d2t_list) = forward_and_deriv(theta, X, dx0_dz, NI2)
    L = len(Ws)
    N = X.shape[0]
    F_scale2 = 0.025
    err_y = (y_logW - y_true) / y_std
    err_F = F_hat - F_true

    loss_W = float(np.mean(err_y ** 2))
    loss_F = float(np.mean((err_F ** 2) / F_scale2))
    reg = lam_reg * sum(float(np.sum(W * W)) for W in Ws)
    total = loss_W + lam_F * loss_F + reg

    dL_dF = (2.0 * lam_F / (N * F_scale2)) * err_F
    g_y = ((2.0 / N) * err_y + dL_dF * (y_std * F_hat))[:, None]
    g_dy = (dL_dF * (W_hat * y_std * dx0_dz))[:, None]

    dWs = [np.zeros_like(W) for W in Ws]
    dbs = [np.zeros_like(b) for b in bs]
    dWs[-1] = a[-1].T @ g_y + da[-1].T @ g_dy + 2.0 * lam_reg * Ws[-1]
    dbs[-1] = np.sum(g_y, axis=0)
    ga = g_y @ Ws[-1].T
    gda = g_dy @ Ws[-1].T

    for l in range(L - 2, -1, -1):
        dt, d2t = dt_list[l], d2t_list[l]
        dz = da[l] @ Ws[l]
        gz = ga * dt + gda * (d2t * dz)
        gdz = gda * dt
        dWs[l] = a[l].T @ gz + da[l].T @ gdz + 2.0 * lam_reg * Ws[l]
        dbs[l] = np.sum(gz, axis=0)
        if l > 0:
            ga = gz @ Ws[l].T
            gda = gdz @ Ws[l].T

    return total, pack(dWs, dbs), loss_W, loss_F


def r2_score(y_t, y_p):
    return float(1.0 - np.sum((y_p - y_t) ** 2) / np.sum((y_t - y_t.mean()) ** 2))


# Sweep regularization on VAL to pick the cleanest generalizing model
best_val_r2 = -1e9
best_cfg = None
best_theta = None
best_hist = None

for lam_reg in [5e-5, 2e-4, 6e-4]:
    hist = []
    it = [0]
    def obj(th):
        tot, gr, lw, lf = loss_and_grad(th, X_tr, dx0_tr, NI2_tr, y_tr, F_tr, lam_F=15.0, lam_reg=lam_reg)
        it[0] += 1
        if it[0] == 1 or it[0] % 20 == 0:
            hist.append({"epoch": it[0], "total": round(tot, 6), "maxwell": round(lf, 6), "coenergy": round(lw, 6)})
        return tot, gr

    res = minimize(obj, init_theta(42), method="L-BFGS-B", jac=True, options={"maxiter": 600, "ftol": 1e-12})
    _, _, F_tr_p, _ = forward_and_deriv(res.x, X_tr, dx0_tr, NI2_tr)
    _, _, F_va_p, _ = forward_and_deriv(res.x, X_va, dx0_va, NI2_va)
    r2_tr = r2_score(F_tr, F_tr_p)
    r2_va = r2_score(F_va, F_va_p)
    rmse_va = float(np.sqrt(np.mean((F_va_p - F_va) ** 2)))
    print(f"lam_reg={lam_reg:.0e} | nit={res.nit:3d} | TRAIN R²={r2_tr:.5f} | VAL R²={r2_va:.5f} (RMSE={rmse_va*1e3:.2f} mN)")
    if r2_va > best_val_r2:
        best_val_r2 = r2_va
        best_cfg = lam_reg
        best_theta = res.x
        best_hist = hist

print(f"\nSelected best model on VAL: lam_reg={best_cfg:.0e} (VAL R²={best_val_r2:.5f})")

# Evaluate final selected model on TRAIN, VAL, TEST, and 49-pt Design 0 Sweep
_, W_tr_p, F_tr_p, _ = forward_and_deriv(best_theta, X_tr, dx0_tr, NI2_tr)
_, W_va_p, F_va_p, _ = forward_and_deriv(best_theta, X_va, dx0_va, NI2_va)
_, W_te_p, F_te_p, _ = forward_and_deriv(best_theta, X_te, dx0_te, NI2_te)

rmse_te = float(np.sqrt(np.mean((F_te_p - F_te) ** 2)))
mae_te = float(np.mean(np.abs(F_te_p - F_te)))
r2_te_F = r2_score(F_te, F_te_p)
r2_te_W = r2_score(W_te, W_te_p)
rel_W_te = float(np.median(np.abs(W_te_p - W_te) / W_te) * 100.0)

d0_row = df[df["design_id"] == 0].iloc[0]
sw_df = pd.DataFrame({
    "zc": sweep0["zc"].values,
    "rs": d0_row["rs"], "rin": d0_row["rin"], "rout": d0_row["rout"],
    "Lc": d0_row["Lc"], "Ls": d0_row["Ls"], "mur": d0_row["mur"],
    "Nt": d0_row["Nt"], "Icoil": d0_row["Icoil"],
    "Wco": 1e-3, "Fz": sweep0["Fz"].values,
})
X_sw_raw, du_sw, NI2_sw, _, F_sw_true, _ = build_features(sw_df)
X_sw = (X_sw_raw - x_mean) / x_std
t0 = time.perf_counter()
_, W_sw_hat, F_sw_hat, _ = forward_and_deriv(best_theta, X_sw, du_sw / x_std[0], NI2_sw)
sw_ms = (time.perf_counter() - t0) * 1e3
r2_sw = r2_score(F_sw_true, F_sw_hat)
rmse_sw = float(np.sqrt(np.mean((F_sw_hat - F_sw_true) ** 2)))

print(f"[FINAL TEST  13 unseen designs] Force R²={r2_te_F:.5f} | RMSE={rmse_te*1e3:.2f} mN | MAE={mae_te*1e3:.2f} mN | Co-Energy R²={r2_te_W:.5f} (med rel {rel_W_te:.2f}%)")
print(f"[FINAL SWEEP 49-pt Design 0   ] Force R²={r2_sw:.5f} | RMSE={rmse_sw*1e3:.2f} mN | 49-pt time={sw_ms:.3f} ms ({(cst_mean_solve_s*1e3)/(sw_ms/49):,.0f}x faster than CST)")

# Export final weights to BOTH scratch and fluxforge-studio/src/physics/pinnWeights.json!
Ws, bs = unpack(best_theta)
bundle = {
    "name": "cst_coenergy_pinn_v2.json",
    "architecture": "Co-Energy PINN [9 -> 40 -> 40 -> 1] · tanh · Fz = ∂Wco/∂zc",
    "dataset": "CST Studio Suite 2026 (1,451 FEM solves, 121 geometries)",
    "epochs": int(best_hist[-1]["epoch"]),
    "layerDims": LAYER_DIMS,
    "xMean": [round(float(v), 8) for v in x_mean],
    "xStd": [round(float(v), 8) for v in x_std],
    "yMean": round(float(y_mean), 8),
    "yStd": round(float(y_std), 8),
    "weights": [[[round(float(v), 6) for v in row] for row in W] for W in Ws],
    "biases": [[round(float(v), 6) for v in b] for b in bs],
    "lossHistory": best_hist,
    "metrics": {
        "trainR2": round(r2_score(F_tr, F_tr_p), 5),
        "valR2": round(best_val_r2, 5),
        "testR2": round(r2_te_F, 5),
        "testRmseN": round(rmse_te, 5),
        "testMaeN": round(mae_te, 5),
        "testCoEnergyR2": round(r2_te_W, 5),
        "sweep49R2": round(r2_sw, 5),
        "sweep49RmseN": round(rmse_sw, 5),
        "cstMeanSolveSec": round(cst_mean_solve_s, 1),
        "inferenceMs": round(sw_ms / 49.0, 3),
        "speedupFactor": int(round((cst_mean_solve_s * 1e3) / max(sw_ms / 49.0, 0.001))),
    },
    "testParity": [
        {"fem": round(float(ft), 5), "pred": round(float(fp), 5)}
        for ft, fp in zip(F_te, F_te_p)
    ],
    "baselineSweep": [
        {"zs_mm": round(float(z), 2), "Fz_FEM_N": round(float(ft), 5), "Fz_PINN_N": round(float(fp), 5)}
        for z, ft, fp in zip(sweep0["zc"].values, F_sw_true, F_sw_hat)
    ],
}

for dst in [
    os.path.join(OUT_DIR, "cst_coenergy_pinn_v2.json"),
    os.path.join(BASE_DIR, "..", "src", "physics", "pinnWeights.json"),
]:
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(bundle, f)
    print(f"Exported ({os.path.getsize(dst)/1024:.1f} KB) -> {dst}")
