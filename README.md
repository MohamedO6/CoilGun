# FluxForge C3-3 — Coil Gun Electromagnetic Modeling, PINN Surrogate & Experimental Studio

**CIE 328: Electromagnetic Fields and Waves I** · Final Project · Topic C3  
**Zewail City of Science and Technology** · Fall 2026  
**Team C3-3:** Youssef Mohamed · Mohamed Tamer · Omar Ihab · Mazen Adel · Mohammed Soliman  
**Instructor:** Dr. Tamer Ashour Ali  

🚀 **Live Interactive Web Studio:** [https://coil-gun.vercel.app](https://coil-gun.vercel.app)

---

## Repository Structure

```text
CoilGun/
├── src/                                           # Interactive Web Studio (React + TypeScript + Vite)
│   ├── physics/                                   # Exact Biot-Savart, Bessel Nm, Model I/II Galerkin, Live PINN
│   └── components/                                # 2D r-z Coil Cutaway, Slow-Mo Launch, Dedicated PINN Page, KaTeX Theory
├── theory/
│   ├── C3-3_Coil_Gun_Theory.pdf                   # Complete analytical derivation report (Steps 1–4, Appendices A–F)
│   └── C3-3_Coil_Gun_Theory_Simulation.ipynb      # Executed student-friendly Python notebook (all checks & plots)
├── pinn/
│   ├── train_cst_coenergy_pinn.py                 # Reproducible Co-Energy PINN training script (L-BFGS-B + double-backprop)
│   └── cst_data/                                  # 1,451 CST Studio Suite 2026 3D FEM solves (121 designs + 49-pt sweep)
├── experiments/
│   ├── C3-3_Experimental_Velocity_Results.png     # 240 fps optical tracking results & summary table
│   └── videos/                                    # 240 fps slow-mo lab videos (35 ms – 60 ms pulse durations)
└── vercel.json                                    # Auto-deploy configuration for Vercel
```

---

## 1. Analytical & Semi-Exact Electromagnetic Models (`theory/`)
Implements every equation and appendix check from `theory/C3-3_Coil_Gun_Theory.pdf`:
- **Step 1 (Appendix A):** Exact closed-form multilayer coil on-axis field $B_z(z)$, gradient $\partial B_z/\partial z$, and 2D axisymmetric bore field $(B_r, B_z)$.
- **Step 2 (Appendix B):** Volume-averaged (magnetometric) demagnetizing factor $N_m$ via Bessel $J_1$ quadrature and effective susceptibility $\chi_{\text{eff}}$.
- **Step 3a & Step 4 (Appendices C & E):** **Model I** (single dipole-gradient force $F_z^{(I)}$) cross-checked against independent Newton's third law integration of $I\,d\boldsymbol{\ell} \times \mathbf{B}_{\text{dip}}$ around the coil turns (`100.000000%` agreement, rel. error `6.74e-16`).
- **Step 3b (Appendix D):** **Model II** — Full axisymmetric self-consistent magnetization $\mathbf{M}(r,z) = M_r\mathbf{a}_r + M_z\mathbf{a}_z$ solved via Fourier–Bessel Galerkin linear system $(\mathbf{W} - (\mu_r-1)\mathbf{G})\mathbf{x} = (\mu_r-1)\mathbf{h}$ (reciprocity $\|\mathbf{G}-\mathbf{G}^T\|/\|\mathbf{G}\| = 9.12\times 10^{-18}$, all demagnetizing eigenvalues strictly in `(0, 1)`).

---

## 2. Physics-Informed Co-Energy Neural Network (`pinn/`)
Trained on **1,451 real CST Studio Suite 2026 3D FEM solutions** across 121 distinct geometries (`pinn/cst_data/`), holding out **whole designs** for validation and testing (zero leakage):

- **Architecture:** Conservative Co-Energy MLP `[9 → 40 → 40 → 1]` (`tanh`, `2,081` parameters, `32.9 KB` JSON)
- **Hard Physics Constraints:** Predicts $\log(W_{\text{co}} / (N_t I)^2)$ as a strictly even function of $u = (z_c / z_{\text{scale}})^2$ and computes axial force via exact Virtual Work differentiation $F_z = \partial W_{\text{co}} / \partial z_c$ — guaranteeing energy conservation, $F_z(-z_c) \equiv -F_z(z_c)$, $F_z(0) \equiv 0$, and exact $(N_t I)^2$ scaling.

| Evaluation Split | Force $R^2$ | Force RMSE | Co-Energy $R^2$ | Speedup vs. CST (`52.2 s/pt`) |
| :--- | :---: | :---: | :---: | :---: |
| **Validation** (12 unseen designs) | `0.99675` | `7.20 mN` | — | — |
| **Held-Out Test** (13 unseen designs · 158 solves) | **`0.99827`** | **`6.31 mN`** | **`0.99885`** | — |
| **Design 0 Full 49-pt Sweep** (`-60..+60 mm`) | **`0.99982`** | **`3.62 mN`** | — | **`2,517,000×` faster** (`0.021 ms/pt`) |

---

## 3. Experimental Optical Tracking Results (`experiments/`)
240 fps slow-motion lab recordings (`35 ms` – `60 ms` pulse widths) calibrated individually per video against a `1.0 cm` ruler dot grid (`R² > 0.9997`):

![Experimental Exit Velocity Results](experiments/C3-3_Experimental_Velocity_Results.png)

- **Optimal Cutoff Peak:** **`1.071 ± 0.013 m/s`** at **`40 ms`** pulse duration (`R² = 0.9970`).
- **Suck-Back Onset:** Velocities drop at `45 ms` (`0.961 m/s`) and `50 ms` (`0.953 m/s`), with strong braking + mechanical tumble at `60 ms` (`0.628 m/s`).

---

## Local Development

```bash
# Run the interactive web studio
npm install
npm run dev

# Retrain the CST Co-Energy PINN from scratch (~60s on CPU)
python pinn/train_cst_coenergy_pinn.py
```
