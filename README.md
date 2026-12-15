# FluxForge C3-3 — Coil Gun Physics Studio

Interactive electromagnetic simulation workbench for **CIE 328: Electromagnetic Fields and Waves I** (Final Project · Topic C3, Zewail City, Team C3-3, Instructor: Dr. Tamer Ashour Ali).

## Features
- **Step 1 (Exact Biot–Savart):** Closed-form multilayer thick coil field $B_z(z)$, gradient $\partial B_z / \partial z$, and 2D RK4 magnetic flux streamlines.
- **Step 2 (Demagnetizing Factor):** Volume-averaged magnetometric demagnetizing factor $N_m$ via Gauss–Legendre Bessel $J_1$ quadrature and effective susceptibility $\chi_{\text{eff}}$.
- **Step 3a & 3b (Model I vs. Model II):** Single dipole-gradient force $F_z^{(I)}$ compared live against the full axisymmetric Fourier–Bessel Galerkin solver $(\mathbf{W} - (\mu_r - 1)\mathbf{G})\mathbf{x} = (\mu_r - 1)\mathbf{h}$ with live internal magnetization vectors $\mathbf{M}(r,z)$.
- **Step 4 (Cross-Check):** Independent Newton's third law integration of dipole reaction force on the coil turns.
- **Ballistic Launch Simulation:** RK4 integration of $m \ddot{z}_s = F_z(z_s)$ with toggleable `Auto-Cutoff at z = 0` to compare clean ballistic launch vs. magnetic suck-back oscillation.
- **CST / ANSYS Maxwell PINN Surrogate Hub:** Upload FEM CSV sweeps and PINN training bundles (`.json` / `.onnx`) for live parity ($R^2$, RMSE) and physics-informed loss tracking.

## Local Development
```bash
npm install
npm run dev
```
