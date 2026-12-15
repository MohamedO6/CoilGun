import { besselJ1, GL16_W, GL16_X } from './bessel';
import type { DemagResult } from './types';

/**
 * Step 2 (Appendix B): Volume-averaged (magnetometric) demagnetizing factor Nm
 * Eq. (3) / Eq. (19):
 *   Nm = (2a / L) * ∫_0^∞ J1(x)^2 * (1 - exp(-x * L / a)) / x^2 dx
 *
 * Uses composite 16-point Gauss-Legendre quadrature over [0, xMax]
 * plus the exact asymptotic tail correction (a / (π L xMax^2)) since <J1(x)^2> ~ 1/(πx).
 */
export function computeNm(a_m: number, L_m: number): number {
  const aspect = L_m / a_m; // L/a
  const xMax = 60.0;
  const nPanels = 24;
  const panelWidth = xMax / nPanels;

  let integral = 0;
  for (let p = 0; p < nPanels; p++) {
    const x0 = p * panelWidth;
    const mid = x0 + 0.5 * panelWidth;
    const half = 0.5 * panelWidth;
    for (let i = 0; i < 16; i++) {
      const x = mid + half * GL16_X[i];
      const j1 = besselJ1(x);
      const expTerm = x * aspect > 50 ? 1.0 : 1.0 - Math.exp(-x * aspect);
      integral += half * GL16_W[i] * ((j1 * j1 * expTerm) / (x * x));
    }
  }

  // Asymptotic tail: ∫_{xMax}^∞ (1 / (π x^3)) dx = 1 / (2 π xMax^2)
  const tail = 1.0 / (2.0 * Math.PI * xMax * xMax);
  const Nm = ((2.0 * a_m) / L_m) * (integral + tail);
  return Math.min(0.9999, Math.max(1e-6, Nm));
}

/** Appendix B.4: Axial-averaged on-axis demagnetizing factor Nd (Eq. 16) */
export function computeNd(a_m: number, L_m: number): number {
  return 1.0 - (Math.sqrt(L_m * L_m + a_m * a_m) - a_m) / L_m;
}

/** Appendix B.4: Midplane on-axis demagnetizing factor N(0) */
export function computeNMidplane(a_m: number, L_m: number): number {
  return 1.0 - L_m / Math.sqrt(L_m * L_m + 4.0 * a_m * a_m);
}

/** Compute all demagnetizing factors and effective susceptibility χ_eff */
export function computeDemagnetizing(a_mm: number, L_mm: number, mur: number): DemagResult {
  const a_m = a_mm * 1e-3;
  const L_m = L_mm * 1e-3;
  const Nm = computeNm(a_m, L_m);
  const Nd = computeNd(a_m, L_m);
  const Nmid = computeNMidplane(a_m, L_m);
  const chi = mur - 1.0;
  const chiEff = chi / (1.0 + Nm * chi);
  return { Nm, Nd, Nmid, chiEff };
}
