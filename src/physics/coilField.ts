import { ellipticKE, GL8_W, GL8_X } from './bessel';
import type { OnAxisField, SimParams } from './types';

export const MU0 = 4 * Math.PI * 1e-7;

/** Auxiliary function g(u) from Eq. (1) */
export function gFunc(u: number, r1: number, r2: number): number {
  const s1 = Math.sqrt(r1 * r1 + u * u);
  const s2 = Math.sqrt(r2 * r2 + u * u);
  return u * Math.log((r2 + s2) / (r1 + s1));
}

/** Auxiliary derivative h(u) = dg/du from Eq. (1) & Appendix A.3 */
export function hFunc(u: number, r1: number, r2: number): number {
  const s1 = Math.sqrt(r1 * r1 + u * u);
  const s2 = Math.sqrt(r2 * r2 + u * u);
  return Math.log((r2 + s2) / (r1 + s1)) - r2 / s2 + r1 / s1;
}

/** Second derivative dh/du for off-axis correction check (Appendix A.5) */
export function dhFunc(u: number, r1: number, r2: number): number {
  const s1 = Math.sqrt(r1 * r1 + u * u);
  const s2 = Math.sqrt(r2 * r2 + u * u);
  const s1_3 = s1 * s1 * s1;
  const s2_3 = s2 * s2 * s2;
  // d/du [ln(r+s) - r/s] = u / (s*(r+s)) + r*u / s^3 = (u/s)*(1/(r+s) + r/s^2)
  const t2 = (u / s2) * (1 / (r2 + s2)) + (r2 * u) / s2_3;
  const t1 = (u / s1) * (1 / (r1 + s1)) + (r1 * u) / s1_3;
  return t2 - t1;
}

/**
 * Exact Step 1 on-axis magnetic field Bz(z) and gradient ∂Bz/∂z (Eq. 2)
 * @param z_m axial coordinate in meters
 */
export function onAxisCoilField(z_m: number, p: SimParams): OnAxisField {
  const r1 = p.r1 * 1e-3;
  const r2 = p.r2 * 1e-3;
  const ell = p.ell * 1e-3;
  const Jphi = (p.N * p.I) / (ell * (r2 - r1));
  const K = (MU0 * Jphi) / 2;

  const uPlus = z_m + ell / 2;
  const uMinus = z_m - ell / 2;

  const Bz = K * (gFunc(uPlus, r1, r2) - gFunc(uMinus, r1, r2));
  const dBz = K * (hFunc(uPlus, r1, r2) - hFunc(uMinus, r1, r2));
  const d2Bz = K * (dhFunc(uPlus, r1, r2) - dhFunc(uMinus, r1, r2));

  return { Bz, dBz, d2Bz, K, Jphi };
}

/**
 * Exact magnetic field (Br, Bz) of a single current loop of radius a at z0
 * using complete elliptic integrals K(m), E(m) via AGM.
 */
function singleLoopField(r: number, z: number, a: number, z0: number, current: number): { Br: number; Bz: number } {
  const dz = z - z0;
  const ar = Math.abs(r);
  if (ar < 1e-7) {
    const denom = Math.pow(a * a + dz * dz, 1.5);
    return { Br: 0, Bz: (MU0 * current * a * a) / (2 * denom) };
  }
  const alpha2 = (a - ar) * (a - ar) + dz * dz;
  const beta2 = (a + ar) * (a + ar) + dz * dz;
  if (alpha2 < 1e-12) {
    // Soften singularity directly on a discrete filament
    return { Br: 0, Bz: 0 };
  }
  const beta = Math.sqrt(beta2);
  const m = Math.min(1 - 1e-12, (4 * a * ar) / beta2);
  const { K, E } = ellipticKE(m);
  const pref = (MU0 * current) / (2 * Math.PI * beta);
  const Bz = pref * (K + ((a * a - ar * ar - dz * dz) / alpha2) * E);
  const BrMag = (pref * dz / ar) * (-K + ((a * a + ar * ar + dz * dz) / alpha2) * E);
  return { Br: r < 0 ? -BrMag : BrMag, Bz };
}

/**
 * Exact 2D axisymmetric magnetic field (Br, Bz) of the multilayer thick coil
 * anywhere in the r-z plane (used for real magnetic flux streamline tracing!).
 */
export function coilField2D(r_m: number, z_m: number, p: SimParams): { Br: number; Bz: number } {
  const r1 = p.r1 * 1e-3;
  const r2 = p.r2 * 1e-3;
  const ell = p.ell * 1e-3;
  const Jphi = (p.N * p.I) / (ell * (r2 - r1));

  const nr = 4;
  const nz = 8;
  const dr = (r2 - r1) / nr;
  const dzCoil = ell / nz;
  const dI = Jphi * dr * dzCoil;

  let Br = 0;
  let Bz = 0;

  for (let ir = 0; ir < nr; ir++) {
    const rp = r1 + (ir + 0.5) * dr;
    for (let iz = 0; iz < nz; iz++) {
      const zp = -ell / 2 + (iz + 0.5) * dzCoil;
      const f = singleLoopField(r_m, z_m, rp, zp, dI);
      Br += f.Br;
      Bz += f.Bz;
    }
  }
  return { Br, Bz };
}

/**
 * Exact radial integral S(k) = ∫_{r1}^{r2} r' J1(k r') dr' (Appendix D.6)
 * Computed via Gauss-Legendre quadrature (exact and avoids Struve function overflow).
 */
export function radialCoilIntegralS(k: number, r1: number, r2: number, besselJ1Fn: (x: number) => number): number {
  if (k < 1e-12) return 0;
  const span = r2 - r1;
  // Choose subintervals based on oscillation count k*(r2-r1)
  const nSub = Math.max(1, Math.min(8, Math.ceil((k * span) / 4.0)));
  const subLen = span / nSub;
  let sum = 0;
  for (let s = 0; s < nSub; s++) {
    const a = r1 + s * subLen;
    const mid = a + 0.5 * subLen;
    const half = 0.5 * subLen;
    for (let i = 0; i < 8; i++) {
      const rp = mid + half * GL8_X[i];
      sum += half * GL8_W[i] * rp * besselJ1Fn(k * rp);
    }
  }
  return sum;
}
