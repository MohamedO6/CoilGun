import { GL8_W, GL8_X } from './bessel';
import { MU0, onAxisCoilField } from './coilField';
import type { SimParams } from './types';

/**
 * Step 3a (Eq. 4, Appendix C): Model I dipole-gradient axial force
 *   Fz^(I)(zs) = (χ_eff * π a^2 L / μ0) * Bz(zs) * (∂Bz/∂z)|_{z=zs}
 */
export function computeModel1Force(zs_mm: number, p: SimParams, chiEff: number): number {
  const a = p.a * 1e-3;
  const L = p.L * 1e-3;
  const zs = zs_mm * 1e-3;
  const V = Math.PI * a * a * L;
  const field = onAxisCoilField(zs, p);
  return ((chiEff * V) / MU0) * field.Bz * field.dBz;
}

/**
 * Step 4 (Appendix E): Independent cross-check by integrating the exact dipole field
 * reaction around the coil winding turns and applying Newton's third law:
 *   F_slug = -F_coil = +∬ (3 μ0 m Jφ r'^2 (z' - zs)) / (2 [r'^2 + (z' - zs)^2]^(5/2)) dr' dz'
 */
export function computeReactionCrossCheck(zs_mm: number, p: SimParams, chiEff: number): {
  F_dipole: number;
  F_reaction: number;
  relError: number;
} {
  const a = p.a * 1e-3;
  const L = p.L * 1e-3;
  const zs = zs_mm * 1e-3;
  const r1 = p.r1 * 1e-3;
  const r2 = p.r2 * 1e-3;
  const ell = p.ell * 1e-3;
  const V = Math.PI * a * a * L;

  const field = onAxisCoilField(zs, p);
  const m = (chiEff * V * field.Bz) / MU0; // induced dipole moment [A·m^2]
  const F_dipole = m * field.dBz;

  // Integrate reaction over coil cross-section using 2D 8x8 Gauss-Legendre
  const rMid = 0.5 * (r1 + r2);
  const rHalf = 0.5 * (r2 - r1);
  const zHalf = 0.5 * ell;

  let integral = 0;
  for (let ir = 0; ir < 8; ir++) {
    const rp = rMid + rHalf * GL8_X[ir];
    const wr = rHalf * GL8_W[ir];
    const rp2 = rp * rp;
    for (let iz = 0; iz < 8; iz++) {
      const zp = zHalf * GL8_X[iz];
      const wz = zHalf * GL8_W[iz];
      const dz = zp - zs;
      const R2 = rp2 + dz * dz;
      const R5 = R2 * R2 * Math.sqrt(R2);
      integral += wr * wz * ((rp2 * dz) / R5);
    }
  }

  const F_reaction = 1.5 * MU0 * m * field.Jphi * integral;
  const denom = Math.max(1e-12, Math.abs(F_dipole));
  const relError = Math.abs(F_dipole - F_reaction) / denom;

  return { F_dipole, F_reaction, relError };
}
