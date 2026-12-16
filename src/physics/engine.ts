import { onAxisCoilField } from './coilField';
import { computeDemagnetizing } from './demagnetizing';
import { computeModel1Force, computeReactionCrossCheck } from './model1';
import { solveModel2AtPosition } from './model2';
import { predictPinnAtPosition } from './pinnInference';
import type { DemagResult, Model2Solution, OnAxisField, SimParams, SolverMode, SweepPoint } from './types';

export interface FullSimResult {
  demag: DemagResult;
  fieldAtOrigin: OnAxisField;
  fieldAtSlug: OnAxisField;
  F1AtSlug: number;
  model2AtSlug: Model2Solution;
  reactionCheck: { F_dipole: number; F_reaction: number; relError: number };
  sweep: SweepPoint[];
  sweepTimeMs: number;
  workJ: number;
  exitVelocityMs: number;
  peakF1: number;
  peakF2: number;
  modelGapPct: number;
}

/**
 * Compute full force sweep across z ∈ [-90, +90] mm (step = 5 mm -> 37 points).
 * Because G and its Cholesky factor are cached, the entire real Model II sweep runs in ~40–100 ms.
 */
export function computeForceSweep(p: SimParams, chiEff: number): { sweep: SweepPoint[]; sweepTimeMs: number } {
  const t0 = performance.now();
  const sweep: SweepPoint[] = [];

  for (let z = -90; z <= 90; z += 5) {
    const cf = onAxisCoilField(z * 1e-3, p);
    const F1 = computeModel1Force(z, p, chiEff);
    const m2 = solveModel2AtPosition(z, p, false);
    const pinn = predictPinnAtPosition(z, p);
    sweep.push({
      z,
      Bz_mT: cf.Bz * 1e3,
      dBz: cf.dBz,
      F1,
      F2: m2.Fz,
      Fpinn: pinn.Fz,
    });
  }

  return { sweep, sweepTimeMs: performance.now() - t0 };
}

/** Interpolate force at any z_mm from the precomputed sweep */
export function interpolateForceFromSweep(
  sweep: SweepPoint[],
  z_mm: number,
  mode: SolverMode,
  cutoff: boolean
): number {
  if (cutoff && z_mm > 0) return 0;
  if (sweep.length === 0) return 0;
  const pick = (pt: SweepPoint) => (mode === 'model1' ? pt.F1 : pt.F2);
  if (z_mm <= sweep[0].z) return pick(sweep[0]);
  if (z_mm >= sweep[sweep.length - 1].z) return pick(sweep[sweep.length - 1]);

  for (let i = 0; i < sweep.length - 1; i++) {
    if (z_mm >= sweep[i].z && z_mm <= sweep[i + 1].z) {
      const t = (z_mm - sweep[i].z) / (sweep[i + 1].z - sweep[i].z);
      return pick(sweep[i]) * (1 - t) + pick(sweep[i + 1]) * t;
    }
  }
  return 0;
}

/** Integrate work W_{A→B} = ∫_{-90}^{zs} Fz(z') dz' [Joules] using fine trapezoidal integration */
export function computeWorkFromSweep(
  sweep: SweepPoint[],
  zs_mm: number,
  mode: SolverMode,
  cutoff: boolean
): number {
  const zStart = -90;
  if (zs_mm <= zStart) return 0;
  const steps = 120;
  const dz_mm = (zs_mm - zStart) / steps;
  let sum = 0;
  for (let i = 0; i < steps; i++) {
    const z0 = zStart + i * dz_mm;
    const z1 = z0 + dz_mm;
    const f0 = interpolateForceFromSweep(sweep, z0, mode, cutoff);
    const f1 = interpolateForceFromSweep(sweep, z1, mode, cutoff);
    sum += 0.5 * (f0 + f1) * (dz_mm * 1e-3);
  }
  return sum;
}

/** Run complete physics evaluation for the active state */
export function runFullSimulation(
  p: SimParams,
  mode: SolverMode,
  existingSweep?: SweepPoint[],
  existingSweepTimeMs?: number
): FullSimResult {
  const demag = computeDemagnetizing(p.a, p.L, p.mur);
  const fieldAtOrigin = onAxisCoilField(0, p);
  const fieldAtSlug = onAxisCoilField(p.zs * 1e-3, p);
  const F1AtSlug = computeModel1Force(p.zs, p, demag.chiEff);
  const model2AtSlug = solveModel2AtPosition(p.zs, p, true);
  const reactionCheck = computeReactionCrossCheck(p.zs, p, demag.chiEff);

  let sweep: SweepPoint[];
  let sweepTimeMs: number;
  if (existingSweep && existingSweep.length > 0) {
    sweep = existingSweep;
    sweepTimeMs = existingSweepTimeMs ?? 0;
  } else {
    const res = computeForceSweep(p, demag.chiEff);
    sweep = res.sweep;
    sweepTimeMs = res.sweepTimeMs;
  }

  const workJ = computeWorkFromSweep(sweep, p.zs, mode, p.cutoff);
  const exitVelocityMs = workJ > 0 ? Math.sqrt((2 * workJ) / (p.mass * 1e-3)) : 0;

  let peakF1 = 0;
  let peakF2 = 0;
  for (const pt of sweep) {
    if (pt.z <= 0) {
      if (pt.F1 > peakF1) peakF1 = pt.F1;
      if (pt.F2 > peakF2) peakF2 = pt.F2;
    }
  }
  const modelGapPct = peakF2 > 1e-9 ? ((peakF1 - peakF2) / peakF2) * 100 : 0;

  return {
    demag,
    fieldAtOrigin,
    fieldAtSlug,
    F1AtSlug,
    model2AtSlug,
    reactionCheck,
    sweep,
    sweepTimeMs,
    workJ,
    exitVelocityMs,
    peakF1,
    peakF2,
    modelGapPct,
  };
}
