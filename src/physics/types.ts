export type SolverMode = 'model1' | 'model2' | 'both';

export interface SimParams {
  // Coil parameters
  N: number;      // Number of turns
  I: number;      // Steady current [A]
  ell: number;    // Coil length ℓ [mm]
  r1: number;     // Inner winding radius r1 [mm]
  r2: number;     // Outer winding radius r2 [mm]

  // Ferromagnetic slug parameters
  a: number;      // Slug radius a [mm] (must satisfy a < r1)
  L: number;      // Slug length L [mm]
  mur: number;    // Relative permeability μr
  zs: number;     // Slug center position zs [mm]
  mass: number;   // Slug mass [g]
  cutoff: boolean; // Auto-cutoff coil current at z > 0

  // Model II Galerkin discretization
  nz: number;     // Axial cells
  Nz: number;     // Radial modes for Mz (J0)
  Nr: number;     // Radial modes for Mr (J1)
}

export interface OnAxisField {
  Bz: number;     // [T]
  dBz: number;    // ∂Bz/∂z [T/m]
  d2Bz: number;   // ∂²Bz/∂z² [T/m²]
  K: number;      // Prefactor μ0 N I / [2 ℓ (r2 - r1)] [T/m]
  Jphi: number;   // Winding current density [A/m²]
}

export interface DemagResult {
  Nm: number;         // Volume-averaged magnetometric demagnetizing factor (Eq. 3 / 19)
  Nd: number;         // Axial-averaged check (Eq. 16)
  Nmid: number;       // Midplane on-axis check N(0)
  chiEff: number;     // Effective susceptibility χ_eff
}

export interface MagnetizationVector {
  r: number;      // [mm]
  z: number;      // [mm] (world z coordinate)
  Mr: number;     // [A/m]
  Mz: number;     // [A/m]
}

export interface Model2Solution {
  Fz: number;                             // Axial force [N]
  vectors: MagnetizationVector[];         // Internal M(r,z) arrows for visualization
  maxM: number;                           // Peak |M| [A/m]
  meanMz: number;                         // Volume-averaged Mz [A/m]
  reciprocityErr: number;                 // ||G - G^T||_inf / ||G||_inf
  solveTimeMs: number;                    // Computation time [ms]
}

export interface SweepPoint {
  z: number;      // Position [mm]
  Bz_mT: number;  // On-axis Bz [mT]
  dBz: number;    // ∂Bz/∂z [T/m]
  F1: number;     // Model I force [N]
  F2: number;     // Model II force [N]
  Fpinn: number;  // Live CST-trained Co-Energy PINN force [N]
}

export interface CstDataPoint {
  zs_mm: number;
  Fz_FEM_N: number;
  Bz_mT?: number;
}

export interface PinnWeightsBundle {
  name: string;
  architecture?: string;
  epochs?: number;
  lossHistory?: { epoch: number; total: number; maxwell: number }[];
  predictions?: { zs_mm: number; Fz_PINN_N: number }[];
  metrics?: { r2: number; rmse: number; inferenceMs: number };
}

export const DEFAULT_PARAMS: SimParams = {
  N: 400,
  I: 15.0,
  ell: 60,
  r1: 12,
  r2: 24,
  a: 8.0,
  L: 30,
  mur: 500,
  zs: -30,
  mass: 47.5,
  cutoff: true,
  nz: 10,
  Nz: 4,
  Nr: 3,
};

export const PRESETS: Record<string, { label: string; sub: string; params: Partial<SimParams> }> = {
  cst0: {
    label: 'CST Design 0 (Ref)',
    sub: '160T · 5 A · 49-pt FEM',
    params: { N: 160, I: 5, ell: 25, r1: 5.5, r2: 10.3, a: 3.95, L: 61.3, mur: 100, zs: -20, mass: 23.6 },
  },
  lab: {
    label: 'Lab Prototype',
    sub: '400T · 15 A · L = 30 mm',
    params: { N: 400, I: 15, ell: 60, r1: 12, r2: 24, a: 8, L: 30, mur: 500, zs: -30, mass: 47.5 },
  },
  pulse: {
    label: 'High-Current Pulse',
    sub: '600T · 35 A · μr = 1200',
    params: { N: 600, I: 35, ell: 60, r1: 12, r2: 28, a: 9, L: 36, mur: 1200, zs: -30, mass: 72.1 },
  },
  longrod: {
    label: 'Long Rod (L ≫ a)',
    sub: '500T · 18 A · L = 70 mm',
    params: { N: 500, I: 18, ell: 50, r1: 12, r2: 24, a: 6, L: 70, mur: 600, zs: -35, mass: 62.3 },
  },
};
