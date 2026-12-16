import rawBundle from './pinnWeights.json';
import type { SimParams } from './types';

export interface TrainedPinnBundle {
  name: string;
  architecture: string;
  dataset: string;
  epochs: number;
  layerDims: number[];
  xMean: number[];
  xStd: number[];
  yMean: number;
  yStd: number;
  weights: number[][][];
  biases: number[][];
  lossHistory: { epoch: number; total: number; maxwell: number; coenergy?: number }[];
  metrics: {
    trainR2: number;
    valR2: number;
    testR2: number;
    testRmseN: number;
    testMaeN: number;
    testCoEnergyR2: number;
    sweep49R2: number;
    sweep49RmseN: number;
    cstMeanSolveSec: number;
    inferenceMs: number;
    speedupFactor: number;
  };
  testParity: { fem: number; pred: number }[];
  baselineSweep: { zs_mm: number; Fz_FEM_N: number; Fz_PINN_N: number }[];
}

export const TRAINED_PINN: TrainedPinnBundle = rawBundle as TrainedPinnBundle;

/** Check whether the active coil/slug geometry lies inside the CST training Latin-Hypercube box */
export function isWithinCstDomain(p: SimParams): boolean {
  const gap = p.r1 - p.a;
  const thick = p.r2 - p.r1;
  return (
    p.a >= 2.2 && p.a <= 5.5 &&
    gap >= 0.4 && gap <= 3.0 &&
    thick >= 1.8 && thick <= 11.0 &&
    p.ell >= 9 && p.ell <= 55 &&
    p.L >= 14 && p.L <= 85 &&
    p.mur >= 18 && p.mur <= 2200
  );
}

/**
 * Exact real-time Co-Energy PINN inference with analytical Virtual Work derivative:
 *   y(x) = log(W_co / (N * I)^2)
 *   F_z  = dW_co / dz_c = W_co * (dy / du) * (2 * z_c / z_scale^2) * 1000  [N]
 *
 * Runs in < 0.05 ms per point in pure browser TypeScript!
 */
export function predictPinnAtPosition(zs_mm: number, p: SimParams): { Fz: number; Wco: number } {
  const { weights, biases, xMean, xStd, yMean, yStd } = TRAINED_PINN;

  const rs = p.a;
  const rin = p.r1;
  const rout = p.r2;
  const Lc = p.ell;
  const Ls = p.L;
  const mur = Math.max(2, p.mur);

  const zScale = 0.5 * (Lc + Ls);
  const u = (zs_mm / zScale) ** 2;
  const Nd = 1.0 - (Math.sqrt(Ls * Ls + rs * rs) - rs) / Ls;
  const chiEff = (mur - 1.0) / (1.0 + Nd * (mur - 1.0));

  const rawX = [
    u,
    Math.log(rs),
    Math.log(rin),
    Math.log(rout),
    Math.log(Lc),
    Math.log(Ls),
    (rs / rin) ** 2,
    Math.log(Math.max(1e-6, chiEff)),
    Math.log10(mur),
  ];

  // Standardized input + tangent vector dx/dx0 = [1, 0, ..., 0]
  let a: number[] = rawX.map((v, i) => (v - xMean[i]) / xStd[i]);
  let da: number[] = rawX.map((_, i) => (i === 0 ? 1.0 : 0.0));

  const nLayers = weights.length;
  for (let l = 0; l < nLayers - 1; l++) {
    const W = weights[l];
    const b = biases[l];
    const dIn = W.length;
    const dOut = b.length;
    const nextA = new Array<number>(dOut);
    const nextDa = new Array<number>(dOut);

    for (let j = 0; j < dOut; j++) {
      let z = b[j];
      let dz = 0;
      for (let i = 0; i < dIn; i++) {
        const wij = W[i][j];
        z += a[i] * wij;
        dz += da[i] * wij;
      }
      const t = Math.tanh(z);
      const sech2 = 1.0 - t * t;
      nextA[j] = t;
      nextDa[j] = sech2 * dz;
    }
    a = nextA;
    da = nextDa;
  }

  // Final linear layer
  const Wlast = weights[nLayers - 1];
  const blast = biases[nLayers - 1];
  let yNorm = blast[0];
  let dyNorm = 0;
  for (let i = 0; i < Wlast.length; i++) {
    yNorm += a[i] * Wlast[i][0];
    dyNorm += da[i] * Wlast[i][0];
  }

  const yLogW = yMean + yStd * yNorm;
  const NI2 = (p.N * p.I) ** 2;
  const Wco = NI2 * Math.exp(Math.max(-40, Math.min(10, yLogW)));
  const duDzM = ((2.0 * zs_mm) / (zScale * zScale)) * 1000.0;
  const dx0Dz = duDzM / xStd[0];
  const Fz = Wco * (yStd * dyNorm) * dx0Dz;

  return { Fz, Wco };
}
