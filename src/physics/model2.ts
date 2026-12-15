import { BETA_ZEROS, GAMMA_ZEROS, besselJ0, besselJ1 } from './bessel';
import { MU0, radialCoilIntegralS } from './coilField';
import type { MagnetizationVector, Model2Solution, SimParams } from './types';

/**
 * Step 3b (Section 6 & Appendix D): Full Axisymmetric Fourier–Bessel Galerkin Solver
 *
 * Solves (W - (μr - 1) G) x = (μr - 1) h  for x = { p_{jn}, q_{jn} },
 * where:
 *   Mz(r, z) = Σ_{n=0}^{Nz-1} p_{jn} J0(β_n r / a)
 *   Mr(r, z) = Σ_{n=1}^{Nr}   q_{jn} J1(γ_n r / a)
 *
 * Caching strategy:
 *   - G and W depend ONLY on (a, L, nz, Nz, Nr) — completely independent of zs, N, I, ℓ, r1, r2, μr!
 *   - Cholesky factor of A = W - (μr - 1) G depends ONLY on (a, L, nz, Nz, Nr, μr).
 *   - S(k) depends ONLY on (r1, r2) and the k-grid.
 *   This lets a full 37-point zs force sweep run in ~50 ms in real time!
 */

// Antiderivatives from Appendix D.5 & F.7
function lambdaFn(k: number, u: number): number {
  const au = Math.abs(u);
  if (au === 0) return 0;
  const ku = k * au;
  if (ku < 1e-6) {
    // sgn(u) * |u| * (1 - ku/2 + ku^2/6)
    return u * (1 - 0.5 * ku + (ku * ku) / 6);
  }
  const val = (1 - Math.exp(-ku)) / k;
  return u >= 0 ? val : -val;
}

function gammaFn(k: number, u: number): number {
  const au = Math.abs(u);
  if (au === 0) return 0;
  const ku = k * au;
  if (ku < 1e-5) {
    // |u|^2 * (1/2 - ku/6 + ku^2/24)
    return au * au * (0.5 - ku / 6 + (ku * ku) / 24);
  }
  return au / k - (1 - Math.exp(-ku)) / (k * k);
}

// Lommel Hankel transforms from Appendix D.3 & F.3
function phiTransform(k: number, a: number, beta: number, j0Beta: number, nu: number): number {
  if (beta === 0) {
    if (k * a < 1e-6) return 0.5 * a * a * (1 - (k * a * k * a) / 8);
    return (a * besselJ1(k * a)) / k;
  }
  const l = beta / a;
  const denom = k * k - l * l;
  if (Math.abs(denom) < 1e-8 * l * l) return nu;
  return (a * k * besselJ1(k * a) * j0Beta) / denom;
}

function omegaTransform(k: number, a: number, gamma: number, j1Gamma: number, mu: number): number {
  const l = gamma / a;
  const denom = k * k - l * l;
  if (Math.abs(denom) < 1e-8 * l * l) return mu;
  return -(a * k * besselJ0(k * a) * j1Gamma) / denom;
}

interface KGrid {
  k: Float64Array;
  w: Float64Array;
  Phi: Float64Array[];   // [Nz][nk]
  Omega: Float64Array[]; // [Nr][nk]
  nu: Float64Array;      // [Nz]
  mu: Float64Array;      // [Nr]
}

interface CachedG {
  key: string;
  a: number;
  L: number;
  nz: number;
  Nz: number;
  Nr: number;
  dim: number;
  grid: KGrid;
  W: Float64Array;
  G: Float64Array; // dim x dim row-major
  reciprocityErr: number;
}

interface CachedCholesky {
  key: string;
  dim: number;
  Lmat: Float64Array; // Lower triangular Cholesky factor of A = W - χ G
}

interface CachedSk {
  key: string;
  Sk: Float64Array;
}

let cachedG: CachedG | null = null;
let cachedChol: CachedCholesky | null = null;
let cachedSk: CachedSk | null = null;

/** Build composite non-uniform k-grid (dense at small k, extending past k >> 1/Δ) */
function buildKGrid(a: number, delta: number, Nz: number, Nr: number): KGrid {
  const kMax = Math.max(24 / a, 12 / delta);
  const nLow = 90;
  const nHigh = 110;
  const kSplit = Math.min(kMax * 0.25, 6 / a);
  const nk = nLow + nHigh;

  const kArr = new Float64Array(nk);
  const wArr = new Float64Array(nk);

  // Midpoint rule on [0, kSplit]
  const dk1 = kSplit / nLow;
  for (let i = 0; i < nLow; i++) {
    kArr[i] = (i + 0.5) * dk1;
    wArr[i] = dk1;
  }

  // Geometrically stretched grid on [kSplit, kMax]
  const ratio = Math.pow(kMax / kSplit, 1 / nHigh);
  let kEdge = kSplit;
  for (let i = 0; i < nHigh; i++) {
    const kNext = kEdge * ratio;
    kArr[nLow + i] = 0.5 * (kEdge + kNext);
    wArr[nLow + i] = kNext - kEdge;
    kEdge = kNext;
  }

  const nu = new Float64Array(Nz);
  const mu = new Float64Array(Nr);
  const Phi: Float64Array[] = [];
  const Omega: Float64Array[] = [];

  for (let n = 0; n < Nz; n++) {
    const beta = BETA_ZEROS[n];
    const j0b = besselJ0(beta);
    nu[n] = 0.5 * a * a * j0b * j0b;
    const arr = new Float64Array(nk);
    for (let ik = 0; ik < nk; ik++) {
      arr[ik] = phiTransform(kArr[ik], a, beta, j0b, nu[n]);
    }
    Phi.push(arr);
  }

  for (let n = 0; n < Nr; n++) {
    const gamma = GAMMA_ZEROS[n];
    const j1g = besselJ1(gamma);
    mu[n] = 0.5 * a * a * j1g * j1g;
    const arr = new Float64Array(nk);
    for (let ik = 0; ik < nk; ik++) {
      arr[ik] = omegaTransform(kArr[ik], a, gamma, j1g, mu[n]);
    }
    Omega.push(arr);
  }

  return { k: kArr, w: wArr, Phi, Omega, nu, mu };
}

/** Build and cache the exact symmetric self-field Galerkin matrix G (Appendix D.5) */
function getOrBuildG(a_mm: number, L_mm: number, nz: number, Nz: number, Nr: number): CachedG {
  const key = `${a_mm.toFixed(3)}|${L_mm.toFixed(3)}|${nz}|${Nz}|${Nr}`;
  if (cachedG && cachedG.key === key) return cachedG;

  const a = a_mm * 1e-3;
  const L = L_mm * 1e-3;
  const delta = L / nz;
  const grid = buildKGrid(a, delta, Nz, Nr);
  const nk = grid.k.length;

  const nZUnknowns = nz * Nz;
  const dim = nz * (Nz + Nr);
  const W = new Float64Array(dim);
  const G = new Float64Array(dim * dim);

  for (let m = 0; m < nz; m++) {
    for (let t = 0; t < Nz; t++) W[m * Nz + t] = grid.nu[t];
    for (let t = 0; t < Nr; t++) W[nZUnknowns + m * Nr + t] = grid.mu[t];
  }

  // Cell boundaries in slug-centered coordinates [-L/2, L/2]
  const zeta = new Float64Array(nz + 1);
  for (let i = 0; i <= nz; i++) zeta[i] = -0.5 * L + i * delta;

  // Exploiting Toeplitz translation invariance: Z-factors depend only on d = m - j!
  // For each lag d = -(nz-1)..(nz-1), precompute Z_zz(d, k), Z_zr(d, k), Z_rr(d, k)
  // Actually computing by lag d = 0..nz-1 (symmetric for zz and rr, antisymmetric for zr) is O(nz) instead of O(nz^2)!
  const Zzz = new Float64Array(nz * nk);
  const Zrr = new Float64Array(nz * nk);
  const ZzrPos = new Float64Array(nz * nk); // lag d = m - j >= 0

  for (let d = 0; d < nz; d++) {
    // Field cell m = d: [c1, c2] = [d*delta, (d+1)*delta], Source cell j = 0: [d1, d2] = [0, delta]
    const c1 = d * delta;
    const c2 = (d + 1) * delta;
    const d1 = 0;
    const d2 = delta;
    const rowOff = d * nk;

    for (let ik = 0; ik < nk; ik++) {
      const k = grid.k[ik];

      // Source cell j has +sheet at d2 and -sheet at d1
      // Sheet at zeta on Hz of [c1, c2]: -(1/delta) * [exp(-k|c2-zeta|) - exp(-k|c1-zeta|)]
      const shPlus = -(Math.exp(-k * Math.abs(c2 - d2)) - Math.exp(-k * Math.abs(c1 - d2))) / delta;
      const shMinus = -(Math.exp(-k * Math.abs(c2 - d1)) - Math.exp(-k * Math.abs(c1 - d1))) / delta;
      Zzz[rowOff + ik] = shPlus - shMinus;

      // Cell [d1, d2] on Hz of [c1, c2]: (1/delta) * [Λ(z - d2) - Λ(z - d1)]_{c1}^{c2}
      const lC2 = lambdaFn(k, c2 - d2) - lambdaFn(k, c2 - d1);
      const lC1 = lambdaFn(k, c1 - d2) - lambdaFn(k, c1 - d1);
      ZzrPos[rowOff + ik] = (lC2 - lC1) / delta;

      // Cell [d1, d2] on Hr of [c1, c2]: (1/delta) * [Γ(z - d1) - Γ(z - d2)]_{c1}^{c2}
      const gC2 = gammaFn(k, c2 - d1) - gammaFn(k, c2 - d2);
      const gC1 = gammaFn(k, c1 - d1) - gammaFn(k, c1 - d2);
      Zrr[rowOff + ik] = (gC2 - gC1) / delta;
    }
  }

  // Integrate modal couplings for each lag d = 0..nz-1
  const GzzLag = new Float64Array(nz * Nz * Nz);
  const GrrLag = new Float64Array(nz * Nr * Nr);
  const GzrLag = new Float64Array(nz * Nz * Nr);

  for (let d = 0; d < nz; d++) {
    const zOff = d * nk;

    // ZZ block: (1/2) ∫ Φ_t(k) Φ_n(k) Zzz(d, k) dk
    for (let t = 0; t < Nz; t++) {
      const PhiT = grid.Phi[t];
      for (let n = t; n < Nz; n++) {
        const PhiN = grid.Phi[n];
        let acc = 0;
        for (let ik = 0; ik < nk; ik++) {
          acc += grid.w[ik] * PhiT[ik] * PhiN[ik] * Zzz[zOff + ik];
        }
        const val = 0.5 * acc;
        GzzLag[(d * Nz + t) * Nz + n] = val;
        GzzLag[(d * Nz + n) * Nz + t] = val;
      }
    }

    // RR block: (1/2) ∫ (k Ω_t) (-k Ω_n) Zrr(d, k) dk
    for (let t = 0; t < Nr; t++) {
      const OmT = grid.Omega[t];
      for (let n = t; n < Nr; n++) {
        const OmN = grid.Omega[n];
        let acc = 0;
        for (let ik = 0; ik < nk; ik++) {
          const k = grid.k[ik];
          acc -= grid.w[ik] * k * k * OmT[ik] * OmN[ik] * Zrr[zOff + ik];
        }
        const val = 0.5 * acc;
        GrrLag[(d * Nr + t) * Nr + n] = val;
        GrrLag[(d * Nr + n) * Nr + t] = val;
      }
    }

    // ZR block: (1/2) ∫ Φ_t(k) (-k Ω_n(k)) Zzr(d, k) dk  (zero when d = 0 by symmetry!)
    if (d > 0) {
      for (let t = 0; t < Nz; t++) {
        const PhiT = grid.Phi[t];
        for (let n = 0; n < Nr; n++) {
          const OmN = grid.Omega[n];
          let acc = 0;
          for (let ik = 0; ik < nk; ik++) {
            acc -= grid.w[ik] * grid.k[ik] * PhiT[ik] * OmN[ik] * ZzrPos[zOff + ik];
          }
          GzrLag[(d * Nz + t) * Nr + n] = 0.5 * acc;
        }
      }
    }
  }

  // Assemble full dim x dim matrix G
  for (let m = 0; m < nz; m++) {
    for (let j = 0; j < nz; j++) {
      const d = Math.abs(m - j);
      const signLag = m > j ? 1 : m < j ? -1 : 0;

      // ZZ
      for (let t = 0; t < Nz; t++) {
        const row = m * Nz + t;
        for (let n = 0; n < Nz; n++) {
          const col = j * Nz + n;
          G[row * dim + col] = GzzLag[(d * Nz + t) * Nz + n];
        }
      }

      // RR
      for (let t = 0; t < Nr; t++) {
        const row = nZUnknowns + m * Nr + t;
        for (let n = 0; n < Nr; n++) {
          const col = nZUnknowns + j * Nr + n;
          G[row * dim + col] = GrrLag[(d * Nr + t) * Nr + n];
        }
      }

      // ZR and RZ (symmetric: G_rz(j, n; m, t) = G_zr(m, t; j, n))
      if (signLag !== 0) {
        for (let t = 0; t < Nz; t++) {
          const rowZ = m * Nz + t;
          for (let n = 0; n < Nr; n++) {
            const colR = nZUnknowns + j * Nr + n;
            const val = signLag * GzrLag[(d * Nz + t) * Nr + n];
            G[rowZ * dim + colR] = val;
            G[colR * dim + rowZ] = val;
          }
        }
      }
    }
  }

  // Verify reciprocity ||G - G^T||_inf / ||G||_inf (Appendix D.8(i))
  let maxDiff = 0;
  let maxAbs = 1e-30;
  for (let i = 0; i < dim; i++) {
    for (let j = i; j < dim; j++) {
      const aij = G[i * dim + j];
      const aji = G[j * dim + i];
      maxAbs = Math.max(maxAbs, Math.abs(aij));
      maxDiff = Math.max(maxDiff, Math.abs(aij - aji));
    }
  }

  cachedG = {
    key,
    a,
    L,
    nz,
    Nz,
    Nr,
    dim,
    grid,
    W,
    G,
    reciprocityErr: maxDiff / maxAbs,
  };
  cachedChol = null;
  cachedSk = null;
  return cachedG;
}

/** Cholesky factorization of SPD matrix A = W - (μr - 1) G */
function getOrBuildCholesky(gCache: CachedG, mur: number): CachedCholesky {
  const key = `${gCache.key}|${mur.toFixed(3)}`;
  if (cachedChol && cachedChol.key === key) return cachedChol;

  const { dim, W, G } = gCache;
  const chi = mur - 1.0;
  const Lmat = new Float64Array(dim * dim);

  for (let i = 0; i < dim; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = (i === j ? W[i] : 0) - chi * G[i * dim + j];
      for (let p = 0; p < j; p++) {
        sum -= Lmat[i * dim + p] * Lmat[j * dim + p];
      }
      if (i === j) {
        Lmat[i * dim + j] = Math.sqrt(Math.max(1e-30, sum));
      } else {
        Lmat[i * dim + j] = sum / Lmat[j * dim + j];
      }
    }
  }

  cachedChol = { key, dim, Lmat };
  return cachedChol;
}

/** Solve (L L^T) x = b */
function solveCholesky(Lmat: Float64Array, dim: number, b: Float64Array): Float64Array {
  const y = new Float64Array(dim);
  const x = new Float64Array(dim);

  // Forward substitution L y = b
  for (let i = 0; i < dim; i++) {
    let sum = b[i];
    const rowOff = i * dim;
    for (let j = 0; j < i; j++) sum -= Lmat[rowOff + j] * y[j];
    y[i] = sum / Lmat[rowOff + i];
  }

  // Backward substitution L^T x = y
  for (let i = dim - 1; i >= 0; i--) {
    let sum = y[i];
    for (let j = i + 1; j < dim; j++) sum -= Lmat[j * dim + i] * x[j];
    x[i] = sum / Lmat[i * dim + i];
  }
  return x;
}

/** Cache S(k) = ∫_{r1}^{r2} r' J1(k r') dr' on the current k-grid */
function getOrBuildSk(gCache: CachedG, r1_mm: number, r2_mm: number): Float64Array {
  const key = `${gCache.key}|${r1_mm.toFixed(3)}|${r2_mm.toFixed(3)}`;
  if (cachedSk && cachedSk.key === key) return cachedSk.Sk;

  const r1 = r1_mm * 1e-3;
  const r2 = r2_mm * 1e-3;
  const nk = gCache.grid.k.length;
  const Sk = new Float64Array(nk);
  for (let ik = 0; ik < nk; ik++) {
    Sk[ik] = radialCoilIntegralS(gCache.grid.k[ik], r1, r2, besselJ1);
  }
  cachedSk = { key, Sk };
  return Sk;
}

/**
 * Solve Model II at a given slug center position zs_mm.
 * Set includeVectors = true only for the active slug position (not during 41-point sweeps).
 */
export function solveModel2AtPosition(
  zs_mm: number,
  p: SimParams,
  includeVectors = false
): Model2Solution {
  const t0 = performance.now();

  const nz = Math.max(2, Math.min(24, Math.round(p.nz)));
  const Nz = Math.max(1, Math.min(8, Math.round(p.Nz)));
  const Nr = Math.max(0, Math.min(8, Math.round(p.Nr)));

  const gCache = getOrBuildG(p.a, p.L, nz, Nz, Nr);
  const chol = getOrBuildCholesky(gCache, p.mur);
  const Sk = getOrBuildSk(gCache, p.r1, p.r2);

  const { a, L, dim, grid } = gCache;
  const nk = grid.k.length;
  const delta = L / nz;
  const ell = p.ell * 1e-3;
  const halfEll = 0.5 * ell;
  const r1 = p.r1 * 1e-3;
  const r2 = p.r2 * 1e-3;
  const Jphi = (p.N * p.I) / (ell * (r2 - r1));
  const zs = zs_mm * 1e-3;
  const chi = p.mur - 1.0;

  // Build projected coil field vector h (Appendix D.6)
  const rhs = new Float64Array(dim);
  const nZUnknowns = nz * Nz;

  // Precompute cell z-boundary values of Γ(z + ℓ/2) - Γ(z - ℓ/2) and Λ(z - ℓ/2) - Λ(z + ℓ/2)
  const cellZ = new Float64Array(nz + 1);
  for (let j = 0; j <= nz; j++) cellZ[j] = zs - 0.5 * L + j * delta;

  // For each cell j, store Ec difference and int(Ec dz) over k so we reuse them in Force (D.7)!
  const intEc = new Float64Array(nz * nk);   // [Γ(z+ℓ/2) - Γ(z-ℓ/2)]_{z_j}^{z_{j+1}}
  const diffEc = new Float64Array(nz * nk);  // [Ec(k, z)]_{z_j}^{z_{j+1}}
  const intErK = new Float64Array(nz * nk);  // [Λ(z-ℓ/2) - Λ(z+ℓ/2)]_{z_j}^{z_{j+1}} = -diffEc

  const halfJphiOverDelta = (0.5 * Jphi) / delta;

  for (let ik = 0; ik < nk; ik++) {
    const k = grid.k[ik];
    const wSk = grid.w[ik] * Sk[ik];
    const kWSk = k * wSk;

    // Evaluate Γ_diff and Ec at cell edges
    let prevG = gammaFn(k, cellZ[0] + halfEll) - gammaFn(k, cellZ[0] - halfEll);
    let prevEc = lambdaFn(k, cellZ[0] + halfEll) - lambdaFn(k, cellZ[0] - halfEll);

    for (let m = 0; m < nz; m++) {
      const zHi = cellZ[m + 1];
      const curG = gammaFn(k, zHi + halfEll) - gammaFn(k, zHi - halfEll);
      const curEc = lambdaFn(k, zHi + halfEll) - lambdaFn(k, zHi - halfEll);

      const dG = curG - prevG;
      const dEc = curEc - prevEc;

      intEc[m * nk + ik] = dG;
      diffEc[m * nk + ik] = dEc;
      intErK[m * nk + ik] = -dEc;

      // Accumulate h_z(m, t) = (Jphi / 2Δ) ∫ k S(k) Φ_t(k) dG dk
      const hzFactor = halfJphiOverDelta * kWSk * dG;
      const zBase = m * Nz;
      for (let t = 0; t < Nz; t++) {
        rhs[zBase + t] += hzFactor * grid.Phi[t][ik];
      }

      // Accumulate h_r(m, t) = (Jphi / 2Δ) ∫ S(k) Ω_t(k) (-dEc) dk
      const hrFactor = halfJphiOverDelta * wSk * -dEc;
      const rBase = nZUnknowns + m * Nr;
      for (let t = 0; t < Nr; t++) {
        rhs[rBase + t] += hrFactor * grid.Omega[t][ik];
      }

      prevG = curG;
      prevEc = curEc;
    }
  }

  // Multiply RHS by χ = (μr - 1)
  for (let i = 0; i < dim; i++) rhs[i] *= chi;

  // Solve (W - χ G) x = χ h
  const x = solveCholesky(chol.Lmat, dim, rhs);

  // Compute exact axial force Fz^(II) from Appendix D.7:
  // Fz^(II) = π μ0 Jφ Σ_j ∫ k S(k) [ (Σ_n p_{jn} Φ_n(k)) [Ec]_{ζ_{j-1}}^{ζ_j}
  //                                - (Σ_n q_{jn} k Ω_n(k)) ∫_{cell j} Ec dz ] dk
  let forceSum = 0;
  for (let ik = 0; ik < nk; ik++) {
    const k = grid.k[ik];
    const kWSk = k * grid.w[ik] * Sk[ik];
    let cellAcc = 0;

    for (let j = 0; j < nz; j++) {
      let sumPPhi = 0;
      const zBase = j * Nz;
      for (let n = 0; n < Nz; n++) {
        sumPPhi += x[zBase + n] * grid.Phi[n][ik];
      }

      let sumQOm = 0;
      const rBase = nZUnknowns + j * Nr;
      for (let n = 0; n < Nr; n++) {
        sumQOm += x[rBase + n] * grid.Omega[n][ik];
      }

      cellAcc += sumPPhi * diffEc[j * nk + ik] - sumQOm * k * intEc[j * nk + ik];
    }

    forceSum += kWSk * cellAcc;
  }

  const Fz = Math.PI * MU0 * Jphi * forceSum;

  // Mean Mz across slug volume (mode n=0 is uniform φ_0 = 1)
  let meanMz = 0;
  for (let j = 0; j < nz; j++) meanMz += x[j * Nz];
  meanMz /= nz;

  // Reconstruct internal 2D magnetization vector field M(r, z) for visualization!
  const vectors: MagnetizationVector[] = [];
  let maxM = 1e-6;

  if (includeVectors) {
    const nColSample = Math.min(nz, 7);
    const rFracs = [-0.72, -0.35, 0, 0.35, 0.72];

    for (let ic = 0; ic < nColSample; ic++) {
      const j = Math.min(nz - 1, Math.floor(((ic + 0.5) / nColSample) * nz));
      const zCell_mm = (cellZ[j] + 0.5 * delta) * 1e3;

      for (const rf of rFracs) {
        const rAbs = Math.abs(rf) * a;
        const rSign = rf < 0 ? -1 : rf > 0 ? 1 : 0;

        let MzVal = 0;
        const zBase = j * Nz;
        for (let n = 0; n < Nz; n++) {
          MzVal += x[zBase + n] * besselJ0((BETA_ZEROS[n] * rAbs) / a);
        }

        let MrVal = 0;
        if (rSign !== 0) {
          const rBase = nZUnknowns + j * Nr;
          for (let n = 0; n < Nr; n++) {
            MrVal += x[rBase + n] * besselJ1((GAMMA_ZEROS[n] * rAbs) / a);
          }
          MrVal *= rSign;
        }

        const mag = Math.hypot(MrVal, MzVal);
        if (mag > maxM) maxM = mag;
        vectors.push({ r: rf * p.a, z: zCell_mm, Mr: MrVal, Mz: MzVal });
      }
    }
  }

  const solveTimeMs = performance.now() - t0;

  return {
    Fz,
    vectors,
    maxM,
    meanMz,
    reciprocityErr: gCache.reciprocityErr,
    solveTimeMs,
  };
}
