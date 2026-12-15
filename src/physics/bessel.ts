/**
 * Bessel functions J0(x), J1(x), their exact zeros βn and γn,
 * complete elliptic integrals K(m), E(m) via AGM,
 * and Gauss-Legendre quadrature tables.
 */

// Exact zeros of J1(x) with β_0 = 0 (Appendix F.1)
export const BETA_ZEROS: readonly number[] = [
  0.0,
  3.8317059702075125,
  7.015586669815619,
  10.173468135062722,
  13.323691936314223,
  16.470630050877634,
  19.615858510468243,
  22.760084380592772,
  25.903672087618382,
  29.046828534916855,
  32.189679910974405,
  35.332307550083865,
  38.474766234771615,
];

// Exact zeros of J0(x) (Appendix F.1)
export const GAMMA_ZEROS: readonly number[] = [
  2.404825557695773,
  5.520078110286311,
  8.653727912911013,
  11.791534439014281,
  14.930917708487787,
  18.071063967910924,
  21.21163662987926,
  24.352471530749302,
  27.493479132040255,
  30.634606468431976,
  33.77582021357357,
  36.917098353664044,
];

/** Bessel function of the first kind J0(x), accurate to ~1e-8 for all x */
export function besselJ0(x: number): number {
  const ax = Math.abs(x);
  if (ax < 8.0) {
    const y = x * x;
    const ans1 =
      57568490574.0 +
      y *
        (-13362590354.0 +
          y * (651619640.7 + y * (-11214424.18 + y * (77392.33017 + y * -184.9052456))));
    const ans2 =
      57568490411.0 +
      y *
        (1029532985.0 +
          y * (9494680.718 + y * (59272.64853 + y * (267.8532712 + y * 1.0))));
    return ans1 / ans2;
  }
  const z = 8.0 / ax;
  const y = z * z;
  const xx = ax - 0.785398164;
  const ans1 =
    1.0 +
    y *
      (-0.1098628627e-2 +
        y * (0.2734510407e-4 + y * (-0.2073370639e-5 + y * 0.2093887211e-6)));
  const ans2 =
    -0.1562499995e-1 +
    y *
      (0.1430488765e-3 +
        y * (-0.6911147651e-5 + y * (0.7621095161e-6 - y * 0.934945152e-7)));
  return Math.sqrt(0.636619772 / ax) * (Math.cos(xx) * ans1 - z * Math.sin(xx) * ans2);
}

/** Bessel function of the first kind J1(x), accurate to ~1e-8 for all x */
export function besselJ1(x: number): number {
  if (x === 0) return 0;
  const ax = Math.abs(x);
  if (ax < 8.0) {
    const y = x * x;
    const ans1 =
      x *
      (72362614232.0 +
        y *
          (-7895059235.0 +
            y * (242396853.1 + y * (-2972611.439 + y * (15704.4826 + y * -30.16036606)))));
    const ans2 =
      144725228442.0 +
      y *
        (2300535178.0 +
          y * (18583304.74 + y * (99447.43394 + y * (376.9991397 + y * 1.0))));
    return ans1 / ans2;
  }
  const z = 8.0 / ax;
  const y = z * z;
  const xx = ax - 2.356194491;
  const ans1 =
    1.0 +
    y *
      (0.183105e-2 +
        y * (-0.3516396496e-4 + y * (0.2457520174e-5 + y * -0.240337019e-6)));
  const ans2 =
    0.04687499995 +
    y *
      (-0.2002690873e-3 +
        y * (0.8449199096e-5 + y * (-0.88228987e-6 + y * 0.105787412e-6)));
  const ans =
    Math.sqrt(0.636619772 / ax) * (Math.cos(xx) * ans1 - z * Math.sin(xx) * ans2);
  return x < 0 ? -ans : ans;
}

/**
 * Complete elliptic integrals K(m) and E(m) where m = k^2 in [0, 1)
 * Computed via Arithmetic-Geometric Mean (AGM) to ~1e-14 accuracy.
 */
export function ellipticKE(m: number): { K: number; E: number } {
  if (m <= 0) return { K: Math.PI / 2, E: Math.PI / 2 };
  const mc = Math.max(1e-15, 1 - m);
  let a = 1.0;
  let b = Math.sqrt(mc);
  let cSum = m;
  let pow2 = 1.0;

  for (let i = 0; i < 12; i++) {
    const aNext = 0.5 * (a + b);
    const bNext = Math.sqrt(a * b);
    const c = 0.5 * (a - b);
    pow2 *= 2.0;
    cSum += pow2 * c * c;
    a = aNext;
    b = bNext;
    if (c < 1e-14) break;
  }

  const K = Math.PI / (2.0 * a);
  const E = K * (1.0 - 0.5 * cSum);
  return { K, E };
}

/** 8-point Gauss-Legendre nodes and weights on [-1, 1] */
export const GL8_X: readonly number[] = [
  -0.9602898564975363, -0.7966664774136267, -0.525532409916329, -0.1834346424956498,
  0.1834346424956498, 0.525532409916329, 0.7966664774136267, 0.9602898564975363,
];
export const GL8_W: readonly number[] = [
  0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.362683783378362,
  0.362683783378362, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763,
];

/** 16-point Gauss-Legendre nodes and weights on [-1, 1] */
export const GL16_X: readonly number[] = [
  -0.9894009349916499, -0.9445750230732326, -0.8656312023878318, -0.755404408355003,
  -0.6178762444026438, -0.4580167776572274, -0.2816035507792589, -0.0950125098376374,
  0.0950125098376374, 0.2816035507792589, 0.4580167776572274, 0.6178762444026438,
  0.755404408355003, 0.8656312023878318, 0.9445750230732326, 0.9894009349916499,
];
export const GL16_W: readonly number[] = [
  0.0271524594117541, 0.0622535239386479, 0.0951585116824928, 0.1246289712555339,
  0.1495959888165767, 0.1691565193950025, 0.1826034150449236, 0.1894506104550685,
  0.1894506104550685, 0.1826034150449236, 0.1691565193950025, 0.1495959888165767,
  0.1246289712555339, 0.0951585116824928, 0.0622535239386479, 0.0271524594117541,
];
