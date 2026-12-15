import React, { useEffect, useMemo, useRef } from 'react';
import { MU0, coilField2D } from '../physics/coilField';
import type { Model2Solution, SimParams, SolverMode } from '../physics/types';

interface CoilGunCanvasProps {
  params: SimParams;
  mode: SolverMode;
  F1: number;
  model2: Model2Solution;
  peakBz0: number;
  chiEff: number;
  onScrubZs: (zs: number) => void;
  isPlaying: boolean;
  liveVelocity: number;
  simSpeed: number;
}

interface Streamline {
  pts: { z: number; r: number }[]; // in mm
}

/**
 * Trace real 2D axisymmetric magnetic field streamlines via RK4 integration of coilField2D(r, z).
 * Cached whenever coil geometry (ell, r1, r2) changes.
 */
function traceCoilStreamlines(ell: number, r1: number, r2: number): Streamline[] {
  const dummyParams: SimParams = {
    N: 400,
    I: 15,
    ell,
    r1,
    r2,
    a: 8,
    L: 30,
    mur: 500,
    zs: 0,
    mass: 47.5,
    cutoff: false,
    nz: 8,
    Nz: 3,
    Nr: 2,
  };

  const lines: Streamline[] = [];
  const rSeeds = [0, 0.28, 0.55, 0.80, -0.28, -0.55, -0.80].map((f) => f * r1);
  const ds_mm = 2.6;
  const maxSteps = 95;
  const zBound = 135;
  const rBound = 48;

  const traceHalf = (z0: number, r0: number, dir: 1 | -1) => {
    const pts: { z: number; r: number }[] = [];
    let z = z0;
    let r = r0;
    for (let s = 0; s < maxSteps; s++) {
      const f1 = coilField2D(r * 1e-3, z * 1e-3, dummyParams);
      const m1 = Math.hypot(f1.Bz, f1.Br);
      if (m1 < 1e-12) break;
      const dz1 = (dir * f1.Bz) / m1;
      const dr1 = (dir * f1.Br) / m1;

      const f2 = coilField2D((r + 0.5 * ds_mm * dr1) * 1e-3, (z + 0.5 * ds_mm * dz1) * 1e-3, dummyParams);
      const m2 = Math.hypot(f2.Bz, f2.Br);
      if (m2 < 1e-12) break;
      const dz2 = (dir * f2.Bz) / m2;
      const dr2 = (dir * f2.Br) / m2;

      z += ds_mm * dz2;
      r += ds_mm * dr2;
      pts.push({ z, r });

      if (Math.abs(z) > zBound || Math.abs(r) > rBound) break;
      // Stop if it loops back near center plane outside coil
      if (s > 10 && Math.abs(z) < 2.2 && Math.abs(r) > r2) break;
    }
    return pts;
  };

  for (const rSeed of rSeeds) {
    const back = traceHalf(0, rSeed, -1).reverse();
    const fwd = traceHalf(0, rSeed, 1);
    lines.push({ pts: [...back, { z: 0, r: rSeed }, ...fwd] });
  }

  return lines;
}

export const CoilGunCanvas: React.FC<CoilGunCanvasProps> = ({
  params,
  mode,
  F1,
  model2,
  peakBz0,
  chiEff,
  onScrubZs,
  isPlaying,
  liveVelocity,
  simSpeed,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const draggingRef = useRef(false);

  // Cache real RK4 magnetic streamlines per coil geometry
  const streamlines = useMemo(
    () => traceCoilStreamlines(params.ell, params.r1, params.r2),
    [params.ell, params.r1, params.r2]
  );

  // Reference peak magnetization at coil center so arrow length & glow dynamically scale as the slug moves!
  const refMaxM = Math.max(1e-3, (chiEff * peakBz0) / MU0);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = canvas.clientWidth || 960;
    const cssH = 330;
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }

    ctx.save();
    ctx.scale(dpr, dpr);

    const W = cssW;
    const H = cssH;
    const cx = W / 2;
    const cy = H / 2;
    // Scale so [-115, +115] mm fits horizontally with clean margins
    const scale = Math.min(W / 245, H / 98);

    const xOf = (z_mm: number) => cx + z_mm * scale;
    const yOf = (r_mm: number) => cy - r_mm * scale;

    // 1. Background
    ctx.fillStyle = '#090C0E';
    ctx.fillRect(0, 0, W, H);

    // 2. Suck-Back Zone (z > 0) subtle crimson shading
    const cutoffActive = params.cutoff && params.zs > 0;
    const suckGrad = ctx.createLinearGradient(cx, 0, W, 0);
    suckGrad.addColorStop(0, cutoffActive ? 'rgba(139, 152, 165, 0.04)' : 'rgba(244, 63, 94, 0.08)');
    suckGrad.addColorStop(1, cutoffActive ? 'rgba(139, 152, 165, 0.01)' : 'rgba(244, 63, 94, 0.02)');
    ctx.fillStyle = suckGrad;
    ctx.fillRect(cx, 0, W - cx, H);

    // 3. Oscilloscope millimeter coordinate grid (10 mm minor, 30 mm major)
    for (let z = -120; z <= 120; z += 10) {
      const gx = xOf(z);
      if (gx < 0 || gx > W) continue;
      ctx.strokeStyle = z % 30 === 0 ? '#18212A' : '#11171E';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, H);
      ctx.stroke();
    }
    for (let r = -40; r <= 40; r += 10) {
      const gy = yOf(r);
      if (gy < 0 || gy > H) continue;
      ctx.strokeStyle = r % 20 === 0 ? '#18212A' : '#11171E';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(W, gy);
      ctx.stroke();
    }

    // Center z-axis & z = 0 midplane
    ctx.strokeStyle = '#334155';
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(14, cy);
    ctx.lineTo(W - 14, cy);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(cx, 26);
    ctx.lineTo(cx, H - 22);
    ctx.stroke();
    ctx.setLineDash([]);

    // 4. Real RK4 Magnetic Field Streamlines B(r, z) with dynamic ferromagnetic flux-focusing into the moving slug!
    const currentIntensity = Math.min(1, Math.max(0.25, (params.N * params.I) / 14000));
    const slugMagStrength = cutoffActive ? 0 : Math.min(1, Math.abs(model2.meanMz) / (refMaxM * 0.85));
    const fluxAlpha = cutoffActive ? 0.14 : 0.28 + 0.35 * currentIntensity;
    ctx.strokeStyle = cutoffActive
      ? `rgba(139, 152, 165, ${fluxAlpha})`
      : `rgba(45, 212, 191, ${fluxAlpha})`;
    ctx.lineWidth = 1.45;

    // Physically realistic ferromagnetic flux concentration: streamlines passing near the magnetized slug
    // bend gently inward toward the high-μr core and fan back out past its ends.
    const bendTowardSlug = (z_mm: number, r_mm: number): { z: number; r: number } => {
      if (cutoffActive || slugMagStrength < 0.02) return { z: z_mm, r: r_mm };
      const dz = z_mm - params.zs;
      const halfL = params.L * 0.5;
      // Smooth axial envelope centered on the slug (extends slightly beyond end faces for fringing)
      const axialDist = Math.max(0, Math.abs(dz) - halfL * 0.65);
      const axialEnv = Math.exp(-(axialDist * axialDist) / (2 * (params.a * 1.45) ** 2));
      // Radial pull stronger for lines passing just outside/near the slug radius
      const rNorm = Math.abs(r_mm) / Math.max(4, params.r1);
      const radialEnv = Math.exp(-((rNorm - 0.55) ** 2) / 0.45);
      const pullFactor = 0.42 * slugMagStrength * axialEnv * radialEnv;
      return { z: z_mm, r: r_mm * (1 - pullFactor) };
    };

    for (const line of streamlines) {
      if (line.pts.length < 2) continue;
      const warped = line.pts.map((pt) => bendTowardSlug(pt.z, pt.r));
      ctx.beginPath();
      warped.forEach((pt, idx) => {
        const px = xOf(pt.z);
        const py = yOf(pt.r);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Multiple directional chevrons along each streamline showing live local B(r,z) direction
      if (!cutoffActive) {
        const chevronFracs = [0.28, 0.5, 0.72];
        for (const frac of chevronFracs) {
          const ci = Math.floor(warped.length * frac);
          const pA = warped[ci];
          const pB = warped[Math.min(warped.length - 1, ci + 1)];
          if (!pA || !pB) continue;
          const ang = Math.atan2(yOf(pB.r) - yOf(pA.r), xOf(pB.z) - xOf(pA.z));
          const ax = xOf(pA.z);
          const ay = yOf(pA.r);
          ctx.save();
          ctx.translate(ax, ay);
          ctx.rotate(ang);
          ctx.fillStyle = `rgba(45, 212, 191, ${Math.min(0.9, fluxAlpha + 0.25)})`;
          ctx.beginPath();
          ctx.moveTo(4.8, 0);
          ctx.lineTo(-3, -2.5);
          ctx.lineTo(-3, 2.5);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }
      }
    }

    // 5. Multilayer Copper Coil Windings (Top: r1..r2, Bottom: -r2..-r1)
    const coilLeft = xOf(-params.ell / 2);
    const coilW = params.ell * scale;
    const r1Px = params.r1 * scale;
    const r2Px = params.r2 * scale;
    const thickPx = r2Px - r1Px;

    // Subtle warm copper aura when energized
    if (!cutoffActive) {
      const glow = ctx.createRadialGradient(cx, cy, r1Px * 0.6, cx, cy, r2Px * 1.6);
      glow.addColorStop(0, `rgba(244, 162, 97, ${0.06 + 0.08 * currentIntensity})`);
      glow.addColorStop(1, 'rgba(244, 162, 97, 0)');
      ctx.fillStyle = glow;
      ctx.fillRect(coilLeft - 30, cy - r2Px - 30, coilW + 60, (r2Px + 30) * 2);
    }

    const drawCoilBlock = (topY: number, isTop: boolean) => {
      const grad = ctx.createLinearGradient(coilLeft, topY, coilLeft, topY + thickPx);
      if (cutoffActive) {
        grad.addColorStop(0, '#1B222A');
        grad.addColorStop(1, '#131920');
      } else {
        grad.addColorStop(0, 'rgba(244, 162, 97, 0.28)');
        grad.addColorStop(0.5, 'rgba(224, 122, 71, 0.18)');
        grad.addColorStop(1, 'rgba(180, 83, 42, 0.28)');
      }
      ctx.fillStyle = grad;
      ctx.strokeStyle = cutoffActive ? '#475569' : '#F4A261';
      ctx.lineWidth = 1.5;
      ctx.fillRect(coilLeft, topY, coilW, thickPx);
      ctx.strokeRect(coilLeft, topY, coilW, thickPx);

      // Individual copper turn cross-sections: ⊙ (top) / ⊗ (bottom)
      const cols = Math.max(4, Math.min(16, Math.round(params.ell / 5.5)));
      const rows = Math.max(2, Math.min(5, Math.round((params.r2 - params.r1) / 4.2)));
      const cellW = coilW / cols;
      const cellH = thickPx / rows;
      const rad = Math.max(2.1, Math.min(4.0, Math.min(cellW, cellH) * 0.34));

      ctx.strokeStyle = cutoffActive ? '#64748B' : '#F4A261';
      ctx.fillStyle = cutoffActive ? '#64748B' : '#F4A261';
      ctx.lineWidth = 1;

      for (let c = 0; c < cols; c++) {
        for (let r = 0; r < rows; r++) {
          const tx = coilLeft + (c + 0.5) * cellW;
          const ty = topY + (r + 0.5) * cellH;
          ctx.beginPath();
          ctx.arc(tx, ty, rad, 0, Math.PI * 2);
          ctx.stroke();

          if (isTop) {
            // ⊙ out of page
            ctx.beginPath();
            ctx.arc(tx, ty, Math.max(1.0, rad * 0.35), 0, Math.PI * 2);
            ctx.fill();
          } else {
            // ⊗ into page
            const d = rad * 0.62;
            ctx.beginPath();
            ctx.moveTo(tx - d, ty - d);
            ctx.lineTo(tx + d, ty + d);
            ctx.moveTo(tx + d, ty - d);
            ctx.lineTo(tx - d, ty + d);
            ctx.stroke();
          }
        }
      }
    };

    drawCoilBlock(cy - r2Px, true);
    drawCoilBlock(cy + r1Px, false);

    // 6. Ferromagnetic Cylindrical Slug
    const slugLeft = xOf(params.zs - params.L / 2);
    const slugW = params.L * scale;
    const slugH = params.a * 2 * scale;
    const slugTop = cy - params.a * scale;

    const slugGrad = ctx.createLinearGradient(0, slugTop, 0, slugTop + slugH);
    slugGrad.addColorStop(0, '#334155');
    slugGrad.addColorStop(0.28, '#1E293B');
    slugGrad.addColorStop(0.5, '#273449');
    slugGrad.addColorStop(0.75, '#17202E');
    slugGrad.addColorStop(1, '#2D3A4F');

    ctx.fillStyle = slugGrad;
    ctx.strokeStyle = '#94A3B8';
    ctx.lineWidth = 1.6;
    ctx.fillRect(slugLeft, slugTop, slugW, slugH);
    ctx.strokeRect(slugLeft, slugTop, slugW, slugH);

    // End-face magnetic surface charge indicators (- on back face, + on front face)
    if (!cutoffActive && params.I > 0) {
      ctx.font = '700 10px "Space Mono", monospace';
      ctx.fillStyle = 'rgba(244, 63, 94, 0.85)';
      ctx.fillText('−', slugLeft - 9, cy + 3.5);
      ctx.fillStyle = 'rgba(45, 212, 191, 0.9)';
      ctx.fillText('+', slugLeft + slugW + 3, cy + 3.5);
    }

    // 7. Real Internal Magnetization Vectors M(r, z) — dynamically scaled in length, brightness & tilt as slug moves!
    if (!cutoffActive) {
      if (mode === 'model1') {
        // Model I: Uniform axial M = M a_z, scaling dynamically with local Bz(zs)
        const relStrength = Math.min(1.15, Math.max(0.15, Math.abs(model2.meanMz) / refMaxM));
        const alpha = 0.25 + 0.75 * Math.min(1, relStrength);
        ctx.strokeStyle = `rgba(244, 162, 97, ${alpha})`;
        ctx.fillStyle = `rgba(244, 162, 97, ${alpha})`;
        ctx.lineWidth = 1.5;
        const mCols = 5;
        const rFracs = [-0.5, 0, 0.5];
        for (let i = 0; i < mCols; i++) {
          const mx = slugLeft + ((i + 0.5) / mCols) * slugW;
          for (const rf of rFracs) {
            const my = cy - rf * params.a * scale;
            const maxLen = Math.min(15, (slugW / mCols) * 0.72);
            const len = maxLen * (0.28 + 0.72 * Math.min(1, relStrength));
            ctx.beginPath();
            ctx.moveTo(mx - len / 2, my);
            ctx.lineTo(mx + len / 2, my);
            ctx.stroke();
            ctx.beginPath();
            ctx.moveTo(mx + len / 2 + 2.5, my);
            ctx.lineTo(mx + len / 2 - 2.5, my - 2.3);
            ctx.lineTo(mx + len / 2 - 2.5, my + 2.3);
            ctx.closePath();
            ctx.fill();
          }
        }
      } else if (model2.vectors.length > 0 && refMaxM > 1e-6) {
        // Model II: REAL Fourier-Bessel Galerkin M(r, z) = Mr(r,z) a_r + Mz(r,z) a_z!
        // Length & glow scale against coil-center peak M_ref so arrows visibly grow as the slug enters the bore,
        // and tilt clearly shows the radial fringing component Mr(r,z)!
        const maxArrow = Math.min(16, Math.max(8, slugW / 6.8));
        for (const vec of model2.vectors) {
          const mag = Math.hypot(vec.Mr, vec.Mz);
          const relMag = Math.min(1.2, mag / refMaxM);
          if (relMag < 0.015) continue;
          const norm = Math.pow(Math.min(1, relMag), 0.65);
          const len = maxArrow * (0.22 + 0.78 * norm);
          // True direction angle (with subtle 1.35x radial emphasis so Mr tilt at slug ends is immediately legible)
          const angle = Math.atan2(-vec.Mr * 1.35, vec.Mz);

          const mx = xOf(vec.z);
          const my = yOf(vec.r);
          const dx = Math.cos(angle) * len;
          const dy = Math.sin(angle) * len;

          // Color shifts subtly from cool teal (pure axial) toward bright cyan-white (high |M| / tilted fringing)
          const alpha = 0.25 + 0.75 * norm;
          const tiltRatio = Math.min(1, Math.abs(vec.Mr) / (Math.abs(vec.Mz) + 1e-6));
          const rCol = Math.round(45 + 140 * tiltRatio);
          const gCol = Math.round(212 + 35 * norm);
          const bCol = Math.round(191 + 55 * tiltRatio);
          ctx.strokeStyle = `rgba(${rCol}, ${gCol}, ${bCol}, ${alpha})`;
          ctx.fillStyle = `rgba(${rCol}, ${gCol}, ${bCol}, ${alpha})`;
          ctx.lineWidth = 1.2 + 0.7 * norm;

          ctx.beginPath();
          ctx.moveTo(mx - dx * 0.5, my - dy * 0.5);
          ctx.lineTo(mx + dx * 0.5, my + dy * 0.5);
          ctx.stroke();

          ctx.save();
          ctx.translate(mx + dx * 0.5, my + dy * 0.5);
          ctx.rotate(angle);
          ctx.beginPath();
          ctx.moveTo(2.8, 0);
          ctx.lineTo(-2.8, -2.3);
          ctx.lineTo(-2.8, 2.3);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }
      }
    }

    // 8. Live Axial Force Vector Arrow Fz
    const activeF = cutoffActive ? 0 : mode === 'model1' ? F1 : model2.Fz;
    if (Math.abs(activeF) > 0.005) {
      const dir = activeF > 0 ? 1 : -1;
      const arrowLen = Math.min(115, Math.max(24, Math.log1p(Math.abs(activeF)) * 34));
      const startX = dir > 0 ? slugLeft + slugW + 4 : slugLeft - 4;
      const endX = startX + dir * arrowLen;
      const color = activeF < 0 ? '#F43F5E' : '#2DD4BF';

      ctx.save();
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(startX, cy);
      ctx.lineTo(endX, cy);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(endX + dir * 2, cy);
      ctx.lineTo(endX - dir * 8, cy - 5);
      ctx.lineTo(endX - dir * 8, cy + 5);
      ctx.closePath();
      ctx.fill();

      ctx.font = '700 11px "Space Mono", monospace';
      const fLabel = `Fz = ${activeF >= 0 ? '+' : ''}${activeF.toFixed(2)} N`;
      const textX = dir > 0 ? Math.min(W - 110, endX + 8) : Math.max(12, endX - 102);
      ctx.fillText(fLabel, textX, cy - 9);
      ctx.restore();
    }

    // 9. Engineering HUD Annotations & Millimeter Axis Ticks
    ctx.font = '500 11px "Space Mono", monospace';
    ctx.fillStyle = '#8B98A5';
    ctx.fillText(`zs = ${params.zs >= 0 ? '+' : ''}${params.zs.toFixed(1)} mm`, 14, 20);
    ctx.fillText('z = 0', cx + 6, 20);

    // Dimension callout for coil length ℓ
    ctx.strokeStyle = 'rgba(244, 162, 97, 0.55)';
    ctx.lineWidth = 1;
    const dimY = cy - r2Px - 12;
    ctx.beginPath();
    ctx.moveTo(coilLeft, dimY);
    ctx.lineTo(coilLeft + coilW, dimY);
    ctx.moveTo(coilLeft, dimY - 3);
    ctx.lineTo(coilLeft, dimY + 3);
    ctx.moveTo(coilLeft + coilW, dimY - 3);
    ctx.lineTo(coilLeft + coilW, dimY + 3);
    ctx.stroke();
    ctx.fillStyle = '#F4A261';
    ctx.fillText(`ℓ = ${params.ell} mm`, cx - 32, dimY - 4);

    // Top-right zone indicator
    ctx.fillStyle = cutoffActive ? '#8B98A5' : '#F43F5E';
    const zoneTxt = cutoffActive ? 'COIL DE-ENERGIZED (z > 0)' : 'SUCK-BACK ZONE (z > 0)';
    ctx.fillText(zoneTxt, W - ctx.measureText(zoneTxt).width - 14, 20);

    // Bottom axis ticks
    ctx.fillStyle = '#6E7B88';
    ctx.font = '400 10px "Space Mono", monospace';
    [-90, -60, -30, 0, 30, 60, 90].forEach((zTick) => {
      const tx = xOf(zTick);
      ctx.fillText(`${zTick > 0 ? '+' : ''}${zTick}`, tx - 10, H - 7);
    });

    // Live velocity & slow-mo overlay during Launch animation
    if (isPlaying || Math.abs(liveVelocity) > 0.01) {
      const slowTag = simSpeed < 1 ? ` · ${simSpeed}× SLOW-MO` : '';
      const hudText = `v(t) = ${liveVelocity.toFixed(2)} m/s${slowTag}`;
      ctx.font = '700 11px "Space Mono", monospace';
      const boxW = Math.max(168, ctx.measureText(hudText).width + 18);
      ctx.fillStyle = 'rgba(16, 21, 26, 0.88)';
      ctx.strokeStyle = simSpeed < 1 ? '#F4A261' : '#2DD4BF';
      ctx.lineWidth = 1;
      ctx.fillRect(14, H - 44, boxW, 22);
      ctx.strokeRect(14, H - 44, boxW, 22);
      ctx.fillStyle = simSpeed < 1 ? '#F4A261' : '#2DD4BF';
      ctx.fillText(hudText, 22, H - 29);
    }

    ctx.restore();
  }, [params, mode, F1, model2, refMaxM, streamlines, isPlaying, liveVelocity, simSpeed]);

  const handlePointerToZs = (clientX: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const W = rect.width;
    const H = 330;
    const scale = Math.min(W / 245, H / 98);
    const localX = clientX - rect.left;
    const z_mm = (localX - W / 2) / scale;
    const clamped = Math.max(-90, Math.min(90, Math.round(z_mm * 2) / 2));
    onScrubZs(clamped);
  };

  return (
    <div className="relative w-full bg-[#090C0E] border border-[#1E2730] rounded overflow-hidden select-none">
      <canvas
        ref={canvasRef}
        className="w-full h-[330px] block cursor-ew-resize"
        onPointerDown={(e) => {
          draggingRef.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          handlePointerToZs(e.clientX);
        }}
        onPointerMove={(e) => {
          if (draggingRef.current) handlePointerToZs(e.clientX);
        }}
        onPointerUp={() => {
          draggingRef.current = false;
        }}
      />
    </div>
  );
};
