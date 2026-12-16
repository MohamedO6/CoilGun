import React, { useEffect, useRef } from 'react';
import type { CstDataPoint, PinnWeightsBundle, SolverMode, SweepPoint } from '../physics/types';

interface ChartsProps {
  sweep: SweepPoint[];
  zs: number;
  mode: SolverMode;
  cutoff: boolean;
  inCstDomain: boolean;
  cstPoints: CstDataPoint[];
  pinnBundle: PinnWeightsBundle | null;
  onScrubZs: (zs: number) => void;
}

export const ScientificCharts: React.FC<ChartsProps> = ({
  sweep,
  zs,
  mode,
  cutoff,
  inCstDomain,
  cstPoints,
  pinnBundle,
  onScrubZs,
}) => {
  const fieldRef = useRef<HTMLCanvasElement | null>(null);
  const forceRef = useRef<HTMLCanvasElement | null>(null);
  const draggingRef = useRef(false);

  // 1. Axial Magnetic Field Bz(z) & Gradient ∂Bz/∂z
  useEffect(() => {
    const canvas = fieldRef.current;
    if (!canvas || sweep.length === 0) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = canvas.clientWidth || 460;
    const H = 225;
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }

    ctx.save();
    ctx.scale(dpr, dpr);

    ctx.fillStyle = '#090C0E';
    ctx.fillRect(0, 0, W, H);

    const padL = 52;
    const padR = 16;
    const padT = 18;
    const padB = 28;
    const pW = W - padL - padR;
    const pH = H - padT - padB;
    const midY = padT + pH / 2;

    const xOf = (z: number) => padL + ((z + 90) / 180) * pW;

    let maxB = 1;
    let maxG = 0.1;
    for (const pt of sweep) {
      maxB = Math.max(maxB, Math.abs(pt.Bz_mT));
      maxG = Math.max(maxG, Math.abs(pt.dBz));
    }

    // Gridlines
    ctx.strokeStyle = '#141C24';
    ctx.lineWidth = 1;
    [-60, -30, 0, 30, 60].forEach((zv) => {
      const gx = xOf(zv);
      ctx.beginPath();
      ctx.moveTo(gx, padT);
      ctx.lineTo(gx, padT + pH);
      ctx.stroke();
    });

    ctx.strokeStyle = '#1E2730';
    ctx.strokeRect(padL, padT, pW, pH);
    ctx.beginPath();
    ctx.moveTo(padL, midY);
    ctx.lineTo(padL + pW, midY);
    ctx.stroke();

    // Bz area fill
    ctx.beginPath();
    sweep.forEach((pt, i) => {
      const y = padT + pH - (pt.Bz_mT / (maxB * 1.12)) * (pH * 0.92);
      if (i === 0) ctx.moveTo(xOf(pt.z), y);
      else ctx.lineTo(xOf(pt.z), y);
    });
    ctx.lineTo(xOf(sweep[sweep.length - 1].z), padT + pH);
    ctx.lineTo(xOf(sweep[0].z), padT + pH);
    ctx.closePath();
    const bGrad = ctx.createLinearGradient(0, padT, 0, padT + pH);
    bGrad.addColorStop(0, 'rgba(45, 212, 191, 0.22)');
    bGrad.addColorStop(1, 'rgba(45, 212, 191, 0.01)');
    ctx.fillStyle = bGrad;
    ctx.fill();

    // Bz curve
    ctx.strokeStyle = '#2DD4BF';
    ctx.lineWidth = 2;
    ctx.beginPath();
    sweep.forEach((pt, i) => {
      const y = padT + pH - (pt.Bz_mT / (maxB * 1.12)) * (pH * 0.92);
      if (i === 0) ctx.moveTo(xOf(pt.z), y);
      else ctx.lineTo(xOf(pt.z), y);
    });
    ctx.stroke();

    // ∂Bz/∂z curve (dashed copper)
    ctx.strokeStyle = '#F4A261';
    ctx.lineWidth = 1.6;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    sweep.forEach((pt, i) => {
      const y = midY - (pt.dBz / (maxG * 1.15)) * (pH * 0.46);
      if (i === 0) ctx.moveTo(xOf(pt.z), y);
      else ctx.lineTo(xOf(pt.z), y);
    });
    ctx.stroke();
    ctx.setLineDash([]);

    // Active zs cursor
    const cx = xOf(zs);
    ctx.strokeStyle = 'rgba(230, 237, 243, 0.75)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx, padT);
    ctx.lineTo(cx, padT + pH);
    ctx.stroke();

    // Labels
    ctx.fillStyle = '#8B98A5';
    ctx.font = '400 10px "Space Mono", monospace';
    ctx.fillText(`${maxB.toFixed(0)} mT`, 4, padT + 10);
    ctx.fillText('0 mT', 16, padT + pH - 2);
    ctx.fillText('-90', padL, H - 8);
    ctx.fillText('0 mm', xOf(0) - 13, H - 8);
    ctx.fillText('+90', padL + pW - 22, H - 8);

    ctx.restore();
  }, [sweep, zs]);

  // 2. Axial Force Fz(zs): Model I vs Model II vs CST/PINN
  useEffect(() => {
    const canvas = forceRef.current;
    if (!canvas || sweep.length === 0) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = canvas.clientWidth || 460;
    const H = 225;
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }

    ctx.save();
    ctx.scale(dpr, dpr);

    ctx.fillStyle = '#090C0E';
    ctx.fillRect(0, 0, W, H);

    const padL = 52;
    const padR = 16;
    const padT = 18;
    const padB = 28;
    const pW = W - padL - padR;
    const pH = H - padT - padB;
    const midY = padT + pH / 2;
    const xOf = (z: number) => padL + ((z + 90) / 180) * pW;

    // Suck-back zone tint
    ctx.fillStyle = cutoff ? 'rgba(139, 152, 165, 0.04)' : 'rgba(244, 63, 94, 0.08)';
    ctx.fillRect(xOf(0), padT, pW / 2, pH);

    // Gridlines
    ctx.strokeStyle = '#141C24';
    ctx.lineWidth = 1;
    [-60, -30, 0, 30, 60].forEach((zv) => {
      const gx = xOf(zv);
      ctx.beginPath();
      ctx.moveTo(gx, padT);
      ctx.lineTo(gx, padT + pH);
      ctx.stroke();
    });

    ctx.strokeStyle = '#1E2730';
    ctx.strokeRect(padL, padT, pW, pH);
    ctx.beginPath();
    ctx.moveTo(padL, midY);
    ctx.lineTo(padL + pW, midY);
    ctx.stroke();

    let maxF = 0.05;
    for (const pt of sweep) {
      maxF = Math.max(maxF, Math.abs(pt.F1), Math.abs(pt.F2), inCstDomain ? Math.abs(pt.Fpinn) : 0);
    }
    for (const c of cstPoints) {
      maxF = Math.max(maxF, Math.abs(c.Fz_FEM_N));
    }

    const yF = (f: number) => midY - (f / (maxF * 1.15)) * (pH * 0.47);

    // Model I dashed amber
    if (mode === 'model1' || mode === 'both') {
      ctx.strokeStyle = '#F4A261';
      ctx.lineWidth = 1.7;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      sweep.forEach((pt, i) => {
        const val = cutoff && pt.z > 0 ? 0 : pt.F1;
        if (i === 0) ctx.moveTo(xOf(pt.z), yF(val));
        else ctx.lineTo(xOf(pt.z), yF(val));
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Model II solid cyan-teal
    if (mode === 'model2' || mode === 'both') {
      ctx.strokeStyle = '#2DD4BF';
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      sweep.forEach((pt, i) => {
        const val = cutoff && pt.z > 0 ? 0 : pt.F2;
        if (i === 0) ctx.moveTo(xOf(pt.z), yF(val));
        else ctx.lineTo(xOf(pt.z), yF(val));
      });
      ctx.stroke();
    }

    // Live CST-Trained Co-Energy PINN curve (violet, when in CST Latin-Hypercube domain)
    if (inCstDomain && mode === 'both') {
      ctx.strokeStyle = '#818CF8';
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      sweep.forEach((pt, i) => {
        const val = cutoff && pt.z > 0 ? 0 : pt.Fpinn;
        if (i === 0) ctx.moveTo(xOf(pt.z), yF(val));
        else ctx.lineTo(xOf(pt.z), yF(val));
      });
      ctx.stroke();
    }

    // Uploaded / Reference CST FEM points (bright violet/white-rimmed dots)
    if (cstPoints.length > 0) {
      ctx.fillStyle = '#C7D2FE';
      ctx.strokeStyle = '#4F46E5';
      ctx.lineWidth = 1.2;
      for (const pt of cstPoints) {
        if (pt.zs_mm < -90 || pt.zs_mm > 90) continue;
        const val = cutoff && pt.zs_mm > 0 ? 0 : pt.Fz_FEM_N;
        ctx.beginPath();
        ctx.arc(xOf(pt.zs_mm), yF(val), 3.1, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    } else if (pinnBundle?.predictions && pinnBundle.predictions.length > 0) {
      ctx.fillStyle = '#818CF8';
      for (const pt of pinnBundle.predictions) {
        if (pt.zs_mm < -90 || pt.zs_mm > 90) continue;
        const val = cutoff && pt.zs_mm > 0 ? 0 : pt.Fz_PINN_N;
        ctx.beginPath();
        ctx.arc(xOf(pt.zs_mm), yF(val), 2.8, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Active zs cursor
    const cx = xOf(zs);
    ctx.strokeStyle = 'rgba(230, 237, 243, 0.75)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx, padT);
    ctx.lineTo(cx, padT + pH);
    ctx.stroke();

    // Axis labels
    ctx.fillStyle = '#8B98A5';
    ctx.font = '400 10px "Space Mono", monospace';
    ctx.fillText(`+${maxF.toFixed(1)}N`, 4, padT + 10);
    ctx.fillText(`-${maxF.toFixed(1)}N`, 4, padT + pH - 2);
    ctx.fillText('-90', padL, H - 8);
    ctx.fillText('0 mm', xOf(0) - 13, H - 8);
    ctx.fillText('+90', padL + pW - 22, H - 8);

    ctx.restore();
  }, [sweep, zs, mode, cutoff, inCstDomain, cstPoints, pinnBundle]);

  const scrubFromForceChart = (clientX: number) => {
    const canvas = forceRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const padL = 52;
    const padR = 16;
    const localX = clientX - rect.left;
    const frac = Math.min(1, Math.max(0, (localX - padL) / (rect.width - padL - padR)));
    onScrubZs(Math.round((-90 + frac * 180) * 2) / 2);
  };

  return (
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
      {/* Left Chart: Bz(z) & ∂Bz/∂z */}
      <article className="bg-[#10151A] border border-[#1E2730] rounded p-4 flex flex-col gap-2.5">
        <header className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-display text-[15px] font-semibold text-[#E6EDF3]">
            Axial Field B<sub>z</sub>(z) &amp; Gradient ∂B<sub>z</sub>/∂z
          </h2>
          <div className="flex items-center gap-3 font-mono text-[11px]">
            <span className="text-[#2DD4BF]">━ Bz [mT]</span>
            <span className="text-[#F4A261]">╍ ∂Bz/∂z</span>
          </div>
        </header>
        <div className="bg-[#090C0E] border border-[#1E2730] rounded overflow-hidden">
          <canvas ref={fieldRef} className="w-full h-[225px] block" />
        </div>
      </article>

      {/* Right Chart: Fz(zs) Model I vs Model II vs CST/PINN */}
      <article className="bg-[#10151A] border border-[#1E2730] rounded p-4 flex flex-col gap-2.5">
        <header className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-display text-[15px] font-semibold text-[#E6EDF3]">
            Axial Force F<sub>z</sub>(z<sub>s</sub>) Comparison
          </h2>
          <div className="flex items-center gap-3 font-mono text-[11px]">
            <span className="text-[#2DD4BF]">━ Model II</span>
            <span className="text-[#F4A261]">╍ Model I</span>
            <span className="text-[#818CF8]">
              {cstPoints.length > 0
                ? `• CST FEM (${cstPoints.length})`
                : inCstDomain
                ? '━ Live PINN'
                : '• PINN (CST Domain)'}
            </span>
          </div>
        </header>
        <div className="bg-[#090C0E] border border-[#1E2730] rounded overflow-hidden select-none">
          <canvas
            ref={forceRef}
            className="w-full h-[225px] block cursor-crosshair"
            onPointerDown={(e) => {
              draggingRef.current = true;
              e.currentTarget.setPointerCapture(e.pointerId);
              scrubFromForceChart(e.clientX);
            }}
            onPointerMove={(e) => {
              if (draggingRef.current) scrubFromForceChart(e.clientX);
            }}
            onPointerUp={() => {
              draggingRef.current = false;
            }}
          />
        </div>
      </article>
    </div>
  );
};
