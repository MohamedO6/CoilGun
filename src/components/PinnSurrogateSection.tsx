import React, { useEffect, useMemo, useRef } from 'react';
import { Upload, Cpu, Layers, Sparkles, X, CheckCircle2 } from 'lucide-react';
import { TRAINED_PINN } from '../physics/pinnInference';
import { computeParityMetrics, parseCstCsv } from '../physics/pinnUtils';
import type { CstDataPoint, PinnWeightsBundle, SweepPoint } from '../physics/types';

interface PinnSurrogateSectionProps {
  sweep: SweepPoint[];
  sweepTimeMs: number;
  cstPoints: CstDataPoint[];
  pinnBundle: PinnWeightsBundle | null;
  datasetLabel: string | null;
  onLoadCstData: (pts: CstDataPoint[], label: string, bundle?: PinnWeightsBundle | null) => void;
  onLoadDesign0Sweep: () => void;
  onClearData: () => void;
}

export const PinnSurrogateSection: React.FC<PinnSurrogateSectionProps> = ({
  sweep,
  sweepTimeMs,
  cstPoints,
  pinnBundle,
  datasetLabel,
  onLoadCstData,
  onLoadDesign0Sweep,
  onClearData,
}) => {
  const lossCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const parityCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const m = TRAINED_PINN.metrics;

  // If user uploaded a custom CSV, compute live parity against it; otherwise show REAL 158 held-out CST test solves!
  const customParity = useMemo(
    () => computeParityMetrics(cstPoints, sweep, pinnBundle?.predictions),
    [cstPoints, sweep, pinnBundle]
  );

  const showingCustom = cstPoints.length > 0 && customParity.pairs.length > 0;
  const parityPairs = showingCustom ? customParity.pairs : TRAINED_PINN.testParity;
  const parityR2 = showingCustom ? customParity.r2 : m.testR2;
  const parityRmse = showingCustom ? customParity.rmse : m.testRmseN;

  // Draw REAL L-BFGS-B Physics-Informed Loss Curve
  useEffect(() => {
    const canvas = lossCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = canvas.clientWidth || 380;
    const H = 210;
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = '#090C0E';
    ctx.fillRect(0, 0, W, H);

    const padL = 46;
    const padR = 14;
    const padT = 16;
    const padB = 26;
    const pW = W - padL - padR;
    const pH = H - padT - padB;

    // Horizontal log-scale gridlines (1e+1 down to 1e-4)
    ctx.strokeStyle = '#141C24';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 5; i++) {
      const gy = padT + (i / 5) * pH;
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + pW, gy);
      ctx.stroke();
    }

    ctx.strokeStyle = '#1E2730';
    ctx.strokeRect(padL, padT, pW, pH);

    const history = pinnBundle?.lossHistory ?? TRAINED_PINN.lossHistory;
    if (history && history.length > 1) {
      const yLog = (v: number) => {
        const lv = Math.log10(Math.max(1e-4, Math.min(10, v)));
        return padT + ((1 - lv) / 5) * pH;
      };

      // Total Loss (violet)
      ctx.strokeStyle = '#818CF8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      history.forEach((pt, i) => {
        const x = padL + (i / (history.length - 1)) * pW;
        const y = yLog(pt.total);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      // Virtual Work Force Loss dW/dz (teal dashed)
      ctx.strokeStyle = '#2DD4BF';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      history.forEach((pt, i) => {
        const x = padL + (i / (history.length - 1)) * pW;
        const y = yLog(pt.maxwell);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.fillStyle = '#8B98A5';
    ctx.font = '400 10px "Space Mono", monospace';
    ctx.fillText('1e+1', 6, padT + 8);
    ctx.fillText('1e-4', 6, padT + pH - 2);
    ctx.fillText('0', padL, H - 7);
    ctx.fillText(`${TRAINED_PINN.epochs} L-BFGS iters`, padL + pW - 96, H - 7);

    ctx.restore();
  }, [pinnBundle]);

  // Draw REAL Parity Plot: Held-Out CST Test Designs (or uploaded CSV)
  useEffect(() => {
    const canvas = parityCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = canvas.clientWidth || 380;
    const H = 210;
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = '#090C0E';
    ctx.fillRect(0, 0, W, H);

    const padL = 46;
    const padR = 14;
    const padT = 16;
    const padB = 26;
    const pW = W - padL - padR;
    const pH = H - padT - padB;

    ctx.strokeStyle = '#1E2730';
    ctx.strokeRect(padL, padT, pW, pH);

    // Ideal y = x diagonal
    ctx.strokeStyle = '#2DD4BF';
    ctx.lineWidth = 1.4;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, padT + pH);
    ctx.lineTo(padL + pW, padT);
    ctx.stroke();
    ctx.setLineDash([]);

    if (parityPairs.length > 0) {
      let minV = 0;
      let maxV = 0.05;
      for (const p of parityPairs) {
        minV = Math.min(minV, p.fem, p.pred);
        maxV = Math.max(maxV, p.fem, p.pred);
      }
      const span = Math.max(0.05, maxV - minV);
      const lo = minV - 0.06 * span;
      const hi = maxV + 0.08 * span;
      const mapX = (v: number) => padL + ((v - lo) / (hi - lo)) * pW;
      const mapY = (v: number) => padT + pH - ((v - lo) / (hi - lo)) * pH;

      ctx.fillStyle = 'rgba(129, 140, 248, 0.85)';
      ctx.strokeStyle = '#090C0E';
      ctx.lineWidth = 0.7;
      for (const pair of parityPairs) {
        ctx.beginPath();
        ctx.arc(mapX(pair.fem), mapY(pair.pred), 2.9, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }

    ctx.fillStyle = '#8B98A5';
    ctx.font = '400 10px "Space Mono", monospace';
    ctx.fillText('PINN', 8, padT + 10);
    ctx.fillText('CST Studio FEM [N]', padL + pW / 2 - 52, H - 7);

    ctx.restore();
  }, [parityPairs]);

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();

    if (file.name.toLowerCase().endsWith('.csv') || file.name.toLowerCase().endsWith('.txt')) {
      const parsed = parseCstCsv(text);
      if (parsed.length > 0) {
        onLoadCstData(parsed, file.name, pinnBundle);
      }
    } else if (file.name.toLowerCase().endsWith('.json')) {
      try {
        const json = JSON.parse(text) as PinnWeightsBundle;
        onLoadCstData(cstPoints, file.name, {
          ...json,
          name: json.name || file.name,
        });
      } catch {
        // Ignore malformed JSON
      }
    }
    e.target.value = '';
  };

  return (
    <section id="pinn-studio" className="flex flex-col gap-5 pt-8 border-t border-[#1E2730]">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex flex-col gap-1.5 max-w-3xl">
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="font-display text-[26px] font-semibold tracking-tight text-[#E6EDF3]">
              CST Studio Co-Energy PINN Surrogate
            </h2>
            <span className="px-2.5 py-0.5 rounded bg-[#112426] border border-[#2DD4BF]/50 text-[#2DD4BF] font-mono text-[11px] inline-flex items-center gap-1">
              <CheckCircle2 className="w-3 h-3" />
              LIVE · R² = {m.testR2.toFixed(4)} (13 Unseen Designs)
            </span>
          </div>
          <p className="text-[14px] text-[#8B98A5] leading-relaxed">
            Trained on <strong className="text-[#E6EDF3] font-medium">1,451 real CST Studio Suite 2026 3D FEM solves</strong> (121 geometries). Predicts magnetic co-energy <span className="font-mono text-[#E6EDF3]">log(W_co / (NI)²)</span> as a strictly even function of <span className="font-mono text-[#E6EDF3]">z_c</span> and computes force via exact Virtual Work differentiation <span className="font-mono text-[#2DD4BF]">F_z = ∂W_co/∂z_c</span> — guaranteeing energy conservation, odd symmetry, and exact <span className="font-mono text-[#E6EDF3]">(NI)²</span> scaling.
          </p>
        </div>
      </div>

      {/* Speedup Benchmark Comparison Strip */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 items-stretch">
        <article className="bg-[#10151A] border border-[#1E2730] rounded p-5 flex flex-col gap-1.5">
          <div className="flex items-center justify-between">
            <span className="text-[12px] font-medium text-[#8B98A5] flex items-center gap-1.5">
              <Layers className="w-3.5 h-3.5 text-[#F4A261]" />
              CST Studio Suite 2026 (FEM)
            </span>
            <span className="font-mono text-[11px] text-[#F4A261]">3D Tetrahedral</span>
          </div>
          <p className="font-mono text-[22px] font-bold text-[#E6EDF3] tabular-nums">
            {m.cstMeanSolveSec.toFixed(1)} s / pt
          </p>
          <p className="text-[13px] text-[#8B98A5]">
            Measured mean wall-clock solve time across 1,451 CST FEM runs (~21 hours total compute).
          </p>
        </article>

        <article className="bg-[#10151A] border border-[#1E2730] rounded p-5 flex flex-col gap-1.5">
          <div className="flex items-center justify-between">
            <span className="text-[12px] font-medium text-[#8B98A5] flex items-center gap-1.5">
              <Cpu className="w-3.5 h-3.5 text-[#2DD4BF]" />
              Model II Galerkin (Live)
            </span>
            <span className="font-mono text-[11px] text-[#2DD4BF]">Fourier–Bessel</span>
          </div>
          <p className="font-mono text-[22px] font-bold text-[#2DD4BF] tabular-nums">
            {sweepTimeMs > 0 ? `${sweepTimeMs.toFixed(0)} ms` : '~80 ms'}
          </p>
          <p className="text-[13px] text-[#8B98A5]">
            Full 37-point axisymmetric sweep solved live in-browser with cached Cholesky factorization.
          </p>
        </article>

        <article className="bg-[#10151A] border border-[#818CF8]/75 rounded p-5 flex flex-col gap-1.5">
          <div className="flex items-center justify-between">
            <span className="text-[12px] font-medium text-[#A5B4FC] flex items-center gap-1.5">
              <Sparkles className="w-3.5 h-3.5 text-[#818CF8]" />
              Co-Energy PINN (Live)
            </span>
            <span className="font-mono text-[11px] text-[#818CF8]">
              {(m.speedupFactor / 1e6).toFixed(2)}M× Faster
            </span>
          </div>
          <p className="font-mono text-[22px] font-bold text-[#818CF8] tabular-nums">
            {m.inferenceMs.toFixed(3)} ms / pt
          </p>
          <p className="text-[13px] text-[#8B98A5]">
            49-pt Design 0 sweep: <span className="font-mono text-[#E6EDF3]">R² = {m.sweep49R2.toFixed(5)}</span> · RMSE = <span className="font-mono text-[#E6EDF3]">{(m.sweep49RmseN * 1e3).toFixed(2)} mN</span>.
          </p>
        </article>
      </div>

      {/* Model & Dataset Slot + Physics-Informed Loss + Parity Plot */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-stretch">
        {/* Slot Card */}
        <article className="lg:col-span-4 bg-[#10151A] border border-[#1E2730] rounded p-5 flex flex-col justify-between gap-4">
          <div className="flex flex-col gap-2">
            <header className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="font-display text-[17px] font-semibold text-[#E6EDF3]">Trained PINN &amp; CST Data</h3>
              <span className="px-2 py-0.5 rounded font-mono text-[11px] bg-[#112426] border border-[#2DD4BF]/50 text-[#2DD4BF]">
                {datasetLabel ? 'Custom CSV Overlay' : 'Weights Active (33 KB)'}
              </span>
            </header>
            <p className="text-[13px] text-[#8B98A5]">
              <span className="font-mono text-[#E6EDF3]">{TRAINED_PINN.architecture}</span> is running live in your browser. Click below to overlay the real 49-pt CST Design 0 sweep or upload any custom CSV.
            </p>
          </div>

          <button
            type="button"
            onClick={onLoadDesign0Sweep}
            className="w-full py-2.5 px-3 rounded bg-[#1E1B4B] hover:bg-[#312E81] text-[#E0E7FF] border border-[#818CF8]/70 text-[12px] font-medium transition-colors cursor-pointer"
          >
            Overlay Real 49-pt CST Design 0 Sweep (R² = {m.sweep49R2.toFixed(4)})
          </button>

          <label className="border border-dashed border-[#2C3845] hover:border-[#818CF8] rounded p-3.5 bg-[#090C0E] hover:bg-[#0D1115] transition-colors cursor-pointer flex items-center justify-center gap-2.5 text-center">
            <Upload className="w-4 h-4 text-[#818CF8] shrink-0" />
            <span className="text-[12px] text-[#8B98A5]">
              {datasetLabel ? datasetLabel : 'Or upload custom CST/Maxwell .csv'}
            </span>
            <input type="file" accept=".csv,.txt,.json" onChange={handleFileUpload} className="hidden" />
          </label>

          {datasetLabel && (
            <button
              type="button"
              onClick={onClearData}
              className="w-full py-1.5 px-3 rounded bg-[#0D1115] hover:bg-[#1A222B] text-[#8B98A5] hover:text-[#E6EDF3] border border-[#1E2730] text-[11px] inline-flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
              <span>Return to 13-Design Held-Out Test Parity</span>
            </button>
          )}
        </article>

        {/* Physics-Informed Loss Tracker */}
        <article className="lg:col-span-4 bg-[#10151A] border border-[#1E2730] rounded p-5 flex flex-col gap-3">
          <header className="flex items-start justify-between gap-2">
            <div>
              <h3 className="font-display text-[17px] font-semibold text-[#E6EDF3]">L-BFGS-B Training Loss</h3>
              <p className="font-mono text-[11px] text-[#8B98A5]">ℒ = ℒ_Wco + λ·ℒ(∂W_co/∂z_c)</p>
            </div>
            <div className="flex items-center gap-2 font-mono text-[10px]">
              <span className="text-[#818CF8]">━ Total</span>
              <span className="text-[#2DD4BF]">╍ ∂W/∂z</span>
            </div>
          </header>
          <div className="bg-[#090C0E] border border-[#1E2730] rounded overflow-hidden mt-auto">
            <canvas ref={lossCanvasRef} className="w-full h-[210px] block" />
          </div>
        </article>

        {/* Parity Plot */}
        <article className="lg:col-span-4 bg-[#10151A] border border-[#1E2730] rounded p-5 flex flex-col gap-3">
          <header className="flex items-start justify-between gap-2">
            <div>
              <h3 className="font-display text-[17px] font-semibold text-[#E6EDF3]">
                {showingCustom ? 'Parity: Uploaded CSV' : 'Parity: 13 Unseen CST Designs'}
              </h3>
              <p className="font-mono text-[11px] text-[#2DD4BF]">
                R² = {parityR2.toFixed(4)} · RMSE = {(parityRmse * 1e3).toFixed(2)} mN
              </p>
            </div>
            <span className="font-mono text-[11px] text-[#8B98A5]">{parityPairs.length} pts</span>
          </header>
          <div className="bg-[#090C0E] border border-[#1E2730] rounded overflow-hidden mt-auto">
            <canvas ref={parityCanvasRef} className="w-full h-[210px] block" />
          </div>
        </article>
      </div>
    </section>
  );
};
