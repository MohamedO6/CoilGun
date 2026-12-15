import React, { useEffect, useMemo, useRef } from 'react';
import { Upload, Cpu, Layers, Sparkles, X } from 'lucide-react';
import { computeParityMetrics, generateCalibrationPreview, parseCstCsv } from '../physics/pinnUtils';
import type { CstDataPoint, PinnWeightsBundle, SweepPoint } from '../physics/types';

interface PinnSurrogateSectionProps {
  sweep: SweepPoint[];
  sweepTimeMs: number;
  cstPoints: CstDataPoint[];
  pinnBundle: PinnWeightsBundle | null;
  datasetLabel: string | null;
  isPreviewData: boolean;
  onLoadCstData: (pts: CstDataPoint[], label: string, isPreview: boolean, bundle?: PinnWeightsBundle | null) => void;
  onClearData: () => void;
}

export const PinnSurrogateSection: React.FC<PinnSurrogateSectionProps> = ({
  sweep,
  sweepTimeMs,
  cstPoints,
  pinnBundle,
  datasetLabel,
  isPreviewData,
  onLoadCstData,
  onClearData,
}) => {
  const lossCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const parityCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const parity = useMemo(
    () => computeParityMetrics(cstPoints, sweep, pinnBundle?.predictions),
    [cstPoints, sweep, pinnBundle]
  );

  // Draw Physics-Informed Loss Curve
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

    // Horizontal log-scale gridlines (1e-1 to 1e-4)
    ctx.strokeStyle = '#141C24';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 3; i++) {
      const gy = padT + (i / 3) * pH;
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + pW, gy);
      ctx.stroke();
    }

    ctx.strokeStyle = '#1E2730';
    ctx.strokeRect(padL, padT, pW, pH);

    const history = pinnBundle?.lossHistory;
    if (history && history.length > 1) {
      const yLog = (v: number) => {
        const lv = Math.log10(Math.max(1e-4, Math.min(1e-1, v)));
        return padT + ((-1 - lv) / 3) * pH;
      };

      // Total loss (violet)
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

      // Maxwell PDE residual (teal dashed)
      ctx.strokeStyle = '#2DD4BF';
      ctx.lineWidth = 1.5;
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
    } else {
      // Subtle placeholder target envelope
      ctx.strokeStyle = 'rgba(129, 140, 248, 0.25)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      for (let i = 0; i <= 30; i++) {
        const t = i / 30;
        const x = padL + t * pW;
        const y = padT + pH * (0.12 + 0.78 * (1 - Math.exp(-3.4 * t)));
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = '#6E7B88';
      ctx.font = '500 11px "Space Mono", monospace';
      const msg = 'Awaiting PINN training log';
      ctx.fillText(msg, padL + (pW - ctx.measureText(msg).width) / 2, padT + pH / 2 + 4);
    }

    ctx.fillStyle = '#8B98A5';
    ctx.font = '400 10px "Space Mono", monospace';
    ctx.fillText('1e-1', 6, padT + 8);
    ctx.fillText('1e-4', 6, padT + pH - 2);
    ctx.fillText('0', padL, H - 7);
    ctx.fillText(`${pinnBundle?.epochs ? (pinnBundle.epochs / 1000).toFixed(0) + 'k' : '10k'} epochs`, padL + pW - 64, H - 7);

    ctx.restore();
  }, [pinnBundle]);

  // Draw Parity Plot: PINN / Model II vs FEM Ground Truth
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

    if (parity.pairs.length > 0) {
      let maxAbs = 0.1;
      for (const p of parity.pairs) {
        maxAbs = Math.max(maxAbs, Math.abs(p.fem), Math.abs(p.pred));
      }
      const lim = maxAbs * 1.12;
      const mapX = (v: number) => padL + ((v + lim) / (2 * lim)) * pW;
      const mapY = (v: number) => padT + pH - ((v + lim) / (2 * lim)) * pH;

      // Zero crosshairs
      ctx.strokeStyle = '#18212A';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(mapX(0), padT);
      ctx.lineTo(mapX(0), padT + pH);
      ctx.moveTo(padL, mapY(0));
      ctx.lineTo(padL + pW, mapY(0));
      ctx.stroke();

      ctx.fillStyle = '#818CF8';
      ctx.strokeStyle = '#090C0E';
      ctx.lineWidth = 0.8;
      for (const pair of parity.pairs) {
        ctx.beginPath();
        ctx.arc(mapX(pair.fem), mapY(pair.pred), 3.3, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    } else {
      ctx.fillStyle = '#6E7B88';
      ctx.font = '500 11px "Space Mono", monospace';
      const msg = 'Upload CST/Maxwell CSV to evaluate';
      ctx.fillText(msg, padL + (pW - ctx.measureText(msg).width) / 2, padT + pH / 2 + 4);
    }

    ctx.fillStyle = '#8B98A5';
    ctx.font = '400 10px "Space Mono", monospace';
    ctx.fillText('Pred', 8, padT + 10);
    ctx.fillText('FEM Ground Truth [N]', padL + pW / 2 - 58, H - 7);

    ctx.restore();
  }, [parity]);

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();

    if (file.name.toLowerCase().endsWith('.csv') || file.name.toLowerCase().endsWith('.txt')) {
      const parsed = parseCstCsv(text);
      if (parsed.length > 0) {
        onLoadCstData(parsed, file.name, false, pinnBundle);
      }
    } else if (file.name.toLowerCase().endsWith('.json')) {
      try {
        const json = JSON.parse(text) as PinnWeightsBundle;
        onLoadCstData(cstPoints, file.name, false, {
          ...json,
          name: json.name || file.name,
        });
      } catch {
        // Ignore malformed JSON
      }
    } else {
      // .onnx placeholder registration
      onLoadCstData(cstPoints, file.name, false, {
        name: file.name,
        architecture: 'ONNX Runtime Web Surrogate (staged)',
        epochs: 10000,
      });
    }
    e.target.value = '';
  };

  const handleLoadPreview = () => {
    const { femPoints, pinnBundle: bundle } = generateCalibrationPreview(sweep);
    onLoadCstData(femPoints, `calibration_preview (${femPoints.length} pts)`, true, bundle);
  };

  return (
    <section id="pinn-studio" className="flex flex-col gap-5 pt-8 border-t border-[#1E2730]">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex flex-col gap-1.5 max-w-3xl">
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="font-display text-[26px] font-semibold tracking-tight text-[#E6EDF3]">
              CST / Maxwell PINN Surrogate
            </h2>
            <span className="px-2.5 py-0.5 rounded bg-[#1E1B4B] border border-[#818CF8]/40 text-[#C7D2FE] font-mono text-[11px]">
              &gt; 50,000× Speedup Target
            </span>
          </div>
          <p className="text-[14px] text-[#8B98A5] leading-relaxed">
            Accelerate slow 3D FEM sweeps from ANSYS Maxwell or CST Studio Suite using a Physics-Informed Neural Network (PINN) constrained by magnetostatic Maxwell residuals (<span className="font-mono text-[#E6EDF3]">∇·B = 0</span>, odd force symmetry, and Biot–Savart boundary priors).
          </p>
        </div>
      </div>

      {/* Speedup Benchmark Comparison Strip */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 items-stretch">
        <article className="bg-[#10151A] border border-[#1E2730] rounded p-5 flex flex-col gap-1.5">
          <div className="flex items-center justify-between">
            <span className="text-[12px] font-medium text-[#8B98A5] flex items-center gap-1.5">
              <Layers className="w-3.5 h-3.5 text-[#F4A261]" />
              FEM Solver (CST / Maxwell)
            </span>
            <span className="font-mono text-[11px] text-[#F4A261]">3D Tetrahedral</span>
          </div>
          <p className="font-mono text-[22px] font-bold text-[#E6EDF3] tabular-nums">60 – 180 s</p>
          <p className="text-[13px] text-[#8B98A5]">
            Adaptive 3D tetrahedral mesh per parameter sweep. Ground-truth dataset generator for PINN training.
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
            Live browser execution of Appendix D full 37-point axisymmetric sweep with cached Cholesky factorization.
          </p>
        </article>

        <article className="bg-[#10151A] border border-[#818CF8]/70 rounded p-5 flex flex-col gap-1.5">
          <div className="flex items-center justify-between">
            <span className="text-[12px] font-medium text-[#A5B4FC] flex items-center gap-1.5">
              <Sparkles className="w-3.5 h-3.5 text-[#818CF8]" />
              PINN Surrogate Model
            </span>
            <span className="font-mono text-[11px] text-[#818CF8]">&gt; 50,000× Faster</span>
          </div>
          <p className="font-mono text-[22px] font-bold text-[#818CF8] tabular-nums">
            {pinnBundle?.metrics?.inferenceMs ? `${pinnBundle.metrics.inferenceMs.toFixed(2)} ms` : '< 1.0 ms'}
          </p>
          <p className="text-[13px] text-[#8B98A5]">
            Real-time neural inference trained on CST/Maxwell sweeps + physics loss. Slot ready for your trained weights.
          </p>
        </article>
      </div>

      {/* Model & Dataset Slot + Physics-Informed Loss + Parity Plot */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-stretch">
        {/* Slot Card */}
        <article className="lg:col-span-4 bg-[#10151A] border border-[#1E2730] rounded p-5 flex flex-col justify-between gap-4">
          <div className="flex flex-col gap-2">
            <header className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="font-display text-[17px] font-semibold text-[#E6EDF3]">Model &amp; Dataset Slot</h3>
              <span
                className={`px-2 py-0.5 rounded font-mono text-[11px] border ${
                  datasetLabel
                    ? isPreviewData
                      ? 'bg-[#1E1B4B] border-[#818CF8]/50 text-[#C7D2FE]'
                      : 'bg-[#112426] border-[#2DD4BF]/50 text-[#2DD4BF]'
                    : 'bg-[#1A222B] border-[#1E2730] text-[#F4A261]'
                }`}
              >
                {datasetLabel
                  ? isPreviewData
                    ? 'Calibration Preview'
                    : 'Dataset Loaded'
                  : 'Awaiting Trained Weights'}
              </span>
            </header>
            <p className="text-[13px] text-[#8B98A5]">
              Upload CST Studio or ANSYS Maxwell CSV sweep tables (<span className="font-mono text-[#E6EDF3]">zs_mm, Fz_FEM_N</span>) or trained PINN weights (<span className="font-mono text-[#E6EDF3]">.json / .onnx</span>) to overlay live parity.
            </p>
          </div>

          <label className="border border-dashed border-[#2C3845] hover:border-[#818CF8] rounded p-5 bg-[#090C0E] hover:bg-[#0D1115] transition-colors cursor-pointer flex flex-col items-center justify-center text-center gap-2">
            <Upload className="w-6 h-6 text-[#818CF8]" />
            <span className="text-[13px] font-medium text-[#E6EDF3]">
              {datasetLabel ? datasetLabel : 'Drop CST/Maxwell CSV or PINN Weights'}
            </span>
            <span className="font-mono text-[11px] text-[#6E7B88]">
              Accepts .csv · .json · .onnx
            </span>
            <input type="file" accept=".csv,.txt,.json,.onnx" onChange={handleFileUpload} className="hidden" />
          </label>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleLoadPreview}
              className="flex-1 py-2 px-3 rounded bg-[#1E1B4B] hover:bg-[#312E81] text-[#E0E7FF] border border-[#818CF8]/60 text-[12px] font-medium transition-colors cursor-pointer"
            >
              Load Calibration Preview ({sweep.length} pts)
            </button>
            {datasetLabel && (
              <button
                type="button"
                onClick={onClearData}
                title="Clear loaded dataset"
                className="p-2 rounded bg-[#0D1115] hover:bg-[#1A222B] text-[#8B98A5] hover:text-[#E6EDF3] border border-[#1E2730] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            )}
          </div>
        </article>

        {/* Physics-Informed Loss Tracker */}
        <article className="lg:col-span-4 bg-[#10151A] border border-[#1E2730] rounded p-5 flex flex-col gap-3">
          <header className="flex items-start justify-between gap-2">
            <div>
              <h3 className="font-display text-[17px] font-semibold text-[#E6EDF3]">Physics-Informed Loss</h3>
              <p className="font-mono text-[11px] text-[#8B98A5]">ℒ = ℒ_data + λ · ℒ_Maxwell</p>
            </div>
            <div className="flex items-center gap-2 font-mono text-[10px]">
              <span className="text-[#818CF8]">━ Total</span>
              <span className="text-[#2DD4BF]">╍ PDE</span>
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
              <h3 className="font-display text-[17px] font-semibold text-[#E6EDF3]">Parity: Model vs. FEM</h3>
              <p className="font-mono text-[11px] text-[#8B98A5]">
                {parity.pairs.length > 0
                  ? `R² = ${parity.r2.toFixed(4)} · RMSE = ${parity.rmse.toFixed(3)} N`
                  : 'Waiting for FEM points'}
              </p>
            </div>
            <span className="font-mono text-[11px] text-[#2DD4BF]">y = x</span>
          </header>
          <div className="bg-[#090C0E] border border-[#1E2730] rounded overflow-hidden mt-auto">
            <canvas ref={parityCanvasRef} className="w-full h-[210px] block" />
          </div>
        </article>
      </div>
    </section>
  );
};
