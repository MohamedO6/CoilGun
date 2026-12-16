import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Sparkles,
  CheckCircle2,
  AlertTriangle,
  Upload,
  RotateCcw,
  Cpu,
  Layers,
  X,
} from 'lucide-react';
import { TRAINED_PINN, isWithinCstDomain, predictPinnAtPosition } from '../physics/pinnInference';
import { solveModel2AtPosition } from '../physics/model2';
import { computeParityMetrics, parseCstCsv } from '../physics/pinnUtils';
import type { CstDataPoint, SimParams } from '../physics/types';

interface PinnParams {
  rs: number;     // Slug radius [mm] (2.5 - 5.0)
  rin: number;    // Coil inner radius [mm]
  rout: number;   // Coil outer radius [mm]
  Lc: number;     // Coil length [mm] (10 - 50)
  Ls: number;     // Slug length [mm] (15 - 80)
  mur: number;    // Relative permeability (20 - 2000)
  Nt: number;     // Turns (exact (NI)^2 scaling)
  Icoil: number;  // Current [A] (exact (NI)^2 scaling)
  zc: number;     // Slug position [mm]
}

const CST_PRESETS: Record<string, { label: string; sub: string; params: PinnParams; showDesign0Fem?: boolean }> = {
  design0: {
    label: 'CST Design 0 (Ref)',
    sub: '49-pt CST FEM Ground Truth',
    showDesign0Fem: true,
    params: { rs: 3.95, rin: 5.5, rout: 10.3, Lc: 25.0, Ls: 61.3, mur: 100, Nt: 160, Icoil: 5.0, zc: -22.5 },
  },
  compact: {
    label: 'High-μr Compact',
    sub: 'rs=4.5 · Lc=20 · μr=1500',
    params: { rs: 4.5, rin: 5.5, rout: 13.0, Lc: 20.0, Ls: 35.0, mur: 1500, Nt: 250, Icoil: 10.0, zc: -18.0 },
  },
  longslug: {
    label: 'Long High-Fill Slug',
    sub: 'rs=4.6 · Ls=72 · μr=600',
    params: { rs: 4.6, rin: 5.4, rout: 12.4, Lc: 36.0, Ls: 72.0, mur: 600, Nt: 300, Icoil: 12.0, zc: -30.0 },
  },
  highcurr: {
    label: 'High-Current (NI)² Scale',
    sub: 'Design 0 scaled to 300T · 20 A',
    params: { rs: 3.95, rin: 5.5, rout: 10.3, Lc: 25.0, Ls: 61.3, mur: 100, Nt: 300, Icoil: 20.0, zc: -22.5 },
  },
};

function toSimParams(p: PinnParams): SimParams {
  return {
    N: p.Nt,
    I: p.Icoil,
    ell: p.Lc,
    r1: p.rin,
    r2: p.rout,
    a: p.rs,
    L: p.Ls,
    mur: p.mur,
    zs: p.zc,
    mass: 23.6,
    cutoff: true,
    nz: 10,
    Nz: 4,
    Nr: 3,
  };
}

export const PinnStudioPage: React.FC = () => {
  const [p, setP] = useState<PinnParams>(CST_PRESETS.design0.params);
  const [activePreset, setActivePreset] = useState<string>('design0');
  const [compareGalerkin, setCompareGalerkin] = useState<boolean>(true);
  const [showDesign0Overlay, setShowDesign0Overlay] = useState<boolean>(true);
  const [customCsv, setCustomCsv] = useState<CstDataPoint[]>([]);
  const [customLabel, setCustomLabel] = useState<string | null>(null);

  const coenergyCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const forceCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const lossCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const parityCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const simP = useMemo(() => toSimParams(p), [p]);
  const inDomain = useMemo(() => isWithinCstDomain(simP), [simP]);
  const m = TRAINED_PINN.metrics;

  const update = <K extends keyof PinnParams>(key: K, val: PinnParams[K]) => {
    setActivePreset('custom');
    setShowDesign0Overlay(false);
    setP((prev) => {
      const next = { ...prev, [key]: val };
      if (next.rs >= next.rin - 0.3) next.rs = Number((next.rin - 0.5).toFixed(2));
      if (next.rout <= next.rin + 1.0) next.rout = Number((next.rin + 1.5).toFixed(1));
      return next;
    });
  };

  const selectPreset = (key: string) => {
    const item = CST_PRESETS[key];
    if (!item) return;
    setActivePreset(key);
    setP(item.params);
    setShowDesign0Overlay(Boolean(item.showDesign0Fem));
  };

  // Sweep z_c from -65 mm to +65 mm (53 points) — runs in ~0.8 ms!
  const pinnSweep = useMemo(() => {
    const t0 = performance.now();
    const pts: { z: number; Fpinn: number; Wco_mJ: number; L_mH: number; F2?: number }[] = [];
    for (let z = -65; z <= 65; z += 2.5) {
      const res = predictPinnAtPosition(z, simP);
      const I2 = Math.max(1e-6, p.Icoil * p.Icoil);
      pts.push({
        z,
        Fpinn: res.Fz,
        Wco_mJ: res.Wco * 1e3,
        L_mH: ((2 * res.Wco) / I2) * 1e3,
      });
    }
    const pinnMs = performance.now() - t0;

    // Optional Model II comparison every 5 mm for overlay
    if (compareGalerkin) {
      for (let i = 0; i < pts.length; i += 2) {
        pts[i].F2 = solveModel2AtPosition(pts[i].z, simP, false).Fz;
      }
    }
    return { pts, pinnMs };
  }, [simP, p.Icoil, compareGalerkin]);

  // Live point evaluation at active zc
  const atZc = useMemo(() => {
    const cur = predictPinnAtPosition(p.zc, simP);
    const atZero = predictPinnAtPosition(0, simP);
    const atFar = predictPinnAtPosition(-65, simP);
    const I = Math.max(1e-6, p.Icoil);
    return {
      Fz: cur.Fz,
      Wco_mJ: cur.Wco * 1e3,
      L_mH: ((2 * cur.Wco) / (I * I)) * 1e3,
      flux_mWb: ((2 * cur.Wco) / I) * 1e3,
      deltaW_mJ: Math.max(0, (atZero.Wco - atFar.Wco) * 1e3),
    };
  }, [p.zc, p.Icoil, simP]);

  // Active FEM overlay points (custom CSV or Design 0 49-pt reference)
  const femOverlay = useMemo<CstDataPoint[]>(() => {
    if (customCsv.length > 0) return customCsv;
    if (showDesign0Overlay) {
      return TRAINED_PINN.baselineSweep.map((pt) => ({ zs_mm: pt.zs_mm, Fz_FEM_N: pt.Fz_FEM_N }));
    }
    return [];
  }, [customCsv, showDesign0Overlay]);

  // Parity data
  const customParity = useMemo(() => {
    if (customCsv.length === 0) return null;
    const sw = pinnSweep.pts.map((pt) => ({
      z: pt.z,
      Bz_mT: 0,
      dBz: 0,
      F1: pt.Fpinn,
      F2: pt.Fpinn,
      Fpinn: pt.Fpinn,
    }));
    return computeParityMetrics(customCsv, sw);
  }, [customCsv, pinnSweep.pts]);

  const parityPairs = customParity ? customParity.pairs : TRAINED_PINN.testParity;
  const parityR2 = customParity ? customParity.r2 : m.testR2;
  const parityRmse = customParity ? customParity.rmse : m.testRmseN;

  // 1. Draw Co-Energy Wco(zc) & Inductance L(zc) Chart
  useEffect(() => {
    const canvas = coenergyCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = canvas.clientWidth || 460;
    const H = 250;
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = '#090C0E';
    ctx.fillRect(0, 0, W, H);

    const padL = 56, padR = 16, padT = 18, padB = 28;
    const pW = W - padL - padR, pH = H - padT - padB;
    const xOf = (z: number) => padL + ((z + 65) / 130) * pW;

    let minW = Infinity, maxW = -Infinity;
    for (const pt of pinnSweep.pts) {
      minW = Math.min(minW, pt.Wco_mJ);
      maxW = Math.max(maxW, pt.Wco_mJ);
    }
    const span = Math.max(1e-4, maxW - minW);
    const lo = Math.max(0, minW - 0.08 * span);
    const hi = maxW + 0.12 * span;
    const yOf = (val: number) => padT + pH - ((val - lo) / (hi - lo)) * pH;

    // Grid
    ctx.strokeStyle = '#141C24';
    ctx.lineWidth = 1;
    [-40, -20, 0, 20, 40].forEach((zv) => {
      const gx = xOf(zv);
      ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, padT + pH); ctx.stroke();
    });
    ctx.strokeStyle = '#1E2730';
    ctx.strokeRect(padL, padT, pW, pH);

    // Area fill under Co-Energy well
    ctx.beginPath();
    pinnSweep.pts.forEach((pt, i) => {
      if (i === 0) ctx.moveTo(xOf(pt.z), yOf(pt.Wco_mJ));
      else ctx.lineTo(xOf(pt.z), yOf(pt.Wco_mJ));
    });
    ctx.lineTo(xOf(65), padT + pH);
    ctx.lineTo(xOf(-65), padT + pH);
    ctx.closePath();
    const grad = ctx.createLinearGradient(0, padT, 0, padT + pH);
    grad.addColorStop(0, 'rgba(129, 140, 248, 0.30)');
    grad.addColorStop(1, 'rgba(129, 140, 248, 0.02)');
    ctx.fillStyle = grad;
    ctx.fill();

    // Co-energy curve
    ctx.strokeStyle = '#818CF8';
    ctx.lineWidth = 2.3;
    ctx.beginPath();
    pinnSweep.pts.forEach((pt, i) => {
      if (i === 0) ctx.moveTo(xOf(pt.z), yOf(pt.Wco_mJ));
      else ctx.lineTo(xOf(pt.z), yOf(pt.Wco_mJ));
    });
    ctx.stroke();

    // Active cursor & dot
    const cx = xOf(p.zc);
    const cy = yOf(atZc.Wco_mJ);
    ctx.strokeStyle = 'rgba(230, 237, 243, 0.65)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, padT + pH); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#E0E7FF';
    ctx.strokeStyle = '#818CF8';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(cx, cy, 4.2, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

    ctx.fillStyle = '#8B98A5';
    ctx.font = '400 10px "Space Mono", monospace';
    ctx.fillText(`${hi.toFixed(1)} mJ`, 4, padT + 10);
    ctx.fillText(`${lo.toFixed(1)} mJ`, 4, padT + pH - 2);
    ctx.fillText('-65', padL, H - 8);
    ctx.fillText('0 mm', xOf(0) - 13, H - 8);
    ctx.fillText('+65', padL + pW - 22, H - 8);

    ctx.restore();
  }, [pinnSweep, p.zc, atZc.Wco_mJ]);

  // 2. Draw Virtual-Work Force Fz = dWco/dzc Chart (PINN vs Model II vs CST FEM)
  useEffect(() => {
    const canvas = forceCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = canvas.clientWidth || 460;
    const H = 250;
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = '#090C0E';
    ctx.fillRect(0, 0, W, H);

    const padL = 56, padR = 16, padT = 18, padB = 28;
    const pW = W - padL - padR, pH = H - padT - padB;
    const midY = padT + pH / 2;
    const xOf = (z: number) => padL + ((z + 65) / 130) * pW;

    // Suck-back tint
    ctx.fillStyle = 'rgba(244, 63, 94, 0.07)';
    ctx.fillRect(xOf(0), padT, pW / 2, pH);

    ctx.strokeStyle = '#141C24';
    ctx.lineWidth = 1;
    [-40, -20, 0, 20, 40].forEach((zv) => {
      const gx = xOf(zv);
      ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, padT + pH); ctx.stroke();
    });
    ctx.strokeStyle = '#1E2730';
    ctx.strokeRect(padL, padT, pW, pH);
    ctx.beginPath(); ctx.moveTo(padL, midY); ctx.lineTo(padL + pW, midY); ctx.stroke();

    let maxF = 0.05;
    for (const pt of pinnSweep.pts) {
      maxF = Math.max(maxF, Math.abs(pt.Fpinn), Math.abs(pt.F2 ?? 0));
    }
    for (const pt of femOverlay) maxF = Math.max(maxF, Math.abs(pt.Fz_FEM_N));
    const yF = (f: number) => midY - (f / (maxF * 1.15)) * (pH * 0.46);

    // Optional Model II Galerkin reference (dashed teal)
    if (compareGalerkin) {
      ctx.strokeStyle = '#2DD4BF';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      let started = false;
      for (const pt of pinnSweep.pts) {
        if (pt.F2 === undefined) continue;
        if (!started) { ctx.moveTo(xOf(pt.z), yF(pt.F2)); started = true; }
        else ctx.lineTo(xOf(pt.z), yF(pt.F2));
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Solid PINN Virtual-Work Force curve (violet)
    ctx.strokeStyle = '#818CF8';
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    pinnSweep.pts.forEach((pt, i) => {
      if (i === 0) ctx.moveTo(xOf(pt.z), yF(pt.Fpinn));
      else ctx.lineTo(xOf(pt.z), yF(pt.Fpinn));
    });
    ctx.stroke();

    // Real CST FEM Ground-Truth dots
    if (femOverlay.length > 0) {
      ctx.fillStyle = '#F4A261';
      ctx.strokeStyle = '#090C0E';
      ctx.lineWidth = 1;
      for (const pt of femOverlay) {
        if (pt.zs_mm < -65 || pt.zs_mm > 65) continue;
        ctx.beginPath();
        ctx.arc(xOf(pt.zs_mm), yF(pt.Fz_FEM_N), 3.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }

    // Active cursor
    const cx = xOf(p.zc);
    ctx.strokeStyle = 'rgba(230, 237, 243, 0.65)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, padT + pH); ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = '#8B98A5';
    ctx.font = '400 10px "Space Mono", monospace';
    ctx.fillText(`+${maxF.toFixed(2)}N`, 4, padT + 10);
    ctx.fillText(`-${maxF.toFixed(2)}N`, 4, padT + pH - 2);
    ctx.fillText('-65', padL, H - 8);
    ctx.fillText('0 mm', xOf(0) - 13, H - 8);
    ctx.fillText('+65', padL + pW - 22, H - 8);

    ctx.restore();
  }, [pinnSweep, femOverlay, compareGalerkin, p.zc]);

  // 3. Draw L-BFGS-B Loss Curve & 4. Parity Plot
  useEffect(() => {
    const lCanvas = lossCanvasRef.current;
    if (lCanvas) {
      const ctx = lCanvas.getContext('2d');
      if (ctx) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const W = lCanvas.clientWidth || 380, H = 200;
        if (lCanvas.width !== Math.round(W * dpr) || lCanvas.height !== Math.round(H * dpr)) {
          lCanvas.width = Math.round(W * dpr); lCanvas.height = Math.round(H * dpr);
        }
        ctx.save(); ctx.scale(dpr, dpr);
        ctx.fillStyle = '#090C0E'; ctx.fillRect(0, 0, W, H);
        const padL = 44, padR = 14, padT = 14, padB = 24;
        const pW = W - padL - padR, pH = H - padT - padB;
        ctx.strokeStyle = '#1E2730'; ctx.strokeRect(padL, padT, pW, pH);
        const hist = TRAINED_PINN.lossHistory;
        const yLog = (v: number) => padT + ((1 - Math.log10(Math.max(1e-4, Math.min(10, v)))) / 5) * pH;
        ctx.strokeStyle = '#818CF8'; ctx.lineWidth = 2; ctx.beginPath();
        hist.forEach((pt, i) => {
          const x = padL + (i / (hist.length - 1)) * pW;
          if (i === 0) ctx.moveTo(x, yLog(pt.total)); else ctx.lineTo(x, yLog(pt.total));
        });
        ctx.stroke();
        ctx.strokeStyle = '#2DD4BF'; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]); ctx.beginPath();
        hist.forEach((pt, i) => {
          const x = padL + (i / (hist.length - 1)) * pW;
          if (i === 0) ctx.moveTo(x, yLog(pt.maxwell)); else ctx.lineTo(x, yLog(pt.maxwell));
        });
        ctx.stroke(); ctx.setLineDash([]);
        ctx.fillStyle = '#8B98A5'; ctx.font = '400 10px "Space Mono", monospace';
        ctx.fillText('1e+1', 6, padT + 8); ctx.fillText('1e-4', 6, padT + pH - 2);
        ctx.fillText('0', padL, H - 6); ctx.fillText(`${TRAINED_PINN.epochs} iters`, padL + pW - 60, H - 6);
        ctx.restore();
      }
    }

    const pCanvas = parityCanvasRef.current;
    if (pCanvas) {
      const ctx = pCanvas.getContext('2d');
      if (ctx) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const W = pCanvas.clientWidth || 380, H = 200;
        if (pCanvas.width !== Math.round(W * dpr) || pCanvas.height !== Math.round(H * dpr)) {
          pCanvas.width = Math.round(W * dpr); pCanvas.height = Math.round(H * dpr);
        }
        ctx.save(); ctx.scale(dpr, dpr);
        ctx.fillStyle = '#090C0E'; ctx.fillRect(0, 0, W, H);
        const padL = 44, padR = 14, padT = 14, padB = 24;
        const pW = W - padL - padR, pH = H - padT - padB;
        ctx.strokeStyle = '#1E2730'; ctx.strokeRect(padL, padT, pW, pH);
        ctx.strokeStyle = '#2DD4BF'; ctx.lineWidth = 1.4; ctx.setLineDash([5, 4]);
        ctx.beginPath(); ctx.moveTo(padL, padT + pH); ctx.lineTo(padL + pW, padT); ctx.stroke();
        ctx.setLineDash([]);
        let minV = 0, maxV = 0.05;
        for (const pair of parityPairs) {
          minV = Math.min(minV, pair.fem, pair.pred);
          maxV = Math.max(maxV, pair.fem, pair.pred);
        }
        const span = Math.max(0.05, maxV - minV);
        const lo = minV - 0.06 * span, hi = maxV + 0.08 * span;
        const mapX = (v: number) => padL + ((v - lo) / (hi - lo)) * pW;
        const mapY = (v: number) => padT + pH - ((v - lo) / (hi - lo)) * pH;
        ctx.fillStyle = 'rgba(129, 140, 248, 0.85)'; ctx.strokeStyle = '#090C0E'; ctx.lineWidth = 0.7;
        for (const pair of parityPairs) {
          ctx.beginPath(); ctx.arc(mapX(pair.fem), mapY(pair.pred), 2.8, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        }
        ctx.fillStyle = '#8B98A5'; ctx.font = '400 10px "Space Mono", monospace';
        ctx.fillText('PINN', 8, padT + 10); ctx.fillText('CST Studio FEM [N]', padL + pW / 2 - 52, H - 6);
        ctx.restore();
      }
    }
  }, [parityPairs]);

  const handleCsvUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const pts = parseCstCsv(await file.text());
    if (pts.length > 0) {
      setCustomCsv(pts);
      setCustomLabel(`${file.name} (${pts.length} pts)`);
    }
    e.target.value = '';
  };

  return (
    <div className="flex flex-col gap-6">
      {/* Page Hero Banner */}
      <div className="bg-[#10151A] border border-[#818CF8]/40 rounded p-5 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-col gap-1.5 max-w-3xl">
          <div className="flex flex-wrap items-center gap-2.5">
            <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded bg-[#1E1B4B] border border-[#818CF8]/60 font-mono text-[11px] text-[#C7D2FE]">
              <Sparkles className="w-3.5 h-3.5 text-[#818CF8]" />
              CST CO-ENERGY PINN WORKBENCH
            </span>
            <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded bg-[#112426] border border-[#2DD4BF]/50 font-mono text-[11px] text-[#2DD4BF]">
              <CheckCircle2 className="w-3 h-3" />
              Test R² = {m.testR2.toFixed(4)} · {(m.speedupFactor / 1e6).toFixed(2)}M× Faster than CST
            </span>
          </div>
          <h1 className="font-display text-[24px] font-bold tracking-tight text-[#E6EDF3]">
            Interactive Physics-Informed CST Surrogate Simulator
          </h1>
          <p className="text-[13px] text-[#8B98A5] leading-relaxed">
            Enter custom coil &amp; slug geometry below to predict <strong className="text-[#E6EDF3]">Magnetic Co-Energy W<sub>co</sub>(z<sub>c</sub>)</strong>, <strong className="text-[#E6EDF3]">Inductance L(z<sub>c</sub>)</strong>, and <strong className="text-[#E6EDF3]">Axial Force F<sub>z</sub> = ∂W<sub>co</sub>/∂z<sub>c</sub></strong> instantaneously — trained on 1,451 CST Studio Suite 2026 3D FEM solves.
          </p>
        </div>

        <div className="flex items-center gap-2.5 font-mono text-[11px]">
          <div className="px-3 py-2 rounded bg-[#090C0E] border border-[#1E2730]">
            <div className="text-[#6E7B88] text-[10px]">CST FEM AVG</div>
            <div className="text-[#F4A261] text-[15px] font-bold">{m.cstMeanSolveSec.toFixed(1)} s/pt</div>
          </div>
          <div className="px-3 py-2 rounded bg-[#090C0E] border border-[#818CF8]/50">
            <div className="text-[#A5B4FC] text-[10px]">LIVE PINN (53 PTS)</div>
            <div className="text-[#818CF8] text-[15px] font-bold">{pinnSweep.pinnMs.toFixed(2)} ms</div>
          </div>
        </div>
      </div>

      {/* Main Split-Screen: Custom Parameter Input Rail (Left) + Dual Energy/Force Stage (Right) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* LEFT RAIL: Direct PINN Parameter Entry */}
        <aside className="lg:col-span-4 xl:col-span-3 flex flex-col gap-4">
          {/* Domain Status Badge */}
          <div
            className={`rounded p-3 border flex items-start gap-2.5 text-[12px] ${
              inDomain
                ? 'bg-[#112426]/70 border-[#2DD4BF]/40 text-[#A7F3D0]'
                : 'bg-[#33101B]/70 border-[#F43F5E]/50 text-[#FDA4AF]'
            }`}
          >
            {inDomain ? (
              <CheckCircle2 className="w-4 h-4 text-[#2DD4BF] shrink-0 mt-0.5" />
            ) : (
              <AlertTriangle className="w-4 h-4 text-[#F43F5E] shrink-0 mt-0.5" />
            )}
            <div>
              <div className="font-semibold">
                {inDomain ? 'Inside CST Training Domain' : 'Extrapolating Outside CST Box'}
              </div>
              <div className="text-[11px] opacity-85">
                {inDomain
                  ? 'Full Latin-Hypercube accuracy (R² ≈ 0.9983).'
                  : 'Keep rs ∈ [2.5,5], gap ∈ [0.5,2.5], Lc ∈ [10,50], Ls ∈ [15,80] mm for peak accuracy.'}
              </div>
            </div>
          </div>

          {/* Quick CST Presets */}
          <div className="bg-[#10151A] border border-[#1E2730] rounded p-3.5 flex flex-col gap-2">
            <div className="flex items-center justify-between">
              <span className="text-[12px] font-medium text-[#8B98A5]">CST Surrogate Presets</span>
              <button
                type="button"
                onClick={() => selectPreset('design0')}
                className="font-mono text-[11px] text-[#818CF8] hover:underline inline-flex items-center gap-1 cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" /> Reset
              </button>
            </div>
            <div className="grid grid-cols-1 gap-1.5">
              {Object.entries(CST_PRESETS).map(([k, item]) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => selectPreset(k)}
                  className={`text-left px-3 py-1.5 rounded border transition-colors cursor-pointer ${
                    activePreset === k
                      ? 'bg-[#1E1B4B]/70 border-[#818CF8] text-[#E6EDF3]'
                      : 'bg-[#0D1115] border-[#1E2730] text-[#8B98A5] hover:bg-[#141A21] hover:text-[#E6EDF3]'
                  }`}
                >
                  <div className="text-[12px] font-medium">{item.label}</div>
                  <div className="font-mono text-[10px] text-[#6E7B88]">{item.sub}</div>
                </button>
              ))}
            </div>
          </div>

          {/* Direct Parameter Inputs (Number + Slider!) */}
          <article className="bg-[#10151A] border border-[#1E2730] rounded p-4 flex flex-col gap-3">
            <header className="flex items-center justify-between border-b border-[#1E2730] pb-2">
              <h2 className="font-display text-[14px] font-semibold text-[#C7D2FE]">
                Model Input Parameters
              </h2>
              <span className="font-mono text-[10px] text-[#6E7B88]">8 inputs → Wco, Fz</span>
            </header>

            <div className="flex flex-col gap-2.5" style={{ '--slider-accent': '#818CF8' } as React.CSSProperties}>
              <NumSlider label="Slug Radius rs [mm]" val={p.rs} min={2.5} max={5.0} step={0.05} onChange={(v) => update('rs', v)} />
              <NumSlider label="Coil Inner rin [mm]" val={p.rin} min={3.3} max={7.5} step={0.1} onChange={(v) => update('rin', v)} />
              <NumSlider label="Coil Outer rout [mm]" val={p.rout} min={6.4} max={16.5} step={0.1} onChange={(v) => update('rout', v)} />
              <NumSlider label="Coil Length Lc [mm]" val={p.Lc} min={10} max={50} step={0.5} onChange={(v) => update('Lc', v)} />
              <NumSlider label="Slug Length Ls [mm]" val={p.Ls} min={15} max={80} step={0.5} onChange={(v) => update('Ls', v)} />
              <NumSlider label="Permeability μr" val={p.mur} min={20} max={2000} step={10} onChange={(v) => update('mur', v)} />
              <div className="pt-2 border-t border-[#1E2730] flex flex-col gap-2.5">
                <NumSlider label="Turns Nt (exact NI²)" val={p.Nt} min={50} max={800} step={10} onChange={(v) => update('Nt', v)} />
                <NumSlider label="Current I [A] (exact NI²)" val={p.Icoil} min={1} max={50} step={0.5} onChange={(v) => update('Icoil', v)} />
                <NumSlider label="Query Position zc [mm]" val={p.zc} min={-65} max={65} step={0.5} onChange={(v) => update('zc', v)} />
              </div>

              <label className="pt-2 border-t border-[#1E2730] flex items-center justify-between gap-2 cursor-pointer">
                <span className="text-[12px] text-[#E6EDF3]">Overlay Model II Galerkin</span>
                <input
                  type="checkbox"
                  checked={compareGalerkin}
                  onChange={(e) => setCompareGalerkin(e.target.checked)}
                  className="w-4 h-4 accent-[#2DD4BF] cursor-pointer"
                />
              </label>
            </div>
          </article>
        </aside>

        {/* RIGHT STAGE: Distinct Energy-Force Visualization + Diagnostics */}
        <div className="lg:col-span-8 xl:col-span-9 flex flex-col gap-4">
          {/* 5 Live PINN Prediction KPI Cards */}
          <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-5 gap-3">
            <PinnKpi
              label="Predicted Force Fz"
              value={`${atZc.Fz >= 0 ? '+' : ''}${atZc.Fz.toFixed(3)} N`}
              sub="Exact ∂Wco / ∂zc"
              cls={atZc.Fz < 0 ? 'text-[#F43F5E]' : 'text-[#818CF8]'}
            />
            <PinnKpi
              label="Co-Energy Wco(zc)"
              value={`${atZc.Wco_mJ.toFixed(2)} mJ`}
              sub="Direct PINN Output"
              cls="text-[#C7D2FE]"
            />
            <PinnKpi
              label="Inductance L(zc)"
              value={`${atZc.L_mH.toFixed(3)} mH`}
              sub={`Flux Ψ = ${atZc.flux_mWb.toFixed(2)} mWb`}
              cls="text-[#2DD4BF]"
            />
            <PinnKpi
              label="Max Work ΔWco"
              value={`${atZc.deltaW_mJ.toFixed(2)} mJ`}
              sub="Wco(0) − Wco(−65 mm)"
              cls="text-[#F4A261]"
            />
            <PinnKpi
              label="Ampere-Turns NI"
              value={`${(p.Nt * p.Icoil).toFixed(0)} A·T`}
              sub={`Scale ×${(((p.Nt * p.Icoil) / 800) ** 2).toFixed(2)}`}
              cls="text-[#E6EDF3]"
            />
          </div>

          {/* Distinct Dual Visualization: Co-Energy Well (Left) + Virtual-Work Force (Right) */}
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
            <article className="bg-[#10151A] border border-[#1E2730] rounded p-4 flex flex-col gap-2.5">
              <header className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="font-display text-[15px] font-semibold text-[#E6EDF3]">
                    Magnetic Co-Energy Well W<sub>co</sub>(z<sub>c</sub>)
                  </h2>
                  <p className="font-mono text-[10px] text-[#8B98A5]">
                    Strictly even symmetry Wco(−z) = Wco(+z)
                  </p>
                </div>
                <span className="font-mono text-[11px] text-[#818CF8]">━ PINN Wco [mJ]</span>
              </header>
              <div className="bg-[#090C0E] border border-[#1E2730] rounded overflow-hidden">
                <canvas ref={coenergyCanvasRef} className="w-full h-[250px] block" />
              </div>
            </article>

            <article className="bg-[#10151A] border border-[#1E2730] rounded p-4 flex flex-col gap-2.5">
              <header className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="font-display text-[15px] font-semibold text-[#E6EDF3]">
                    Virtual-Work Force F<sub>z</sub> = ∂W<sub>co</sub>/∂z<sub>c</sub>
                  </h2>
                  <p className="font-mono text-[10px] text-[#8B98A5]">
                    Analytical autograd · Odd symmetry Fz(0) ≡ 0
                  </p>
                </div>
                <div className="flex items-center gap-2.5 font-mono text-[10px]">
                  <span className="text-[#818CF8]">━ PINN</span>
                  {compareGalerkin && <span className="text-[#2DD4BF]">╍ Model II</span>}
                  {femOverlay.length > 0 && <span className="text-[#F4A261]">• CST FEM ({femOverlay.length})</span>}
                </div>
              </header>
              <div className="bg-[#090C0E] border border-[#1E2730] rounded overflow-hidden">
                <canvas ref={forceCanvasRef} className="w-full h-[250px] block" />
              </div>
            </article>
          </div>

          {/* Lower Row: Training Loss + Held-Out Parity + Custom CSV Upload */}
          <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
            <article className="bg-[#10151A] border border-[#1E2730] rounded p-4 flex flex-col gap-2.5">
              <header className="flex items-center justify-between">
                <div>
                  <h3 className="font-display text-[15px] font-semibold text-[#E6EDF3]">L-BFGS-B Training Loss</h3>
                  <p className="font-mono text-[10px] text-[#8B98A5]">ℒ = ℒ_Wco + λ·ℒ(∂Wco/∂zc)</p>
                </div>
                <span className="font-mono text-[10px] text-[#818CF8]">600 iters</span>
              </header>
              <div className="bg-[#090C0E] border border-[#1E2730] rounded overflow-hidden mt-auto">
                <canvas ref={lossCanvasRef} className="w-full h-[200px] block" />
              </div>
            </article>

            <article className="bg-[#10151A] border border-[#1E2730] rounded p-4 flex flex-col gap-2.5">
              <header className="flex items-center justify-between">
                <div>
                  <h3 className="font-display text-[15px] font-semibold text-[#E6EDF3]">
                    {customParity ? 'Custom CSV Parity' : '13 Unseen CST Designs'}
                  </h3>
                  <p className="font-mono text-[10px] text-[#2DD4BF]">
                    R² = {parityR2.toFixed(4)} · RMSE = {(parityRmse * 1e3).toFixed(2)} mN
                  </p>
                </div>
                <span className="font-mono text-[10px] text-[#8B98A5]">{parityPairs.length} pts</span>
              </header>
              <div className="bg-[#090C0E] border border-[#1E2730] rounded overflow-hidden mt-auto">
                <canvas ref={parityCanvasRef} className="w-full h-[200px] block" />
              </div>
            </article>

            <article className="bg-[#10151A] border border-[#1E2730] rounded p-4 flex flex-col justify-between gap-3">
              <div>
                <h3 className="font-display text-[15px] font-semibold text-[#E6EDF3]">
                  Benchmark Custom CST Sweep
                </h3>
                <p className="text-[12px] text-[#8B98A5] mt-1">
                  Upload any CST or ANSYS Maxwell CSV (<span className="font-mono text-[#E6EDF3]">zc, Fz</span>) to overlay against the live PINN prediction above.
                </p>
              </div>

              <div className="flex flex-col gap-2 font-mono text-[11px] bg-[#090C0E] border border-[#1E2730] rounded p-3">
                <div className="flex justify-between">
                  <span className="text-[#8B98A5] flex items-center gap-1"><Layers className="w-3 h-3 text-[#F4A261]" /> CST 3D FEM:</span>
                  <span className="text-[#F4A261]">52.2 s / pt</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#8B98A5] flex items-center gap-1"><Cpu className="w-3 h-3 text-[#2DD4BF]" /> Model II Galerkin:</span>
                  <span className="text-[#2DD4BF]">~2.0 ms / pt</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#8B98A5] flex items-center gap-1"><Sparkles className="w-3 h-3 text-[#818CF8]" /> Co-Energy PINN:</span>
                  <span className="text-[#818CF8]">0.021 ms / pt</span>
                </div>
              </div>

              <label className="border border-dashed border-[#2C3845] hover:border-[#818CF8] rounded p-3 bg-[#090C0E] cursor-pointer flex items-center justify-center gap-2 text-[12px] text-[#C7D2FE]">
                <Upload className="w-4 h-4 text-[#818CF8]" />
                <span>{customLabel ?? 'Upload CST / Maxwell .csv'}</span>
                <input type="file" accept=".csv,.txt" onChange={handleCsvUpload} className="hidden" />
              </label>

              {customLabel && (
                <button
                  type="button"
                  onClick={() => { setCustomCsv([]); setCustomLabel(null); }}
                  className="py-1.5 rounded bg-[#0D1115] border border-[#1E2730] text-[11px] text-[#8B98A5] hover:text-[#E6EDF3] inline-flex items-center justify-center gap-1 cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" /> Clear Uploaded CSV
                </button>
              )}
            </article>
          </div>
        </div>
      </div>
    </div>
  );
};

interface NumSliderProps {
  label: string;
  val: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
}

const NumSlider: React.FC<NumSliderProps> = ({ label, val, min, max, step, onChange }) => (
  <div className="flex flex-col gap-1">
    <div className="flex items-center justify-between gap-2">
      <span className="text-[11px] text-[#E6EDF3]">{label}</span>
      <input
        type="number"
        value={val}
        min={min}
        max={max}
        step={step}
        onChange={(e) => {
          const n = Number(e.target.value);
          if (Number.isFinite(n)) onChange(n);
        }}
        className="w-[68px] px-1.5 py-0.5 rounded bg-[#090C0E] border border-[#1E2730] focus:border-[#818CF8] outline-none font-mono text-[11px] text-[#C7D2FE] text-right tabular-nums"
      />
    </div>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={Math.min(max, Math.max(min, val))}
      onChange={(e) => onChange(Number(e.target.value))}
      className="studio-slider w-full cursor-pointer"
    />
  </div>
);

const PinnKpi: React.FC<{ label: string; value: string; sub: string; cls: string }> = ({
  label,
  value,
  sub,
  cls,
}) => (
  <article className="bg-[#10151A] border border-[#1E2730] rounded p-3.5 flex flex-col justify-between gap-1">
    <span className="text-[11px] font-medium text-[#8B98A5]">{label}</span>
    <span className={`font-mono text-[18px] font-bold tracking-tight tabular-nums ${cls}`}>{value}</span>
    <span className="font-mono text-[10px] text-[#6E7B88] truncate">{sub}</span>
  </article>
);
