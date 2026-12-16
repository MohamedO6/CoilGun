import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Bolt, Play, Pause, RotateCcw, SlidersHorizontal, Box, ChevronDown } from 'lucide-react';
import { CoilGunCanvas } from './components/CoilGunCanvas';
import { ScientificCharts } from './components/ScientificCharts';
import { PinnSurrogateSection } from './components/PinnSurrogateSection';
import { TheorySection } from './components/TheorySection';
import { computeDemagnetizing } from './physics/demagnetizing';
import { computeForceSweep, interpolateForceFromSweep, runFullSimulation } from './physics/engine';
import { TRAINED_PINN, isWithinCstDomain } from './physics/pinnInference';
import {
  DEFAULT_PARAMS,
  PRESETS,
  type CstDataPoint,
  type PinnWeightsBundle,
  type SimParams,
  type SolverMode,
} from './physics/types';

export function App() {
  const [params, setParams] = useState<SimParams>(DEFAULT_PARAMS);
  const [mode, setMode] = useState<SolverMode>('both');
  const [activePreset, setActivePreset] = useState<string>('lab');
  const [activeNav, setActiveNav] = useState<'solver' | 'pinn' | 'theory'>('solver');

  // Launch animation state
  const [isPlaying, setIsPlaying] = useState(false);
  const [simSpeed, setSimSpeed] = useState<1 | 0.25 | 0.1>(1);
  const [liveVelocity, setLiveVelocity] = useState(0);
  const velRef = useRef(0);
  const zsRef = useRef(params.zs);
  const simSpeedRef = useRef(simSpeed);
  zsRef.current = params.zs;
  simSpeedRef.current = simSpeed;

  // CST / PINN state
  const [cstPoints, setCstPoints] = useState<CstDataPoint[]>([]);
  const [pinnBundle, setPinnBundle] = useState<PinnWeightsBundle | null>(null);
  const [datasetLabel, setDatasetLabel] = useState<string | null>(null);

  // Update a single parameter safely (preserving a < r1 and r2 > r1 + 2)
  const updateParam = useCallback(<K extends keyof SimParams>(key: K, value: SimParams[K]) => {
    setParams((prev) => {
      const next = { ...prev, [key]: value };
      if (next.a >= next.r1 - 0.5) next.a = Math.max(2.5, Number((next.r1 - 1).toFixed(1)));
      if (next.r2 <= next.r1 + 2) next.r2 = next.r1 + 3;
      return next;
    });
  }, []);

  // Recompute 37-point sweep ONLY when geometry/current/resolution changes (NOT when zs or mass or cutoff changes!)
  const sweepKey = `${params.N}|${params.I}|${params.ell}|${params.r1}|${params.r2}|${params.a}|${params.L}|${params.mur}|${params.nz}|${params.Nz}|${params.Nr}`;
  const { sweep, sweepTimeMs } = useMemo(() => {
    const demag = computeDemagnetizing(params.a, params.L, params.mur);
    return computeForceSweep(params, demag.chiEff);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sweepKey]);

  // Fast single-position evaluation + work integration
  const sim = useMemo(
    () => runFullSimulation(params, mode, sweep, sweepTimeMs),
    [params, mode, sweep, sweepTimeMs]
  );

  // Real RK4 ballistic launch simulation (demonstrates genuine suck-back when cutoff is OFF!)
  useEffect(() => {
    if (!isPlaying) return;
    let rafId = 0;
    let lastTs = performance.now();

    const step = (now: number) => {
      const elapsed = Math.min(0.032, (now - lastTs) / 1000);
      lastTs = now;

      // Sub-step RK4 in physical time (scaled by user-selected simSpeed: 1x, 0.25x, or 0.1x Slow-Mo)
      const physDt = elapsed * 0.28 * simSpeedRef.current;
      const subSteps = 4;
      const h = physDt / subSteps;
      const massKg = Math.max(1e-3, params.mass * 1e-3);

      let z = zsRef.current; // mm
      let v = velRef.current; // m/s

      const accel = (z_mm: number) => interpolateForceFromSweep(sweep, z_mm, mode, params.cutoff) / massKg;

      for (let s = 0; s < subSteps; s++) {
        const a1 = accel(z);
        const v1 = v;

        const z2 = z + 0.5 * h * v1 * 1e3;
        const v2 = v + 0.5 * h * a1;
        const a2 = accel(z2);

        const z3 = z + 0.5 * h * v2 * 1e3;
        const v3 = v + 0.5 * h * a2;
        const a3 = accel(z3);

        const z4 = z + h * v3 * 1e3;
        const v4 = v + h * a3;
        const a4 = accel(z4);

        z += (h / 6) * (v1 + 2 * v2 + 2 * v3 + v4) * 1e3;
        v += (h / 6) * (a1 + 2 * a2 + 2 * a3 + a4);
        // tiny realistic bore friction damping
        v *= 0.9992;
      }

      // Stop if slug exits the right boundary
      if (z >= 89) {
        z = 89;
        zsRef.current = z;
        velRef.current = v;
        setLiveVelocity(v);
        setParams((prev) => ({ ...prev, zs: z }));
        setIsPlaying(false);
        return;
      }
      if (z <= -89) {
        z = -89;
        v = Math.max(0, v);
      }

      zsRef.current = z;
      velRef.current = v;
      setLiveVelocity(v);
      setParams((prev) => ({ ...prev, zs: z }));
      rafId = requestAnimationFrame(step);
    };

    rafId = requestAnimationFrame(step);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, sweep, mode, params.cutoff, params.mass]);

  const handleLaunch = () => {
    if (isPlaying) {
      setIsPlaying(false);
      return;
    }
    if (params.zs >= 80 || params.zs > -5) {
      zsRef.current = -75;
      velRef.current = 0;
      setLiveVelocity(0);
      setParams((prev) => ({ ...prev, zs: -75 }));
    }
    setIsPlaying(true);
  };

  const handleLaunchFromStart = () => {
    setIsPlaying(false);
    zsRef.current = -75;
    velRef.current = 0;
    setLiveVelocity(0);
    setParams((prev) => ({ ...prev, zs: -75 }));
    setTimeout(() => setIsPlaying(true), 20);
  };

  const handleResetPos = () => {
    setIsPlaying(false);
    zsRef.current = -30;
    velRef.current = 0;
    setLiveVelocity(0);
    setParams((prev) => ({ ...prev, zs: -30 }));
  };

  const applyPreset = (key: string) => {
    const preset = PRESETS[key];
    if (!preset) return;
    setIsPlaying(false);
    velRef.current = 0;
    setLiveVelocity(0);
    setActivePreset(key);
    setParams((prev) => ({ ...prev, ...preset.params }));
    if (key === 'cst0') {
      setCstPoints(
        TRAINED_PINN.baselineSweep.map((pt) => ({ zs_mm: pt.zs_mm, Fz_FEM_N: pt.Fz_FEM_N }))
      );
      setDatasetLabel('baseline_full_sweep.csv (49 CST pts)');
    } else if (datasetLabel === 'baseline_full_sweep.csv (49 CST pts)') {
      setCstPoints([]);
      setDatasetLabel(null);
    }
  };

  const inCstDomain = useMemo(() => isWithinCstDomain(params), [params]);

  const cutoffActive = params.cutoff && params.zs > 0;
  const displayedForce = cutoffActive ? 0 : mode === 'model1' ? sim.F1AtSlug : sim.model2AtSlug.Fz;

  return (
    <div className="min-h-screen bg-[#090C0E] text-[#E6EDF3] flex flex-col">
      {/* TOP STICKY NAVIGATION BAR (56px) */}
      <header className="sticky top-0 z-30 bg-[#10151A]/95 backdrop-blur border-b border-[#1E2730]">
        <div className="max-w-[1440px] mx-auto px-5 py-2.5 flex flex-wrap items-center justify-between gap-3">
          {/* Brand Mark */}
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded bg-[#0D1115] border border-[#1E2730] flex items-center justify-center shrink-0">
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <rect x="3" y="4" width="18" height="4" rx="1" stroke="#F4A261" strokeWidth="1.5" />
                <rect x="3" y="16" width="18" height="4" rx="1" stroke="#F4A261" strokeWidth="1.5" />
                <rect x="7" y="10" width="10" height="4" rx="1" fill="#2DD4BF" />
                <circle cx="6.5" cy="6" r="1" fill="#F4A261" />
                <circle cx="12" cy="6" r="1" fill="#F4A261" />
                <circle cx="17.5" cy="6" r="1" fill="#F4A261" />
                <circle cx="6.5" cy="18" r="1" fill="#F4A261" />
                <circle cx="12" cy="18" r="1" fill="#F4A261" />
                <circle cx="17.5" cy="18" r="1" fill="#F4A261" />
              </svg>
            </div>
            <div className="flex items-center gap-2.5">
              <span className="font-display text-[17px] font-bold tracking-tight text-[#E6EDF3]">
                FluxForge C3-3
              </span>
              <span className="hidden sm:inline-block px-2 py-0.5 rounded bg-[#141A21] border border-[#1E2730] font-mono text-[11px] text-[#8B98A5]">
                CIE 328 · Zewail City
              </span>
            </div>
          </div>

          {/* 3 Mode Navigation Links */}
          <nav
            aria-label="Studio sections"
            className="flex items-center gap-1 bg-[#0D1115] p-1 rounded border border-[#1E2730]"
          >
            {[
              { id: 'solver' as const, href: '#solver', label: 'Live Coil Solver' },
              { id: 'pinn' as const, href: '#pinn-studio', label: 'CST / Maxwell PINN' },
              { id: 'theory' as const, href: '#theory-derivations', label: 'Theory & Derivations' },
            ].map((item) => (
              <a
                key={item.id}
                href={item.href}
                onClick={() => setActiveNav(item.id)}
                className={`px-3 py-1 rounded-sm text-[12px] font-medium transition-colors ${
                  activeNav === item.id
                    ? 'bg-[#1A222B] text-[#2DD4BF] border border-[#1E2730]'
                    : 'text-[#8B98A5] hover:text-[#E6EDF3] border border-transparent'
                }`}
              >
                {item.label}
              </a>
            ))}
          </nav>

          {/* Solver Toggle Pill + Launch CTA */}
          <div className="flex items-center gap-2.5">
            <div
              role="tablist"
              aria-label="Solver selection"
              className="hidden xl:inline-flex bg-[#0D1115] p-1 rounded border border-[#1E2730] gap-1"
            >
              {(
                [
                  { id: 'model1', label: 'Model I: Dipole' },
                  { id: 'model2', label: 'Model II: Galerkin' },
                  { id: 'both', label: 'Compare Both' },
                ] as const
              ).map((t) => (
                <button
                  key={t.id}
                  role="tab"
                  type="button"
                  aria-selected={mode === t.id}
                  onClick={() => setMode(t.id)}
                  className={`px-2.5 py-1 rounded-sm text-[12px] font-medium transition-colors cursor-pointer ${
                    mode === t.id
                      ? 'bg-[#1A222B] text-[#2DD4BF] border border-[#1E2730]'
                      : 'text-[#8B98A5] hover:text-[#E6EDF3] border border-transparent'
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={handleLaunchFromStart}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded bg-[#2DD4BF] hover:bg-[#14B8A6] text-[#042F2E] font-medium text-[13px] transition-colors cursor-pointer"
            >
              <Bolt className="w-4 h-4 fill-current" />
              <span>Launch Slug</span>
            </button>
          </div>
        </div>
      </header>

      {/* MAIN STUDIO WORKSPACE */}
      <main className="max-w-[1440px] w-full mx-auto px-5 py-6 flex-1 flex flex-col gap-10">
        {/* SECTION 1: MAIN SPLIT-SCREEN WORKBENCH */}
        <section id="solver" className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* LEFT PARAMETER CONTROL RAIL */}
          <aside className="lg:col-span-3 flex flex-col gap-4">
            {/* Configuration Presets */}
            <div className="bg-[#10151A] border border-[#1E2730] rounded p-4 flex flex-col gap-2.5">
              <div className="flex items-center justify-between">
                <span className="text-[12px] font-medium text-[#8B98A5]">Configuration Presets</span>
                <button
                  type="button"
                  onClick={() => applyPreset('lab')}
                  className="font-mono text-[11px] text-[#2DD4BF] hover:underline cursor-pointer"
                >
                  Reset
                </button>
              </div>
              <div className="grid grid-cols-1 gap-1.5">
                {Object.entries(PRESETS).map(([key, item]) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => applyPreset(key)}
                    className={`text-left px-3 py-2 rounded border transition-colors cursor-pointer ${
                      activePreset === key
                        ? 'bg-[#1A222B] border-[#2DD4BF] text-[#E6EDF3]'
                        : 'bg-[#0D1115] border-[#1E2730] text-[#8B98A5] hover:bg-[#141A21] hover:text-[#E6EDF3]'
                    }`}
                  >
                    <div className="text-[12px] font-medium">{item.label}</div>
                    <div className="font-mono text-[10px] text-[#6E7B88]">{item.sub}</div>
                  </button>
                ))}
              </div>
            </div>

            {/* Coil Winding Parameters (Copper Accent) */}
            <article className="bg-[#10151A] border border-[#1E2730] rounded p-4 flex flex-col gap-3.5">
              <header className="flex items-center justify-between border-b border-[#1E2730] pb-2.5">
                <div className="flex items-center gap-2">
                  <SlidersHorizontal className="w-4 h-4 text-[#F4A261]" />
                  <h2 className="font-display text-[14px] font-semibold text-[#F4A261]">
                    Coil Winding Parameters
                  </h2>
                </div>
                <span className="font-mono text-[11px] text-[#8B98A5]">Jφ</span>
              </header>

              <div className="flex flex-col gap-3" style={{ '--slider-accent': '#F4A261' } as React.CSSProperties}>
                <SliderField
                  label="Turns N"
                  valueDisplay={`${params.N}`}
                  value={params.N}
                  min={100}
                  max={800}
                  step={20}
                  accent="text-[#F4A261]"
                  onChange={(v) => updateParam('N', v)}
                />
                <SliderField
                  label="Current I [A]"
                  valueDisplay={`${params.I.toFixed(1)} A`}
                  value={params.I}
                  min={2}
                  max={50}
                  step={0.5}
                  accent="text-[#F4A261]"
                  onChange={(v) => updateParam('I', v)}
                />
                <SliderField
                  label="Coil Length ℓ [mm]"
                  valueDisplay={`${params.ell} mm`}
                  value={params.ell}
                  min={10}
                  max={120}
                  step={1}
                  accent="text-[#F4A261]"
                  onChange={(v) => updateParam('ell', v)}
                />
                <div className="grid grid-cols-2 gap-3">
                  <SliderField
                    label="r₁ [mm]"
                    valueDisplay={`${params.r1}`}
                    value={params.r1}
                    min={3.5}
                    max={20}
                    step={0.5}
                    accent="text-[#F4A261]"
                    onChange={(v) => updateParam('r1', v)}
                  />
                  <SliderField
                    label="r₂ [mm]"
                    valueDisplay={`${params.r2}`}
                    value={params.r2}
                    min={6.5}
                    max={42}
                    step={0.5}
                    accent="text-[#F4A261]"
                    onChange={(v) => updateParam('r2', v)}
                  />
                </div>
              </div>
            </article>

            {/* Ferromagnetic Slug Parameters */}
            <article className="bg-[#10151A] border border-[#1E2730] rounded p-4 flex flex-col gap-3.5">
              <header className="flex items-center justify-between border-b border-[#1E2730] pb-2.5">
                <div className="flex items-center gap-2">
                  <Box className="w-4 h-4 text-[#2DD4BF]" />
                  <h2 className="font-display text-[14px] font-semibold text-[#E6EDF3]">
                    Ferromagnetic Slug
                  </h2>
                </div>
                <span className="font-mono text-[11px] text-[#8B98A5]">a &lt; r₁</span>
              </header>

              <div className="flex flex-col gap-3" style={{ '--slider-accent': '#2DD4BF' } as React.CSSProperties}>
                <div className="grid grid-cols-2 gap-3">
                  <SliderField
                    label="Radius a"
                    valueDisplay={`${params.a.toFixed(1)} mm`}
                    value={params.a}
                    min={2.5}
                    max={Math.max(3.5, params.r1 - 0.5)}
                    step={0.25}
                    accent="text-[#2DD4BF]"
                    onChange={(v) => updateParam('a', v)}
                  />
                  <SliderField
                    label="Length L"
                    valueDisplay={`${params.L} mm`}
                    value={params.L}
                    min={10}
                    max={80}
                    step={1}
                    accent="text-[#2DD4BF]"
                    onChange={(v) => updateParam('L', v)}
                  />
                </div>
                <SliderField
                  label="Permeability μr"
                  valueDisplay={`${params.mur}`}
                  value={params.mur}
                  min={20}
                  max={2000}
                  step={20}
                  accent="text-[#2DD4BF]"
                  onChange={(v) => updateParam('mur', v)}
                />
                <SliderField
                  label="Slug Position zs"
                  valueDisplay={`${params.zs >= 0 ? '+' : ''}${params.zs.toFixed(1)} mm`}
                  value={params.zs}
                  min={-90}
                  max={90}
                  step={0.5}
                  accent="text-[#2DD4BF]"
                  onChange={(v) => {
                    setIsPlaying(false);
                    updateParam('zs', v);
                  }}
                />
                <SliderField
                  label="Mass m [g]"
                  valueDisplay={`${params.mass.toFixed(1)} g`}
                  value={params.mass}
                  min={5}
                  max={150}
                  step={0.5}
                  accent="text-[#8B98A5]"
                  onChange={(v) => updateParam('mass', v)}
                />

                <label className="pt-2.5 border-t border-[#1E2730] flex items-center justify-between gap-2 cursor-pointer">
                  <span className="text-[12px] text-[#E6EDF3]">
                    Auto-Cutoff at z = 0 <span className="text-[#8B98A5]">(No Suck-Back)</span>
                  </span>
                  <input
                    type="checkbox"
                    checked={params.cutoff}
                    onChange={(e) => updateParam('cutoff', e.target.checked)}
                    className="w-4 h-4 accent-[#2DD4BF] cursor-pointer"
                  />
                </label>
              </div>
            </article>

            {/* Collapsible Model II Galerkin Resolution */}
            <details className="bg-[#10151A] border border-[#1E2730] rounded p-4 group">
              <summary className="cursor-pointer list-none flex items-center justify-between text-[13px] font-display font-semibold text-[#E6EDF3]">
                <span className="flex items-center gap-1.5">
                  <ChevronDown className="w-4 h-4 text-[#8B98A5] transition-transform group-open:rotate-180" />
                  Model II Galerkin Mesh
                </span>
                <span className="font-mono text-[11px] text-[#2DD4BF]">
                  {params.nz}×({params.Nz}+{params.Nr})
                </span>
              </summary>
              <div
                className="pt-3.5 flex flex-col gap-3"
                style={{ '--slider-accent': '#2DD4BF' } as React.CSSProperties}
              >
                <SliderField
                  label="Axial Cells (nz)"
                  valueDisplay={`${params.nz}`}
                  value={params.nz}
                  min={4}
                  max={20}
                  step={2}
                  accent="text-[#2DD4BF]"
                  onChange={(v) => updateParam('nz', v)}
                />
                <div className="grid grid-cols-2 gap-3">
                  <SliderField
                    label="Nz (J0)"
                    valueDisplay={`${params.Nz}`}
                    value={params.Nz}
                    min={1}
                    max={6}
                    step={1}
                    accent="text-[#2DD4BF]"
                    onChange={(v) => updateParam('Nz', v)}
                  />
                  <SliderField
                    label="Nr (J1)"
                    valueDisplay={`${params.Nr}`}
                    value={params.Nr}
                    min={0}
                    max={6}
                    step={1}
                    accent="text-[#2DD4BF]"
                    onChange={(v) => updateParam('Nr', v)}
                  />
                </div>
                <p className="font-mono text-[10px] text-[#6E7B88]">
                  Unknowns: {params.nz * (params.Nz + params.Nr)} · Full sweep: {sim.sweepTimeMs.toFixed(0)} ms
                </p>
              </div>
            </details>
          </aside>

          {/* RIGHT VISUALIZATION & TELEMETRY STAGE */}
          <div className="lg:col-span-9 flex flex-col gap-4">
            {/* Mobile/Tablet Solver Mode Selector */}
            <div className="flex xl:hidden items-center justify-between gap-2 bg-[#10151A] border border-[#1E2730] rounded p-2">
              <span className="text-[12px] text-[#8B98A5] pl-1">Solver Mode:</span>
              <div className="inline-flex bg-[#0D1115] p-1 rounded border border-[#1E2730] gap-1">
                {(
                  [
                    { id: 'model1', label: 'Model I' },
                    { id: 'model2', label: 'Model II' },
                    { id: 'both', label: 'Compare Both' },
                  ] as const
                ).map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setMode(t.id)}
                    className={`px-2.5 py-1 rounded-sm text-[11px] font-medium cursor-pointer ${
                      mode === t.id ? 'bg-[#1A222B] text-[#2DD4BF]' : 'text-[#8B98A5]'
                    }`}
                  >
                    {t.label}
                  </button>
                ))}
              </div>
            </div>

            {/* HERO CANVAS CARD */}
            <article className="bg-[#10151A] border border-[#1E2730] rounded p-4 flex flex-col gap-3">
              <header className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2.5">
                  <h1 className="font-display text-[17px] font-semibold text-[#E6EDF3]">
                    Axisymmetric r–z Cutaway &amp; Live Flux Field
                  </h1>
                  <span
                    className={`px-2.5 py-0.5 rounded-full font-mono text-[11px] border ${
                      cutoffActive
                        ? 'bg-[#1A222B] text-[#8B98A5] border-[#2C3845]'
                        : params.zs > 0
                        ? 'bg-[#33101B] text-[#FDA4AF] border-[#F43F5E]/60'
                        : 'bg-[#112426] text-[#2DD4BF] border-[#2DD4BF]/40'
                    }`}
                  >
                    {cutoffActive
                      ? 'COIL CUTOFF (z > 0)'
                      : params.zs > 0
                      ? 'SUCK-BACK REGIME (zs > 0)'
                      : 'ACCELERATING (zs < 0)'}
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-3.5 font-mono text-[11px] text-[#8B98A5]">
                  <span className="text-[#F4A261]">⊙/⊗ Coil Jφ</span>
                  <span className="text-[#2DD4BF]">━ RK4 Flux B(r,z)</span>
                  <span className="text-[#2DD4BF]">→ M(r,z)</span>
                  <span className="text-[#F43F5E]">■ Suck-Back</span>
                </div>
              </header>

              <CoilGunCanvas
                params={params}
                mode={mode}
                F1={sim.F1AtSlug}
                model2={sim.model2AtSlug}
                peakBz0={sim.fieldAtOrigin.Bz}
                chiEff={sim.demag.chiEff}
                onScrubZs={(z) => {
                  setIsPlaying(false);
                  updateParam('zs', z);
                }}
                isPlaying={isPlaying}
                liveVelocity={liveVelocity}
                simSpeed={simSpeed}
              />

              {/* Controls & Scrub Bar */}
              <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={handleLaunch}
                    className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded bg-[#2DD4BF] hover:bg-[#14B8A6] text-[#042F2E] font-medium text-[12px] transition-colors cursor-pointer"
                  >
                    {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5 fill-current" />}
                    <span>{isPlaying ? 'Pause' : 'Launch Slug'}</span>
                  </button>
                  <button
                    type="button"
                    onClick={handleResetPos}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#0D1115] hover:bg-[#1A222B] text-[#E6EDF3] border border-[#1E2730] text-[12px] font-medium transition-colors cursor-pointer"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    <span>Reset zs</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => updateParam('cutoff', !params.cutoff)}
                    title="Switch off coil current at z = 0 to prevent magnetic suck-back"
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded border font-mono text-[11px] transition-colors cursor-pointer ${
                      params.cutoff
                        ? 'bg-[#112426] border-[#2DD4BF]/50 text-[#2DD4BF]'
                        : 'bg-[#33101B] border-[#F43F5E]/50 text-[#FDA4AF]'
                    }`}
                  >
                    <span>Cutoff z=0: {params.cutoff ? 'ON (Launch)' : 'OFF (Suck-Back)'}</span>
                  </button>
                  <div
                    role="group"
                    aria-label="Simulation playback speed"
                    className="inline-flex items-center bg-[#0D1115] p-0.5 rounded border border-[#1E2730] gap-0.5"
                  >
                    {(
                      [
                        { val: 1 as const, label: '1×' },
                        { val: 0.25 as const, label: '0.25×' },
                        { val: 0.1 as const, label: '0.1× Slow-Mo' },
                      ]
                    ).map((sp) => (
                      <button
                        key={sp.val}
                        type="button"
                        onClick={() => setSimSpeed(sp.val)}
                        className={`px-2 py-1 rounded-sm font-mono text-[11px] transition-colors cursor-pointer ${
                          simSpeed === sp.val
                            ? sp.val < 1
                              ? 'bg-[#2A1D12] text-[#F4A261] border border-[#F4A261]/50'
                              : 'bg-[#1A222B] text-[#2DD4BF] border border-[#1E2730]'
                            : 'text-[#8B98A5] hover:text-[#E6EDF3] border border-transparent'
                        }`}
                      >
                        {sp.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div
                  className="flex-1 min-w-[240px] flex items-center gap-3"
                  style={{ '--slider-accent': '#2DD4BF' } as React.CSSProperties}
                >
                  <span className="font-mono text-[11px] text-[#8B98A5] shrink-0">
                    Drag canvas or scrub zs:
                  </span>
                  <input
                    type="range"
                    min={-90}
                    max={90}
                    step={0.5}
                    value={params.zs}
                    onChange={(e) => {
                      setIsPlaying(false);
                      updateParam('zs', Number(e.target.value));
                    }}
                    className="studio-slider w-full cursor-pointer"
                  />
                  <span className="font-mono text-[12px] text-[#2DD4BF] tabular-nums shrink-0 w-[72px] text-right">
                    {params.zs >= 0 ? '+' : ''}
                    {params.zs.toFixed(1)} mm
                  </span>
                </div>
              </div>
            </article>

            {/* LIVE KPI TELEMETRY STRIP (5 compact monospace cards) */}
            <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-5 gap-3 items-stretch">
              <KpiCard
                label="Peak Bz(0)"
                value={`${(sim.fieldAtOrigin.Bz * 1e3).toFixed(1)} mT`}
                sub="Exact Biot–Savart"
                valueClass="text-[#2DD4BF]"
              />
              <KpiCard
                label="Nm · χeff"
                value={`${sim.demag.Nm.toFixed(3)} · ${sim.demag.chiEff.toFixed(1)}`}
                sub="Bessel J₁ Integral"
                valueClass="text-[#E6EDF3]"
              />
              <KpiCard
                label="Axial Force Fz"
                value={`${displayedForce >= 0 ? '+' : ''}${displayedForce.toFixed(2)} N`}
                sub={
                  cutoffActive
                    ? 'Coil Cutoff Active'
                    : mode === 'model1'
                    ? 'Model I (Dipole)'
                    : `Model II (Δ ${sim.modelGapPct >= 0 ? '+' : ''}${sim.modelGapPct.toFixed(1)}%)`
                }
                valueClass={displayedForce < 0 ? 'text-[#F43F5E]' : 'text-[#2DD4BF]'}
              />
              <KpiCard
                label="Work W(A→B)"
                value={`${(sim.workJ * 1e3).toFixed(1)} mJ`}
                sub="∫ Fz dzs from −90 mm"
                valueClass="text-[#F4A261]"
              />
              <KpiCard
                label="Predicted Speed v"
                value={`${sim.exitVelocityMs.toFixed(2)} m/s`}
                sub={`√(2W / m) · ${params.mass.toFixed(0)} g`}
                valueClass="text-[#818CF8]"
              />
            </div>

            {/* SYNCHRONIZED DUAL SCIENTIFIC CHARTS */}
            <ScientificCharts
              sweep={sweep}
              zs={params.zs}
              mode={mode}
              cutoff={params.cutoff}
              inCstDomain={inCstDomain}
              cstPoints={cstPoints}
              pinnBundle={pinnBundle}
              onScrubZs={(z) => {
                setIsPlaying(false);
                updateParam('zs', z);
              }}
            />
          </div>
        </section>

        {/* SECTION 2: CST / MAXWELL PINN SURROGATE WORKSPACE */}
        <PinnSurrogateSection
          sweep={sweep}
          sweepTimeMs={sim.sweepTimeMs}
          cstPoints={cstPoints}
          pinnBundle={pinnBundle}
          datasetLabel={datasetLabel}
          onLoadCstData={(pts, label, bundle) => {
            setCstPoints(pts);
            setDatasetLabel(label);
            if (bundle !== undefined) setPinnBundle(bundle);
          }}
          onLoadDesign0Sweep={() => {
            applyPreset('cst0');
            setMode('both');
            window.scrollTo({ top: 0, behavior: 'smooth' });
          }}
          onClearData={() => {
            setCstPoints([]);
            setPinnBundle(null);
            setDatasetLabel(null);
          }}
        />

        {/* SECTION 3: THEORY & ANALYTICAL DERIVATIONS (CIE 328 STEPS 1-4) */}
        <TheorySection params={params} sim={sim} />
      </main>

      {/* FOOTER */}
      <footer className="border-t border-[#1E2730] bg-[#10151A] mt-10">
        <div className="max-w-[1440px] mx-auto px-5 py-4 flex flex-wrap items-center justify-between gap-3 text-[12px] text-[#8B98A5]">
          <span>
            <strong className="text-[#E6EDF3] font-medium">CIE 328: Electromagnetic Fields &amp; Waves I</strong> · Zewail City · Team C3-3 (Youssef Mohamed, Mohamed Tamer, Omar Ihab, Mazen Adel, Mohammed Soliman)
          </span>
          <span className="font-mono text-[11px]">Instructor: Dr. Tamer Ashour Ali · Fall 2026</span>
        </div>
      </footer>
    </div>
  );
}

interface SliderFieldProps {
  label: string;
  valueDisplay: string;
  value: number;
  min: number;
  max: number;
  step: number;
  accent: string;
  onChange: (val: number) => void;
}

const SliderField: React.FC<SliderFieldProps> = ({
  label,
  valueDisplay,
  value,
  min,
  max,
  step,
  accent,
  onChange,
}) => (
  <label className="flex flex-col gap-1.5">
    <div className="flex items-center justify-between">
      <span className="text-[12px] text-[#E6EDF3]">{label}</span>
      <span className={`font-mono text-[11px] tabular-nums ${accent}`}>{valueDisplay}</span>
    </div>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(Number(e.target.value))}
      className="studio-slider w-full cursor-pointer"
    />
  </label>
);

interface KpiCardProps {
  label: string;
  value: string;
  sub: string;
  valueClass: string;
}

const KpiCard: React.FC<KpiCardProps> = ({ label, value, sub, valueClass }) => (
  <article className="bg-[#10151A] border border-[#1E2730] rounded p-3.5 flex flex-col justify-between gap-1">
    <span className="text-[11px] font-medium text-[#8B98A5]">{label}</span>
    <span className={`font-mono text-[19px] font-bold tracking-tight tabular-nums ${valueClass}`}>
      {value}
    </span>
    <span className="font-mono text-[10px] text-[#6E7B88] truncate">{sub}</span>
  </article>
);

export default App;
