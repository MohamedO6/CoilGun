import React from 'react';
import { MathTex } from './MathTex';
import type { FullSimResult } from '../physics/engine';
import type { SimParams } from '../physics/types';

interface TheorySectionProps {
  params: SimParams;
  sim: FullSimResult;
}

export const TheorySection: React.FC<TheorySectionProps> = ({ params, sim }) => {
  return (
    <section id="theory-derivations" className="flex flex-col gap-5 pt-8 border-t border-[#1E2730]">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex flex-col gap-1.5 max-w-3xl">
          <h2 className="font-display text-[26px] font-semibold tracking-tight text-[#E6EDF3]">
            Theory &amp; Analytical Derivations
          </h2>
          <p className="text-[14px] text-[#8B98A5]">
            Exact symbolic formulation from <span className="font-mono text-[#E6EDF3]">C3-3_Coil_Gun_Theory.pdf</span> (CIE 328: Electromagnetic Fields &amp; Waves I) with live numerical evaluation for the active geometry.
          </p>
        </div>

        {/* Live Verification Badges */}
        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
          <span className="px-2.5 py-1 rounded bg-[#10151A] border border-[#1E2730] text-[#2DD4BF]">
            Reciprocity ‖G−Gᵀ‖/‖G‖ = {sim.model2AtSlug.reciprocityErr.toExponential(1)}
          </span>
          <span className="px-2.5 py-1 rounded bg-[#10151A] border border-[#1E2730] text-[#818CF8]">
            Step 4 Cross-Check Δ = {(sim.reactionCheck.relError * 100).toFixed(3)}%
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4 items-stretch">
        {/* Step 1 */}
        <article className="bg-[#10151A] border border-[#1E2730] rounded p-5 flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px] text-[#F4A261]">Step 1 · Appendix A</span>
            <span className="font-mono text-[11px] text-[#6E7B88]">Eq. (1–2)</span>
          </div>
          <h3 className="font-display text-[17px] font-semibold text-[#E6EDF3]">Exact Coil Field B<sub>c</sub>(z)</h3>
          <p className="text-[13px] text-[#8B98A5] leading-relaxed">
            Superposes Biot–Savart rings over r′ ∈ [r₁, r₂] and z′ ∈ [−ℓ/2, ℓ/2] in closed form.
          </p>
          <div className="bg-[#090C0E] border border-[#1E2730] rounded px-3 py-2 text-[12px] overflow-x-auto">
            <MathTex
              display
              tex={String.raw`B_z(z) = K\!\left[g\!\left(z+\tfrac{\ell}{2}\right) - g\!\left(z-\tfrac{\ell}{2}\right)\right]`}
            />
          </div>
          <div className="mt-auto pt-2.5 border-t border-[#1E2730] flex flex-col gap-1 font-mono text-[11px] text-[#8B98A5] tabular-nums">
            <div className="flex justify-between">
              <span>J_φ:</span>
              <span className="text-[#F4A261]">{(sim.fieldAtOrigin.Jphi / 1e6).toFixed(2)} MA/m²</span>
            </div>
            <div className="flex justify-between">
              <span>B_z(z_s):</span>
              <span className="text-[#E6EDF3]">{(sim.fieldAtSlug.Bz * 1e3).toFixed(2)} mT</span>
            </div>
            <div className="flex justify-between">
              <span>∂B_z/∂z:</span>
              <span className="text-[#E6EDF3]">{sim.fieldAtSlug.dBz.toFixed(3)} T/m</span>
            </div>
          </div>
        </article>

        {/* Step 2 */}
        <article className="bg-[#10151A] border border-[#1E2730] rounded p-5 flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px] text-[#2DD4BF]">Step 2 · Appendix B</span>
            <span className="font-mono text-[11px] text-[#6E7B88]">Eq. (3, 19)</span>
          </div>
          <h3 className="font-display text-[17px] font-semibold text-[#E6EDF3]">Demagnetizing Factor N<sub>m</sub></h3>
          <p className="text-[13px] text-[#8B98A5] leading-relaxed">
            Volume-averages the end-face magnetic charge self-field H<sub>d</sub> via Bessel J₁ quadrature.
          </p>
          <div className="bg-[#090C0E] border border-[#1E2730] rounded px-3 py-2 text-[12px] overflow-x-auto">
            <MathTex
              display
              tex={String.raw`N_m = \frac{2a}{L}\!\int_0^\infty\! J_1^2(x)\frac{1-e^{-xL/a}}{x^2}\,dx`}
            />
          </div>
          <div className="mt-auto pt-2.5 border-t border-[#1E2730] flex flex-col gap-1 font-mono text-[11px] text-[#8B98A5] tabular-nums">
            <div className="flex justify-between">
              <span>N_m (exact):</span>
              <span className="text-[#2DD4BF]">{sim.demag.Nm.toFixed(4)}</span>
            </div>
            <div className="flex justify-between">
              <span>N_d / N(0) check:</span>
              <span className="text-[#E6EDF3]">{sim.demag.Nd.toFixed(3)} / {sim.demag.Nmid.toFixed(3)}</span>
            </div>
            <div className="flex justify-between">
              <span>χ_eff (μr={params.mur}):</span>
              <span className="text-[#E6EDF3]">{sim.demag.chiEff.toFixed(2)}</span>
            </div>
          </div>
        </article>

        {/* Step 3 */}
        <article className="bg-[#10151A] border border-[#1E2730] rounded p-5 flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px] text-[#2DD4BF]">Step 3 · Appendix C &amp; D</span>
            <span className="font-mono text-[11px] text-[#6E7B88]">Eq. (4–8)</span>
          </div>
          <h3 className="font-display text-[17px] font-semibold text-[#E6EDF3]">Model I vs. Model II</h3>
          <p className="text-[13px] text-[#8B98A5] leading-relaxed">
            Model II lifts uniform-M by solving the full Fourier–Bessel Galerkin system across n<sub>z</sub> cells.
          </p>
          <div className="bg-[#090C0E] border border-[#1E2730] rounded px-3 py-2 text-[12px] overflow-x-auto">
            <MathTex
              display
              tex={String.raw`\bigl(\mathbf{W} - (\mu_r-1)\mathbf{G}\bigr)\mathbf{x} = (\mu_r-1)\mathbf{h}`}
            />
          </div>
          <div className="mt-auto pt-2.5 border-t border-[#1E2730] flex flex-col gap-1 font-mono text-[11px] text-[#8B98A5] tabular-nums">
            <div className="flex justify-between">
              <span>F_z^(I) (Dipole):</span>
              <span className="text-[#F4A261]">{sim.F1AtSlug >= 0 ? '+' : ''}{sim.F1AtSlug.toFixed(3)} N</span>
            </div>
            <div className="flex justify-between">
              <span>F_z^(II) (Galerkin):</span>
              <span className="text-[#2DD4BF]">{sim.model2AtSlug.Fz >= 0 ? '+' : ''}{sim.model2AtSlug.Fz.toFixed(3)} N</span>
            </div>
            <div className="flex justify-between">
              <span>Peak Gap (I vs II):</span>
              <span className="text-[#F43F5E]">{sim.modelGapPct >= 0 ? '+' : ''}{sim.modelGapPct.toFixed(1)}%</span>
            </div>
          </div>
        </article>

        {/* Step 4 */}
        <article className="bg-[#10151A] border border-[#1E2730] rounded p-5 flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px] text-[#818CF8]">Step 4 · Appendix E</span>
            <span className="font-mono text-[11px] text-[#6E7B88]">Eq. (21)</span>
          </div>
          <h3 className="font-display text-[17px] font-semibold text-[#E6EDF3]">Reaction Cross-Check</h3>
          <p className="text-[13px] text-[#8B98A5] leading-relaxed">
            Integrates I dℓ × B<sub>dip</sub> around the coil turns and verifies Newton&apos;s third law numerically.
          </p>
          <div className="bg-[#090C0E] border border-[#1E2730] rounded px-3 py-2 text-[12px] overflow-x-auto">
            <MathTex
              display
              tex={String.raw`F_z = -F_{\text{turn}} = +\frac{3\mu_0 m I r^2 (z-z')}{2R^5}`}
            />
          </div>
          <div className="mt-auto pt-2.5 border-t border-[#1E2730] flex flex-col gap-1 font-mono text-[11px] text-[#8B98A5] tabular-nums">
            <div className="flex justify-between">
              <span>m · ∂B_z/∂z:</span>
              <span className="text-[#E6EDF3]">{sim.reactionCheck.F_dipole >= 0 ? '+' : ''}{sim.reactionCheck.F_dipole.toFixed(4)} N</span>
            </div>
            <div className="flex justify-between">
              <span>−∬ I dℓ × B_dip:</span>
              <span className="text-[#818CF8]">{sim.reactionCheck.F_reaction >= 0 ? '+' : ''}{sim.reactionCheck.F_reaction.toFixed(4)} N</span>
            </div>
            <div className="flex justify-between">
              <span>Agreement:</span>
              <span className="text-[#2DD4BF]">{((1 - sim.reactionCheck.relError) * 100).toFixed(3)}%</span>
            </div>
          </div>
        </article>
      </div>
    </section>
  );
};
