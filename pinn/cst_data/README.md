# Coil gun magnetostatic force dataset (CST Studio Suite)

This dataset holds 1,451 magnetostatic finite-element solutions of a single-stage coil gun (reluctance launcher). Each solution is one geometry and one slug position, solved in CST Studio Suite 2026 (LF magnetostatic solver). It is meant for training surrogate models, for example physics-informed neural networks, that predict the axial force on the slug and the magnetic co-energy without running the field solver.

## Physical setup
- A multi-turn solenoid with rectangular cross-section: inner radius `rin`, outer radius `rout`, length `Lc`, `Nt` turns, DC current `Icoil`.
- A solid cylindrical ferromagnetic slug: radius `rs`, length `Ls`, linear relative permeability `mur`. The slug sits on the coil axis.
- `zc` is the axial position of the slug centre relative to the coil centre, in mm. Negative means the slug is outside the coil, on the entry side; 0 means the centres coincide.
- Open boundaries are used. A quarter model with magnetic symmetry planes on x=0 and y=0 was validated against the full model to within 0.2 % in force.

## Files
### `coil_gun_dataset.csv`
One row per solve, 121 designs × 12 positions.

| column | unit | meaning |
|---|---|---|
| design_id | – | geometry index (see `designs.csv`); design 0 is the reference geometry |
| zc | mm | slug centre minus coil centre |
| rs | mm | slug radius |
| rin, rout | mm | coil inner and outer radius |
| Lc | mm | coil length |
| Ls | mm | slug length |
| mur | – | slug relative permeability (linear) |
| Nt | turns | number of turns (fixed at 160) |
| Icoil | A | coil current (fixed at 5 A) |
| Fz | N | axial force on the slug (positive pulls it toward the coil centre) |
| Wco | J | magnetic co-energy |
| W | J | magnetic energy (equals Wco because the material is linear) |
| flux | Wb | flux linkage of the coil |
| solve_s | s | wall-clock solve time |

### `designs.csv`
The 121 geometries. Design 0 is the reference geometry (rs 3.95, rin 5.5, rout 10.3, Lc 25, Ls 61.3 mm, μr 100). Designs 1–120 are Latin-hypercube samples over these ranges:
- rs: 2.5–5 mm
- gap (rin − rs): 0.5–2.5 mm
- winding thickness (rout − rin): 2–10 mm
- Lc: 10–50 mm
- Ls: 15–80 mm
- μr: 20–2000, sampled in log scale

### `baseline_full_sweep.csv`
A separate 49-point CST sweep of the reference geometry from zc = −60 mm to +60 mm, for validation.

## Sampling of positions
For each design the 12 positions run from `-((Ls+Lc)/2 + 15)` mm to 0, cosine-clustered toward the coil, with jitter. Only `zc ≤ 0` is sampled. Use these symmetries to cover the other side:
- Fz(−z) = −Fz(z)
- Wco(−z) = Wco(z)

## Scaling
The material is linear, so energy, co-energy and force all scale with (Nt·Icoil)², and flux linkage scales with Nt²·Icoil. Every row uses Nt·Icoil = 800 A-turns. Rescale for other currents or turn counts.

## Quality checks
- **Virtual work:** the integral of Fz dz matches the change in Wco to within 1.3 % (median) and 4.7 % (worst) per design.
- **Linearity:** W = Wco = flux·I/2 to within 1 %.
- **Symmetry:** |Fz(0)| < 3 % of peak force.
- **Agreement with the reference sweep:** the design-0 points match the full 49-point sweep.

## Suggested use
Predict `log(Wco / (Nt·Icoil)²)` as a smooth function of `(zc, geometry, log10 mur)`, and get Fz = dWco/dz by automatic differentiation. Hold out whole designs, not individual rows, for validation.
