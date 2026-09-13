# ONNX Export: ddpm2_simp_ep90.onnx (SIMP-optimized geometry, vf + stiffness conditioning, EMA)

Same schema and U-Net backbone as v2 (below) -- `cond = [vf, stiff_low, stiff_med,
stiff_high]`, 4-dim -- but trained on a completely different data source: 5,000
cells that are themselves the output of a real from-scratch density-based SIMP
inverse-homogenization solver (`scripts/generate_simp_dataset.py`), not
hand-drawn clip art, across a deliberately balanced spread of 6 extremal
objectives (bulk 22%/shear 23%/auxetic 24%/anisotropic 12%/uniaxial_x 10%/
uniaxial_y 9% of the training set -- see "Why a rebalanced dataset" below).
Trained with `DDPM_CONTINUOUS=1` (`ddpm2.py`) on the *continuous* density
field each cell converged to, not its thresholded binary image -- diffusing a
smooth density and thresholding once at the very end, rather than training the
UNet to predict a hard step function throughout. 90 epochs (`--reg 0.05`; the
solidity/TV penalty made no measurable difference here, tested both ways). EMA
weights. This is the second checkpoint shipped under this filename -- the
first (see "Why a rebalanced dataset") is documented here for the trade-off
it revealed, not because it's still in `model/`.

## Why continuous-density training
Every prior retrain on this project (spinodoid data, a wider UNet, 64px, a
downloaded dataset, and this same SIMP dataset trained on its *thresholded
binary* images) hit the same wall: raw (unpostprocessed) samples fragment into
many disconnected components regardless of how clean the training data is --
see `memory` of this project's iteration history for the full account. The
working theory was that thresholded-binary training forces the UNet to predict
a sharp step function at every boundary, and diffusion noise near that
threshold is what fragments into speckle. Training on the continuous density
field instead confirmed it: mean raw-sample component count 9.4 (binary-SIMP)
-> 1.5-1.7 (continuous), periodic connectivity 54% -> 81-92%, matching/beating
the original clip-art model's connectivity. It needed roughly 3x the epoch
budget every other experiment on this track used (30) before the improvement
showed up cleanly -- at 30 epochs the raw output was a noisy gray texture that
thresholded into blurry blobs; at 90 it reproduces genuinely clean, connected
lattice structures. Pushing training further to 150 epochs was tried and
**regressed** quality (components 1.52->3.26, connected 91.7%->79.2%) even
though the MSE loss was still slowly falling -- the same "loss keeps dropping
but conditioning/quality peaks mid-training then decays" lesson already hit
twice elsewhere in this project (v2 peaked at epoch 25 not 29; the auxetic
specialist peaked at epoch 120 of 240). Select checkpoints by a measured
quality probe, never by the loss curve alone.

## Why a rebalanced dataset
The first 5,000-cell SIMP dataset sampled all 6 objectives with equal
probability, but single-axis objectives (shear/uniaxial/anisotropic) legitimately
disconnect their unconstrained direction more often (no incentive to stay
connected there), so the ACCEPTED mix skewed hard: bulk/shear/auxetic ~93%,
uniaxial/anisotropic ~7%. A model trained on that mix (first ddpm2_simp_ep90.onnx)
measured mean 1.52 components / 91.7% connected / 95.8% clean -- the best raw
connectivity of any checkpoint on this track -- but its output leaned toward
one visual character (circular blobs/X-braces) rather than the fuller variety
the SIMP solver can produce. `generate_simp_dataset.py` gained `OBJECTIVE_WEIGHTS`
(oversampling the harder objectives ~2-5x, inverse to their observed accept
rate) and stronger floor-weight coefficients in `_objective_grad` (uniaxial_x/y
1.6x->3.2x, anisotropic 2.2x->3.2x) to keep more of them connected; attempts
per cell raised 6->10. Net effect on a full regeneration: accepted mix moved to
bulk 22%/shear 23%/auxetic 24%/anisotropic 12%/uniaxial_x 10%/uniaxial_y 9%.
Retraining on this rebalanced set for the same 90 epochs gave mean 1.71
components / 81.25% connected / 87.5% clean -- slightly worse on pure
connectivity than the first checkpoint, but visibly more varied output
(elongated/directional structures alongside the circular blobs). Shipped this
version: a deliberate choice to prioritize the SIMP solver's actual geometric
diversity over the single best connectivity score.

## Graph interface
Identical to v2's: `x [b,1,32,32]` f32, `t [b]` int64, `cond [b,4]` f32 =
`[vf, stiff_low, stiff_med, stiff_high]`. Outputs `eps_c`, `eps_u`. Browser CFG:
`eps = eps_u + w*(eps_c - eps_u)`, recommended `w = 3`. Same DDIM scheduler.

## Verification
- Per-step parity vs PyTorch: 2.9e-6 (cond) / 2.9e-6 (uncond).
- Full 50-step DDIM loop (numpy scheduler + ONNX vs PyTorch, matched CPU RNG):
  mean IoU 1.0000.
- Opset 17, 8.06 MB.
- End-to-end browser check (headless Playwright, no chromium-cli available so
  a scratch `npm install playwright && npx playwright install chromium` was
  used instead): both this model and the clip-art model reach "Done. N/N
  connected." with zero console/page errors.

## vf calibration (ep90, guidance 3, rebalanced dataset)
CAL_REQUEST  = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
CAL_ACHIEVED = [0.298, 0.321, 0.388, 0.539, 0.766, 0.927]
Well-behaved (monotonic, usably-spaced) for requests 0.2-0.5, achieved
~0.30-0.54. Above request 0.5 the response saturates fast toward fully solid
(0.6->0.77, 0.7->0.93) -- a qualitatively different shape than v2's smoothly-
compressed-but-monotonic-throughout curve, so treat 0.6/0.7 requests as "ask
for high vf," not as finely controllable.

## Measured controllability (ep90, guidance 3, homogenized, rebalanced dataset)
- vf tracking: see calibration table above.
- stiffness: low E ~0.158, medium ~0.167, high ~0.263 at vf 0.45 -- about 1.7x
  low-to-high separation (somewhat less than v2's ~2x), but medium sits close
  to low rather than evenly between the two.
- raw-sample connectivity (n=96 across vf 0.3-0.6 x stiff low/med/high): mean
  1.71 components, mean largest-component-fraction 0.941, 81.25% periodically
  connected, 87.5% single-piece-clean (largest-frac>=0.85) -- all measured with
  NO postprocessing (no Solidify/SIMP-polish/guidance).

## Honest limits
- Newer and less exercised than v2 -- shipped as an alternative "Geometry
  style" option in the browser, not the default.
- vf's reliable range (0.30-0.54) skews lower and is narrower than v2's
  (0.37-0.57); requests above ~0.5 collapse together.
- Stiffness separation (1.7x) is somewhat weaker than v2's (2x), and the
  medium bucket is weakly differentiated from low.
- Trained on only 5,000 cells for 90 epochs on a single dataset seed. 90
  epochs is a measured peak, not a floor -- more training regressed quality
  (see above), so don't assume further training on a similar dataset helps
  without re-measuring.
- Morphology reads as a connected organic lattice/web (rounded voids, smooth
  boundaries, some elongated/directional features) rather than the sharper
  strut/plate bracing the SIMP training data itself contains -- a real,
  visually-confirmed characteristic of this checkpoint, not a measurement
  artifact.

# ONNX Export: ddpm_aux_ep120.onnx (auxetic specialist, vf + nu conditioning, EMA)

Dedicated auxetic DDPM trained on 2,000 rotating-squares cells (rigid squares
joined by corner hinges, drawn native at 32x32, FEM-labeled by the Stage-3
homogenizer; 63% measured auxetic, nu down to ~-1.0). Same U-Net backbone as
v2. EMA weights from epoch 120 of 240, selected by a controllability probe:
nu conditioning PEAKS at ep120 (67% auxetic at request -0.8, best-of-batch to
-1.7) and decays with further training (12% by ep240) - same
conditioning-vs-overtraining tradeoff v2 hit.

## Why a separate model
Four attempts to add auxetic control to the mixed 10,040-cell model failed:
warm-started scalar-nu channel, from-scratch scalar-nu, TopoDiff-style spatial
cond planes, and an auxetic-class one-hot. The small mixed model's global
conditioning biases statistics (vf, ~2x stiffness) but cannot switch geometry
FAMILY. Within the homogeneous rotating-squares family, conditioning is a
smooth geometry mapping and works. A v2-replica retrain in this environment
reproduced the shipped v2 vf response (0.366/0.444/0.533 for requests
0.2/0.45/0.7), ruling out environment/code differences.

## Graph interface
- Inputs:  x [b,1,32,32] f32, t [b] int64, cond [b,2] f32 = [vf, nu]
- Outputs: eps_c, eps_u. Browser CFG: eps = eps_u + w*(eps_c - eps_u), w = 3.
- Scheduler identical to v2 (DDIM, betas linspace(1e-4, 0.02, 400)).

## Verification
- Per-step parity vs PyTorch: 4.7e-6 (cond) / 5.2e-6 (uncond).
- Full 50-step DDIM loop (numpy scheduler + ONNX vs PyTorch, matched CPU RNG):
  mean IoU 1.0000.

## Measured behaviour (ep120, guidance 3, request vf 0.47, n=32)
- request nu -0.2 .. -1.0: 50-62% of cells measure nu < -0.01; median -0.02 to
  -0.15; best-of-batch typically -0.3 .. -0.8 (occasionally beyond -1).
- The browser passes the target nu through (clamped to [-1.0, -0.2]) and ranks
  the batch by measured nu vs target: best cell usually within 0.1-0.2 of
  targets down to about -0.6.
- vf control is WEAK in this model: generated vf ~0.55 +/- 0.04 regardless of
  request. The demo says so; rank-by-measurement still applies.
- Inference time (measured, 50 DDIM steps, batch 1): 0.38 s on an RTX 5060
  laptop GPU, 0.52 s CPU (PyTorch 2.11). Replaces the old ~4 s estimate.

# ONNX Export v2: ddpm2_ep25.onnx (vf + stiffness conditioning, EMA)

Re-export after retraining on 8,040 cells with two-property conditioning and EMA.
Exports the EMA weights from epoch 25, selected by controllability (not loss):
epoch 29 had lower loss but weaker conditioning.

## Verification
- Per-step parity vs PyTorch: 1.9e-6 (cond) / 1.4e-6 (uncond).
- Full DDIM loop (numpy scheduler + ONNX) vs PyTorch: 0.9989 mean IoU.
- Opset 17, 8.06 MB. GroupNorm/SiLU/time-embedding export correctly.

## Graph interface  (CHANGED from v1: cond is now 4-dim)
- Inputs:  x [b,1,32,32] f32, t [b] int64, cond [b,4] f32
- cond = [volume_fraction, stiff_low, stiff_med, stiff_high]
  (vf is a scalar in ~[0.2,0.7]; the three stiffness entries are a one-hot)
- Outputs: eps_c [b,1,32,32], eps_u [b,1,32,32]
- Browser does CFG: eps = eps_u + w*(eps_c - eps_u). Recommended guidance w = 3.0.

## Scheduler (unchanged): DDIM, 50 steps
betas = linspace(1e-4, 0.02, 400); abar = cumprod(1-betas).
Per step: run model -> CFG combine -> x0 = (x - sqrt(1-a)*eps)/sqrt(a), clamp [-1,1]
-> x = sqrt(a_prev)*x0 + sqrt(1-a_prev)*eps. Final step: x = x0. Threshold at 0.5.

## vf calibration (epoch 25, guidance 3) — ship this with the model
CAL_REQUEST  = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
CAL_ACHIEVED = [0.367, 0.400, 0.442, 0.488, 0.529, 0.567]
To hit a target achieved vf, interpolate-invert this map to get the request value.
Reliable target range is ~0.37-0.57 (the model's vf response is monotonic but
compressed); requests outside that saturate.

## Measured controllability (epoch 25, guidance 3, homogenized)
- vf tracking: requests 0.2/0.4/0.6 -> achieved 0.36/0.44/0.51 (monotonic).
- stiffness: low E ~0.044 vs high E ~0.089 (about 2x separation) at vf 0.45.
- connectivity: 22-24 of 24 samples periodically connected.

## Honest limits
- vf range is compressed (calibratable within ~0.37-0.57). Wider range needs a
  stronger conditioning signal or more training; loss-based overtraining instead
  WEAKENS conditioning (epoch 29 < epoch 25), so select by the controllability probe.
- No auxetic conditioning: the dataset has essentially no negative-Poisson cells,
  so that target still comes only from the JS rejection filter, and rarely succeeds.
