# Protocol: how does a Bayesian neural network bend space? (pre-registered 2026-12-28, before the main run)

## Question
An ordinary ReLU network bends (folds) its input space one way. A Bayesian neural
network (BNN) holds a whole distribution of weights, so it holds a *crowd* of bendings.
Does that crowd have peculiar characteristics that a single network, a deep ensemble,
or a cheap Bayesian approximation (mean-field VI) does not?

## The data: the two-tap shower
- Inputs: hot-tap flow `h` and cold-tap flow `c`, in litres per minute, observed range 0-6.
- Mixed temperature: `T = (60 h + 15 c) / (h + c)` (hot water 60 °C, cold 15 °C).
- Label "nice" when `lo <= T <= hi` and `h + c >= fmin`, where each shower has its own mood:
  `lo = 35 + N(0,1)`, `hi = 43 + N(0,1)`, `fmin = 4 + N(0, 0.3)` (aleatoric noise).
- Training set: 600 showers, uniform on [0,6]², **excluding a "soaked logbook" hole**: a disk of
  radius 1.2 centred at (h, c) = (3.8, 3.2), which straddles both edges of the nice wedge.
  Data seed 11. A test set of 2000 showers comes from the same distribution (hole excluded), with seed 12.
- Inputs are standardised by the fixed map `u = x/3 - 1` ([0,6] → [-1,1]).
- Regions for metrics (on grids):
  - **D (data):** [0,6]² minus the disk of radius 1.2 at the hole centre.
  - **H (hole):** the disk of radius 1.0 at the hole centre.
  - **F (far):** [0,18]² with max(h, c) > 7 (a new "power shower" whose taps open three times wider).

## Models (all 2-3-1 ReLU, logistic output; 13 parameters)
The width of 3 is chosen so that the hidden space can be drawn exactly in 3D, matching the three
hand-made questions in Part 1.
- Prior: every parameter ~ N(0, σ²), with main σ = 1.
- **MAP:** full-batch Adam (lr 0.01, 6000 steps) on NLL + Gaussian prior; 10 random inits (seeds 100-109).
  The "MAP" network is the one with the lowest loss.
- **Deep ensemble:** all 10 of those networks, equally weighted.
- **Mean-field VI:** diagonal Gaussian q, reparameterised ELBO with 8 MC samples per step, Adam lr 0.01,
  15000 steps. Means start at each of the 5 best MAP solutions and σ_q starts at 0.05; we keep the restart with the best final ELBO.
  We draw 2000 samples from q.
- **HMC (gold standard):** 8 chains, each started from one of the 8 best MAP solutions. Each chain runs 1500 warm-up steps (dual-averaging step size,
  target acceptance 0.8, with a diagonal mass matrix estimated during warm-up) and then 4000 kept steps thinned by 16, for 250 samples per chain and 2000 in total.
  Trajectory length L ~ Uniform{16..48} leapfrog steps.
  Convergence is checked in *function space*: split R-hat of the predicted probability at 50 grid points.

## Measures
- For posterior samples s: BMA probability p̄(x) = mean_s p_s(x).
  Epistemic uncertainty = mutual information **MI = H[p̄] − mean_s H[p_s]** (in nats).
- Confidence = max(p̄, 1 − p̄).
- "Agreement" between two samples = the fraction of training points where they give the same label.
- **Linear CKA** of the hidden activations on the training points (this measure is invariant to neuron permutation and scale).
- Transition width: along the transect h + c = 5, the distance (in L/min along the transect) over which p̄
  goes from 0.1 to 0.9 at each edge of the wedge. We average the two edges.

## Predictions
| # | Prediction | Pass if |
|---|---|---|
| P1 | Uncertainty grows away from home | HMC: mean MI over F ≥ 3 × mean MI over D |
| P2 | Uncertainty also grows in the gap ("in-between") | HMC: mean MI over H ≥ 2 × mean MI over D |
| P3 | Mean-field VI misses the gap | MFVI's H/D MI ratio ≤ 0.5 × HMC's H/D MI ratio |
| P4 | A single ReLU net is overconfident far away; the BNN is less so | MAP mean confidence over F ≥ 0.99, and HMC mean confidence over F ≤ MAP's − 0.05 |
| P5 | Same answers, different folds | over 500 random HMC sample pairs: median agreement ≥ 0.95 **and** median hidden-space CKA ≤ 0.80 |
| P6 | The average of sharp folds is a soft curve | HMC BMA transition width ≥ 1.5 × MAP transition width |
| P7 | The prior speaks only where the data is silent | across σ ∈ {0.5, 1, 2}: HMC test accuracy range < 2 points **and** far-MI max/min ≥ 1.5 |
| P8 | An ensemble is a smaller crowd | ensemble mean MI over F < HMC mean MI over F |
| P9 | Real data (Iris, versicolor vs virginica, petal length and width, standardised) | HMC MI far/data ratio ≥ 3 **and** MAP far confidence ≥ 0.99. Here D = grid points within 0.5 (standardised units) of a training point, and F = points in [-8,8]² farther than 3 from every training point |

## Exploratory (no prediction)
- The same HMC analysis with width 16 (P1, P2, P5 measures).
- Pictures of the hidden spaces of individual posterior samples, and a "fuzzy crease" overlay of ReLU creases.
- Part 1 demonstrations: the best single line (logistic regression) and the perceptron learning rule's mistakes per epoch.

## Pilot (design only)
A pilot on data seed 0 checks the mechanics only: MAP training accuracy, HMC acceptance, R-hat, and run time.
Any design change it causes is recorded below before the main run.

## Changes after the pilot
None. Pilot (seed 0, short chains): gradient check max error 4e-8; MAP train accuracy 0.96 for 8 of 10 inits; HMC acceptance 0.83-0.87; function-space split R-hat median 1.00, max 1.007. The design is kept unchanged.
