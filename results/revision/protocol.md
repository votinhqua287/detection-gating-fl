# Protocol of the supplementary experiments

Written on 2026-12-22 before any of these runs was started. The experiments were
designed after the original results were known, so they are exploratory
follow-ups and are not preregistered.

## Fixed for all runs

K = 20 vehicles, 80 rounds, up to 8 uplink grants per round, 24 candidates per
vehicle and round, duplicate-free FIFO buffer of 256, minimum of 32 samples, 2
local epochs, batch 32, Dirichlet 0.5, eta = 1/3, plain Fed-CE. The default
detector is the unguarded dB-domain statistic with a non-fluctuating target.
Cross-validation: 6 folds x seeds 201-205, seeds averaged inside a fold, the fold
is the unit of inference (Student t, 5 degrees of freedom). Main split: seeds
101-120, the seed is the unit of inference. All contrasts are paired. Every run
is kept. A failed run is repeated with the same seed and reported.

## A. Readiness-based uplink scheduling

* `A_blind`: the original schedule. Eight vehicles are invited uniformly at
  random, and an invited vehicle with fewer than 32 samples sends nothing.
* `A_ready`: every vehicle reports one readiness flag (buffer >= 32 samples)
  before the grants. Ready vehicles of the blind invitation keep their slot, and
  spare slots are filled uniformly from the other ready vehicles. If fewer than
  eight are ready, the remaining slots stay empty. Only the flag is used.
* Stages: cross-validation (primary), main split (secondary).

Comparison 1, equal rounds (80 rounds, 640 opportunities). Metrics: unused
opportunities, empty rounds, distinct contributing vehicles, training exposure,
macro-F1, balanced accuracy, recall per class. Scores are the mean of the last
five rounds, as in the paper.

Comparison 2, equal cap on uplink bits. Cap = 400 model payloads, with a payload
of 25,699 x 32 = 822,368 bits. The ready schedule additionally pays K x b status
bits in every round, with b = 1, 32 and 128 as assumed values. The blind schedule
has no status message. Downlink, headers, coding, compression and
retransmissions are not counted for either schedule. A round is carried out only
if its status bits and all its updates fit under the cap, and the first round
that does not fit ends the run. The trajectory up to that round is identical to
the 80-round run, so the comparison is read from the per-round log. Primary
score: the model after the last complete round. Secondary score: the mean of the
last five complete rounds. Pairs that end below the cap because 80 rounds are
over are kept and counted.

## B. Attribution under the guarded Rayleigh detector

CA-CFAR statistic, Swerling-1 target, P_FA = 1e-4, no false-alarm branch.
`B_fleet` is the fleet-permuted gate (`permute="fleet", rho=0`). On the main split
the informative arm and Fed-Full are the stored runs of the paper after a check
that they reproduce. In the cross-validation both `B_inf` and `B_fleet` are run,
and Fed-Full is the stored run, because it does not depend on the detector.
Quantities: total, volume, selection, volume minus selection, recall per class,
exposure, unused opportunities.

## C. Trace-matched composition control

`C_trace` keeps the buffer history of the informative gate exactly and trains on
the images of the buffered crop identities under a fixed random bijection inside
each vehicle. The buffer size, its order, refresh, eviction, reuse, the sending
vehicles, the number of samples and the FedAvg weights of every round are
therefore identical to the informative run. Informative minus `C_trace` isolates
the within-vehicle composition of the training samples. It contains no
between-vehicle effect.

## Reporting

All contrasts are reported with their sign, including unfavourable ones. The
budget, seeds, endpoints and cap are not changed after the results are seen. No
multiplicity adjustment is applied to these exploratory contrasts, and the paper
says so.

## Notes added after the runs (2026-12-22)

* All 230 planned runs finished without a failure. Two smoke runs (`B_inf`,
  `B_inf_rho0`, main split, seed 101) were added to check that the stored
  informative Rayleigh runs reproduce. 52 runs have a stored counterpart and all
  52 are identical to it.
* Eight more workers were started for folds 4 to 6 of stage B while the main
  runner was working. The runner reports their files as "reused".
* Added after results were seen: the contrast of the selection and volume effects
  between the two detectors, the five-round means of balanced accuracy and
  cyclist recall under the cap, and the pedestrian contrast of DC-Fed and
  Fed-ClassAvg with the Rayleigh detector (stored runs).
* No pair ended below the cap because the 80 rounds were over. The last completed
  round was at most 79.
