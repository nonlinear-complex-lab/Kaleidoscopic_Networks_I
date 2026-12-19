# Reproducing the results

See the [README](README.md) for the two-pulse demo and Python setup. The archived tables, figures and movies are available without recomputing the model. All data are synthetic. References below are to the article and Supplementary Material for *Kaleidoscopic networks: The cost of repeated exchange under local pulses*.

Figures 1–8 and Table 1 are in the article. Figures S1–S13 and Tables S1–S10 are in Supplementary Appendices A–K. Table S1 is a notation key.

## Verification

From the repository root, run `python verify_tables.py` to check selected reported statistics against the deposited tables using the Python standard library. Run with assertions enabled. For a byte-level check of the reference data, simulation code and media, use `sha256sum -c SHA256SUMS` on Linux or `shasum -a 256 -c SHA256SUMS` on macOS. The checksum file excludes documentation and Git metadata so those can be updated separately.

## Recompute

Install the pinned packages in [requirements.txt](requirements.txt) before running these commands.

- `python demo.py` runs the Figure 1 experiment, checks two final graphs and leaves the data unchanged.
- `python run_all.py` recomputes the tests, the 8 main figures and 13 supplementary figures (Figure 8 uses two files) plus an additional history plot, the offline explorer and the data tables. Its output goes into a new `replication_*` folder. It reports differences with the supplied CSVs. Platform and math-library differences can affect the last digits of floating-point values. The PNG on the README is a raster preview of Figure 1.
- `python run_all.py --movie` also renders two MP4 files and needs FFmpeg. To obtain the smaller QuickTime versions, change into the newly created run directory and run `sh ../encode_movies.sh` from that directory. Movie 1 contains the planar and chain examples. Movie 2 shows the three-dimensional example.

The full workflow includes a 25-amplitude sweep, a refined event search, and several independent checks. It may take considerable time. To reduce worker counts, set the environment variable `KN_WORKERS` to a smaller positive integer, for example `KN_WORKERS=2 python run_all.py` on macOS or Linux. Some scripts are sequential. Run individual simulation scripts only in an expendable copy because some write into `data/` or `figures/`.

## Guide to files

Each table name below denotes a file in [data](data/) with extension `.csv` unless a different folder is specified. The graph dynamics and event finder are in [adaptive_network.py](code/adaptive_network.py) and [flow.py](code/flow.py). The plotting routines also include [figures.py](code/figures.py). Figure PDFs are in [figures](figures/) and the recorded movies are in [media](media/).


| Location | Programs in code/ | Primary numerical outputs |
|---|---|---|
| Figs. 1–2 and S10, Table S3 | atlas.py, flow.py, motionfig.py, validate_flow.py | flow_events, flow_angular, flow_pairs, flow_ensemble, crosscheck |
| Figs. S9 and S11, Tables S4 and S5 | space3d.py, three_fig.py, check3d.py | three_examples, three_events, three_map, three_cubic, three_checks, three_profiles |
| Fig. 3 and energy accounts | paired_front.py, verify_front.py, budget.py | paired_front_data/, front_budget, repeat_radii |
| Figs. S1 and S3, extra history plot | review_figures.py, arms.py, register.py, audit_register.py | arms, register, repeat_blocks, repeat_states |
| Fig. S2 | exchange.py | exchange, exchange_trace, exchange_spectra |
| Theorem C.6, Example A.1 and Fig. S4 | rewrite.py, audit_rewrite.py, sharp.py, commands.py | rewrite, rewrite_pair, sharp |
| Theorems 3.1, 3.2 and C.7, Fig. 5 | reversal.py, stagger.py, graded.py, orthogonal.py | reversal, reversal_trace, reversal_events, stagger, graded, orthogonal |
| Figs. S5–S8 | barriers.py, paired.py, continuous.py, figures.py | barrier_checks, bridges, paired_checks, continuous, paired_scaling, useful_sites |
| Table S6 and Fig. S13 | repeat.py, check_repeat.py, return_pair.py | repeat_*.csv |
| Table 1 and Fig. 8 | ensemble.py, ens_statistics.py, ens_validate.py, ens_reentry.py, conditional.py, training_figure.py | ens_summary, ens_frozen, their _extra tables, ens_curve, ens_conditional, ens_strata, ens_crossings, ens_turns, ens_validation, ens_reentry |
| Table S7 and Fig. 8 | readout.py, radius_ensemble.py | ens_radii, ens_readout, ens_readout_stats, ens_sensitivity, ens_paired, ens_pair_stats, ens_reprobe |
| Figure 8d–f and Table S8 | null_draws.py, null_compare.py, null_figure.py | null_draws, null_by_network, null_summary, null_contrasts |
| Table S9 | size_mc.py, size_validate.py, size_statistics.py | size_mc, size_validation, size_crossings, size_curves, size_geometry, size_differences, size_reference |
| Appendix K | noise.py, audit_noise.py, noise_pairs.py | noise_exit, noise_summary, noise_pairs |
| Theorem 1.1 and Fig. 4 | one_sided.py, one_sided_figure.py | one_sided, one_sided_trace |
| Theorem 1.1 and local bounds | limit_checks.py | Pulse budgets, Jensen bounds, local mask counts, tree tensions and real targets on standard output |
| Table S8 | check_caps.py | Sensitivity to unresolved mass on standard output |
| Prop. 2.1 | degree_check.py | Exact interval examples, actuator rows and checks on remote.csv |
| Fig. 6 | graded_flow.py, graded_figure.py | graded_runs, graded_events, graded_trace, graded_audit |
| Fig. 7 and Prop. 3.4 | remote.py, remote_figure.py | remote |
| Appendix K | noise_gap.py | noise_gap, noise_gap_exit, noise_gap_summary |
| Table S10 | proof_check.py | Signed rational margins on standard output |
| Section I.5 | site_protocol.py | site_paths |
| Appendices F and G | function_axes.py, test_corner.py | three_axes, test_corner.log from the runner |
| Table S2 and Fig. S12 | mixed.py, verify.py | mixed, mixed_networks, mixed_summary, directions, rank_tests |

## Interpretation of the ensemble files

Every seed identifies the same graph and preparation across amplitudes and protocols. The 24 actions are the multiples of 15 degrees. Use the primary summaries for .60, .90 and 1.20, and merge their _extra tables for the other 22 amplitudes. Every row in ens_summary and ens_summary_extra represents one network at one amplitude. The event finder is numerical. The columns frozen and active contain the identified probabilities of hitting silent and active closed classes. Add unknown to frozen for the upper bound on freezing. A missing row in ens_frozen does not prove absence of frozen states when unknown is positive. The 128-row cap limits processed masks. The number discovered may exceed it. mean_S_known uses only identified recurrent contributions. The proportion of every reachable graph processed is not a probability weight.

Ensemble uncertainty intervals reflect censoring. The outer bootstrap bounds in ens_curve instead describe sampling variability as well. Each resample retains all amplitudes belonging to one network together. Training starts from the initial configuration for each level. Readout pulses probe existing frozen states. The all-angle radius may be below the training level in a finite angular menu. The weighted readout summaries for trained states exclude preparations initially silent at that amplitude. The 64-step history experiment uses fresh uniform sites or the original fixed site, with common directions across the two protocols and amplitudes.

Seed 566 and the 300-network ensemble are disjoint. The seed-566 diagrams identify vertices by one-based labels. In particular, edge index 33 has zero-based endpoints (12,17) and labels 13–18 in Fig. S13. State IDs in the transition graphs start at zero and belong to one menu and amplitude. Model parameters in the rewriting constructions vary with amplitude. The entire mixed-network amplitude sweep keeps mechanical parameters fixed.


## How to interpret the tables

* The number n counts mobile sites in the paired tests. The direct solver uses 3n variables and 2n switchable edges. The 288 rows in paired_checks.csv include three policies per realization. The tests below and above onset start from the same prepared state. In paired_scaling.csv each row uses 4,096 realizations of excess distances at fixed mechanics. The useful_sites.csv histogram starts at one effective site and uses 16,384 fresh draws per row. The large-size tests evaluate the reduced Green function expressions.
* In barrier_checks.csv the 40 systems have 512 or 729 states. The paired comparison clips thresholds to the allowed window. The 109 test intervals exclude equality cases. Equality preserves the current bond throughout the equilibrium protocol.
* In mixed.csv each row represents one policy applied to one pulse. Each network is relaxed once for its initial state. Several angles, amplitudes and policies reuse this state. The 54,000 rows represent 18,000 pulses on 300 networks. The rows in mixed_networks.csv aggregate over directions. The intervals in mixed_summary.csv use 10,000 bootstrap draws of networks in each design cell. The name nonspatial corresponds to Random in Table S2. The illustrative seed 566 is separate.
* The column alpha_ramp is the first entry threshold on the original equilibrium branch. The column initial_eligible counts strict violations at the endpoint of a step. S_load and S_release count the flips in the two stages. D counts candidate edges whose final and initial statuses differ. The mixed graph code stores twice the signed energy margin defined in Supplementary Appendix B.
* The mixed graph seed is 10000 b + 1000 j + s, with b = 0, 1 for N = 30, 64 and j = 0, 1, 2 for triangular, spatial and nonspatial. The replicate index s ranges from 0 to 49. The three priorities are largest, first and last. In mixed.csv vertex labels are one-based. The site0 index in paired_checks.csv is zero-based. Masks are hexadecimal strings containing NumPy packbits output in lexicographic candidate order. Read them as strings to preserve leading zeros.

To decode a mask named text with M candidates, use the following Python expression after importing NumPy as np.

    np.unpackbits(np.frombuffer(bytes.fromhex(text), dtype=np.uint8))[:M].astype(bool)

## Continuous motion and checks

In flow_ensemble.csv the variable S_on counts switches during loading and S_off counts switches after release. The 7,200 rows are paired with the primary grid of the equilibrium experiments. The latter use the largest violation. The different field compares final labeled graphs for the two protocols. Each direction starts at the same zero-load equilibrium for its graph. The illustrative angular sweep uses a separate graph with seed 566. The ordered-pulse experiment in flow_pairs.csv carries forward the exact settled state.

In flow_traces.csv locked=1 holds the original bonds fixed as positions evolve. Times at events are repeated for the incoming and outgoing branches so that jumps in speed and internal energy can be read directly. Independent DOP853 comparisons are in crosscheck.csv. The bracket refinement in flow.py is numerical and does not certify absence of all possible grazing contacts in untested models.

In paired_front_data, input.csv lists excess distances by zero-based site. Site 29 corresponds to site 30 in the article. events.csv gives all 118 switches, including their times, types, crossing derivatives and remaining bond counts. The file trajectory.csv is sampled every 0.01 for convenient inspection. The event times come from root localization and are more precise than the sampling grid. The controls.csv file describes the frozen step and independent_check.csv compares the two adaptive integrations with the spectral solution.

All seeds and distributions are specified in the scripts. The paired equilibrium tests, the continuous single-partner gain computations and the two-partner front experiment use distinct protocols. No calculation in the archive tests self-organized criticality.

## Spatial and functional experiments

The file three_map.csv covers 7,082 distinct directions, with one sample at each pole. Rows are not weighted by solid angle. The separate cube ensembles in three_cubic.csv use independent directions uniform on the sphere. Each network is regenerated from its seed. Each pulse restarts at equilibrium and the site labels use one-based indexing. In three_examples.csv, three_events.csv and three_checks.csv, cubic or cube refers to the same auxiliary cube with seed 566. The example directions are not added to the ensemble statistics. For the 30-node system the third anchor entry is 0.30 sin(i), in radians, for i = 1 through 30. It is assigned before relaxation. All event tests use the full Euclidean distance.

The two functional checks serve different purposes. In three_profiles.csv, orthonormal Fourier functions provide an isometric image of the three-coordinate trajectories. The distance check uses 300 equally spaced periodic sample points, excluding the endpoint. The file three_axes.csv instead uses 8, 16 or 32 independent partner axes and the exact coefficients in the constant-plus-cosines basis. The best and prescribed rows of each realization share the same marks. Each row compares two independent probes bracketing that rule's own predicted threshold. These are equilibrium tests. The general continuous-time extension is proved in Supplementary Appendix F.

## Repeated pulses on the illustrative seed 566

In a working copy, run `python code/repeat.py` followed by `python code/check_repeat.py`. Each command supports `KN_WORKERS`. The default uses four worker processes. Data files use the prefix `repeat_`.

Both scripts use the planar seed 566, source vertex 18, and four-unit rectangular pulses, each followed by full relaxation to the calculated zero-load equilibrium. The 24 equally spaced directions start at 0° and use 15° increments. Amplitudes are 0.60, 0.90 and 1.20. A separate 360-direction menu at 0.90 uses 1° increments. Each state is the labeled graph at rest. Its state index is local to the amplitude and menu, and the same bond mask may have different indices in different experiments. State 0 is always the original prepared graph. No re-preparation occurs within a history. The 28 units of explicit post-release motion are followed by a tail check and a solve for the exact relaxed endpoint. The endpoint solve retains the bond set.

| CSV suffix | Content |
|---|---|
| actions | One row per numerically resolved action, including switch counts for each phase, final differences, work, continuous and switching losses, residuals, and comparison of event times with halved search spacing. |
| edges | Directed edges of the enumerated transition graph. Count is the number of directional actions producing a given target at a given source. Self-loops are included. |
| states | Reachable graph masks, static equilibrium radius at vertex 18, strongly connected component labels, one-step probabilities, limiting probabilities and per-state switch statistics. The positive_time field determines whether a state can occur after at least one pulse. |
| classes | Closed communicating classes, hitting probabilities from state 0, stationary activity and energy balance conditional on class. The states field contains space-separated indices. |
| cdf | Exact finite-menu probability masses and cumulative masses for the static equilibrium radius at the start, after one pulse and in the limiting mixture, subject to numerical identification of the transition maps. |
| summary | Number of reachable states including the initial state, closed classes, mean hitting time in pulses to the first closed class, long-run ensemble averages, numerical errors and random seeds. |
| paths | One row per independently sampled history, including the first entry time into a closed class (0 if censored), distinct graph count including the initial state, and number of returns that change the graph. Self-loops do not count as returns. |
| blocks | Pulse blocks [lo,hi] inclusive. Switches, final differences and return rates are averaged over the block. The standard error of switches uses independent history averages. Distinct counts, radius quantiles and closed-class probabilities refer to the end of each block. The columns beginning with expected_ come from deterministic propagation of the finite transition matrix. |
| example | Complete first sampled history in each condition. |
| pair | Times and gaps for a two-pulse return on bond 13–18, reported separately from the random histories. |
| radii | Static and dynamic first-entry estimates on the initial state and the five frozen states at amplitude 0.90. |
| check | Adaptive no-missed-crossing checks by batches of at most 24 directions. Curvature bounds use the exact fixed-graph expansion evaluated in double precision. These checks do not enclose roundoff. |

The 1,024 independent histories of 4,096 pulses use NumPy default_rng with seed 566000 + 1000 round(100 amplitude) + menu_size. At each pulse, a vector of 1,024 independent uniform direction indices is drawn with replacement. The limiting probability law is the hitting-probability mixture of stationary laws on the closed classes of the numerically enumerated menu. Each class has a self-loop, so that it is aperiodic. A long individual trajectory can remain in just one such class, with an activity rate different from the ensemble mean. The results in this subsection concern the seed-566 example and the specified direction sets.

## Additional experiments and checks

Use the following commands in an expendable copy of the distribution to repeat individual analyses. All paths are relative to the project root.

- **Cost of recurrent switching.** Run `python code/one_sided.py` followed by `python code/one_sided_figure.py` to recompute the star experiment and Figure 4. The positive design uses all-positive leaf references. The alternating design places successive leaves on opposite sides of the center. The construction rounds a real target M up to an integer number of spokes. The column N counts those spokes, excluding the center. It corresponds to m in Figure 4. In one_sided.csv, h_min_over_p2 gives the finite-amplitude switching cost divided by the force bound squared. The column h_limit_over_p2 gives its small-amplitude limit. The fraction_of_upper column compares the finite-amplitude cost with the upper bound for this integer count. The separate one_sided_trace.csv records the 12-spoke alternating design for both directions at hold lengths 3 and 24. Event times appear twice to show the incoming and outgoing states. The column switches is cumulative and occupied counts the spokes present at the indicated instant.

  The CSV fields N, n, a and epsilon correspond to the article’s m, ν, α and ε. Times are in physical units t. Scaled time is s = νt. For center coordinate x and r negative leaf references, the recorded variable y = νx/ε + rα. The column velocity_over_p gives the signed physical center velocity divided by ε, the force magnitude in the simulation.

- **Active pulses and degree.** Run `python code/limit_checks.py` with the archived CSVs or after repeat.py, graded_flow.py and remote.py. It compares the sum of the change in unloaded energy and switching losses with the per-pulse bound on 28,752 actions. It checks Jensen’s inequality after removing idle pulses within each amplitude and direction menu, and on the event times of four graded-star reversals. It also checks exact interval errors, the tension inequality in four trees, and the uniform bound and the effect of rounding real count targets. These are finite checks of the estimates in the article.
- **Analytic bounds.** Run `python code/proof_check.py` and `python code/graded.py`. The latter checks rational inequalities at two endpoints of each indicated range of group sizes. Its large counts are analytic parameters. The script never builds networks of those sizes.
- **Recurrence.** Run `python code/reversal.py` for Figure 5, then `python code/stagger.py` and `python code/orthogonal.py`. The orthogonal table records representatives of label/axis permutation orbits. Its weight column gives the number of assignments represented.
- **Cohorts.** Use `python code/conditional.py` after the sweep. The same_n cohort tracks the 177 networks with at least one active menu direction at 0.60. The react_n cohort varies with the current amplitude. Run `python code/training_figure.py` to draw the first row of Figure 8.
- **Matched redraws.** After readout.py, run `python code/null_draws.py`, `python code/null_compare.py` and `python code/null_figure.py`. Each of 153 networks received 512 independent Bernoulli occupancy redraws before relaxation. A release-time screen can reject a draw before computing its full radius. The menu rows in null_contrasts give the differences in Table S8 on the probability scale. Multiply by 100 for percentage points. Run `python code/check_caps.py` after this comparison to recompute both endpoints from individual network weights and unresolved mass. The sensitivity bounds round outwards to one decimal place in percentage points.
- **Four sizes.** Run `python code/size_mc.py`, `python code/size_validate.py` and `python code/size_statistics.py` after the original sweep and atlas. Each of 15,000 rows stores 16 first-silence times. Zero means silent before any pulse and 1025 is the censoring code after pulse 1024. The bootstrap uses whole networks within design cells.

### Survival of a previously frozen graph

After ensemble.py, run the two commands below. They use one CPU thread each.

    python code/noise.py
    python code/audit_noise.py

The experiment starts at each unloaded equilibrium in data/ens_frozen.csv and reads its initial response classification from data/ens_summary.csv. One probe per training direction lasts 4 time units, followed by 28 units at zero force. Independent standard Brownian noise acts in all coordinates even during release. The physical covariance per unit time is twice the ratio column times the smallest switching cost in the network. Each mask, network seed, training amplitude and direction has an independent noise path. We reuse the same innovations at all four strengths and all three observation spacings. The root seed is 1926841.

The file data/noise_exit.csv reports each end mask, strength and observation spacing. The field first_steps lists the first sampled strict violation in order of direction, starting at zero degrees in 15-degree increments. Multiply the listed integers by 0.0125, including on the coarser grids. A dash indicates right censoring at time 32. The fields alive4, alive8 and alive32 count the directions still silent at the indicated time. The restricted mean is the average of first detected time capped at 32. The field min_grid_slack is a lower estimate of the deterministic distance to violation on the sampled time grid, using the entire scalar gain interval for each edge. It is used for computational screening only.

The file data/noise_summary.csv combines these rows using the resolved entry weights and equal weight per initial network. The trained subset restricts to networks with nonzero first response. Conditional figures are normalized by resolved frozen mass. The field joint32 is the mass of histories with a resolved freeze followed by survival of the noisy probe. The field joint32_plus_unknown assigns every unresolved history to success. This addition addresses truncation only. Sampling error and crossings missed between observations are separate. The field se_bound bounds the conditional Monte Carlo standard error of the survival proportion for the fixed input ensemble.

The audit replays the first listed mask in each size and family using direct matrix exponentials and a covariance square root in vertex coordinates. It compares all sampled exit times without edge screening against the main calculation in the eigenbasis. It also reports shifts in the conditional survival, restricted mean and joint mass under the final grid refinement.

Run python code/noise_pairs.py to compare the same resolved mask of the same network under two probe amplitudes. We condition on matching endpoints of two independent noiseless trainings, including preparations that were already silent. A shared mask receives the product of its two entry weights, normalized over all known matches. The file data/noise_pairs.csv reports the resulting comparison. Noise paths at different amplitudes are independent.


### Work and remote exchange

Run `python code/graded_flow.py` followed by `python code/graded_figure.py`. The six rows in graded_runs cover four alternating commands at n=10 and one reversal each at n=20 and n=40, with complete unloaded relaxation before each command. The first stroke at n=10 is checked using an independent calculation (graded_audit). The asymptotic proof uses estimates valid for larger n. The finite trajectories check the behavior in examples outside that proof range.

Run `python code/remote.py` then `python code/remote_figure.py`. The root is the only input. The trees have 4, 8, 16 and 32 terminal sites, with two switchable spokes per terminal. The backbone stiffness is twice the square of the backbone size. The dotted reference in panel c has arbitrary normalization. Run `python code/degree_check.py` after remote.py for an exact arithmetic check of the interval and row estimates and a comparison with the tree table. These checks supplement the mathematical proofs.

### Noise normalized by resting energy clearance

Run `python code/noise_gap.py` after the ensemble computation. It imports `noise.py` and `audit_noise.py`. It uses two workers unless the environment variable KN_WORKERS specifies otherwise. It reconstructs the same frozen outcomes and uses the identical Gaussian innovations as the fixed-switch-cost experiment. The noise intensity D now varies with the endpoint. Each endpoint-direction pair uses one random path across intensities.

- `noise_gap.csv` gives one row per outcome. limiting_edge uses zero-based indices. energy_clearance is the smallest quadratic energy increment on the resting branch that reaches a formation or rupture boundary. Each constrained minimizer is checked against the other thresholds. barrier_over_h divides energy_clearance by the minimum switching loss for the network.
- `noise_gap_exit.csv` stores first violation steps, as in noise_exit.csv, but ratio means D divided by energy_clearance. D is the physical intensity. Multiply every reported step by 0.0125, even on the coarser grids. A dash indicates no grid violation through time 32.
- `noise_gap_summary.csv` uses the same conditional and joint probabilities as noise_summary.csv. The clearance quantiles and mass below 0.01 times the switch loss are weighted by the resolved frozen-outcome probabilities. The flag direct_audit identifies six endpoints, one per size and geometry, where a physical-space replay without screening checks the sampled first violation times.
