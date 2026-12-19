# Kaleidoscopic networks

**The cost of repeated exchange under local pulses**  
Pilwon Kim · Department of Mathematical Sciences, UNIST

How much can one degree change a network? In this example, a pulse at 345° leaves every bond intact. At 346°, the same vertex loses and gains neighbors as a group of 22 splits into two groups of 11. Both final graphs have 37 bonds.

[![Two pulses applied to the same network. The first restores the original graph. The second replaces six bonds.](figures/turn.png)](figures/turn.pdf)

*Figure 1. The gold vertex receives the force. Solid green lines show new bonds and dashed orange lines show lost bonds.*

Can the next pulse do it again? A prepared network can spend stored energy on a first cascade. Repeated exchange needs a continuing supply of energy. The paper bounds the minimum switching cost compatible with a target mean count per pulse. Scalar stars approach this bound as the count increases, both with all-positive leaf references and with alternating signs. Reversing the command switches every spoke. Bounding the number of switchable neighbors at the driven site lowers the best possible power coefficient. On a binary tree a root pulse can still exchange every terminal pair. This archive includes the code, synthetic data and figures for the article and its Supplementary Material.

## Explore the experiment

- **Interactive simulation** — [Download the offline explorer](https://github.com/nonlinear-complex-lab/Kaleidoscopic_Networks_I/raw/refs/heads/main/KN_I_Explorer.html) and open the saved HTML file in a browser with JavaScript enabled. Choose **4.00**, compare **345°** with **346°**, then select **Lock all bonds for comparison**. No server or Python installation is needed.
- **[Movie 1](media/ESM_1.mov)** (42 s) follows the two planar trials and a 59-site chain in which 117 of 118 switches occur after release.
- **[Movie 2](media/ESM_2.mov)** (28 s) shows two three-dimensional trials that begin with the same two breaks and end in different graphs.

## Reproduce Figure 1

Clone this repository or download and extract its [source archive](https://github.com/nonlinear-complex-lab/Kaleidoscopic_Networks_I/archive/refs/heads/main.zip). Run the commands from the repository root. The tested environment uses Python 3.12 on Linux.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`.

The demo recomputes both pulses from the same starting graph and compares the final bond sets with [the angular scan](data/flow_angular.csv).

| Direction | Bonds lost | Bonds formed | Switches after release | Largest final component |
| ---: | ---: | ---: | ---: | ---: |
| 345° | 0 | 0 | 0 | 22 |
| 346° | 6 | 6 | 2 | 11 |

## Check the data or run the full analysis

| Task | Command |
| --- | --- |
| Check proof constants in rational arithmetic | `python code/proof_check.py` and `python code/graded.py` |
| Test the cost bounds on archived pulse histories and local masks | `python code/limit_checks.py` |
| Recompute uncertainty from the unresolved graph searches | `python code/check_caps.py` |
| Check the deposited experimental tables using only standard Python | `python verify_tables.py` |
| Regenerate the numerical experiments, figures and viewer | `python run_all.py` |
| Include optional movie rendering with FFmpeg | `python run_all.py --movie` |

The full computation is intensive and writes to a fresh `replication_*` directory. Use the [reproduction guide](REPRODUCING.md) for the figure-to-script map, solver checks, and file definitions.

## Find a result

Figures 1–8 and Table 1 are in the article. Figures S1–S13, Tables S1–S10 and Appendices A–K are in the Supplementary Material.

| Question | Figure or table | Data |
| --- | --- | --- |
| What does it cost to sustain a given mean count? | Theorem 1.1 and [Figure 4](figures/crossover.pdf) | [Both sign patterns](data/one_sided.csv) · [Traces](data/one_sided_trace.csv) · [Bounds](code/limit_checks.py) |
| Can a single actuator write and erase bonds? | [Figure S4](figures/commands.pdf) | [Command trials](data/rewrite.csv) · [Energy bound](data/sharp.csv) |
| Can all bonds change on every reversal? | [Figure 5](figures/reversal.pdf), Theorem 3.1 | [Reversals](data/reversal.csv) · [Successive groups](data/stagger.csv) · [Rational bounds](data/graded.csv) |
| How close to maximum power transfer? | [Figure 6](figures/graded_flow.pdf) | [Velocity](data/graded_trace.csv) · [Reversal times and work](data/graded_runs.csv) |
| Can remote bonds switch at bounded degree? | [Figure 7](figures/remote.pdf), Propositions 2.1 and 3.4 | [Trees](data/remote.csv) · [Degree check](code/degree_check.py) |
| Can one command write a full pattern? | Theorem C.7 | [Orthogonal inputs](data/orthogonal.csv) |
| Does a driven network revisit a graph? | [Figure S13](figures/pair.pdf) | [Transitions](data/repeat_edges.csv) · [Returning bond](data/repeat_pair.csv) |
| How often does switching stop? | [Figure 8](figures/training.pdf), Table 1 | [Amplitude sweep](data/ens_curve.csv) · [Fixed cohort](data/ens_conditional.csv) |
| Can an onset threshold identify the training amplitude? | Table S7 | [Readout statistics](data/ens_readout_stats.csv) · [Sensitivity](data/ens_sensitivity.csv) |
| Does the threshold stand out after matching? | [Figure 8d–f](figures/control.pdf), Table S8 | [Matched redraws](data/null_contrasts.csv) · [Sensitivity check](code/check_caps.py) |
| Does the freezing curve sharpen? | Table S9 | [First crossings](data/size_crossings.csv) · [Uncertainty](data/size_differences.csv) |
| How long does a frozen state survive noise? | Appendix K | [Switch cost](data/noise_summary.csv) · [Energy to threshold](data/noise_gap_summary.csv) · [Common masks](data/noise_pairs.csv) |

The sweep covers 300 networks at 25 amplitudes. Of the 7,500 searches, 7,220 reached every accessible graph. For the other 280, the reported bounds account for paths that reached the search limit. The [seed 566 example](data/repeat_summary.csv) is separate from this ensemble.

## Citation and provenance

Please cite the manuscript and identify the commit or release used. [CITATION.cff](CITATION.cff) provides the repository metadata. The numerical outputs come from the simulation scripts and seeded experiments. ChatGPT and Codex assisted with mathematical development, implementation, analysis, and writing, as described in the manuscript. Claude (Anthropic) assisted with manuscript and proof review.

The work received support from the BK21 Program (4299990414089) and the National Research Foundation of Korea (RS-2025-23524012).
