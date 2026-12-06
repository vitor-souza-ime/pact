# PACT — Predictive Adaptive Corridor Tracking

Research implementation accompanying the manuscript *PACT: A Predictive Interval-Based Safety Supervisor for Autonomous Vehicles under Temporal Perception Degradation*.

PACT is a discrete-time longitudinal safety supervisor for autonomous vehicles operating with time-degraded perception in conjunction with a lane-following controller. It combines recursive set-membership estimation, longitudinal and lateral stopping margins, a robust one-step predecessor, soft barrier contraction, acceleration-release smoothing and a finite post-stop reserve.

## Requirements and installation

The experimental protocol uses Python 3.11 and MetaDrive 0.4.3. NumPy and Matplotlib are used for computation and analysis. Install dependencies in the Python environment intended for the experiments:

```bash
git clone https://github.com/vitor-souza-ime/pact.git
cd pact
python -m pip install -r requirements-metadrive.txt
```

For local synthetic tests without the MetaDrive simulator, install `requirements.txt` instead. A virtual environment is optional. The experiment runner does not install or modify dependencies.

## Quick start

Run from the repository root.

| Task | Python command | Windows shortcut |
| --- | --- | --- |
| Unit and regression tests | `python -m unittest discover -s tests -v` | — |
| Synthetic stress validation | `python pilot.py --stress --seeds 10 --seed 1600 --out results/local/stress` | `run_pilot.bat` (also runs tests and analysis) |
| Calibration and preflight | `python run_experiments.py --preflight-only` | `run_preflight.bat` |
| Two-seed simulator smoke check | `python run_experiments.py --smoke` | `run_metadrive.bat` |
| Full experimental protocol | `python run_experiments.py` | `run_full.bat` |
| Recompute combined paper analysis | `python paper_analysis.py --out results/paper --seeds 30` | — |

The full runner automatically calibrates the actuator, checks both road geometries and executes the experiment matrix. It stores completed episodes atomically as compressed CSV and JSON reports with SHA-256 checksums. Restart the same command to resume verified completed cases. Keep the code, calibration, Python executable and dependency versions unchanged during a run. Do not remove adverse outcomes. If a subprocess fails, consult `results/run.log` and `PACT_diagnostics.zip`.

The smoke check and local synthetic tests are infrastructure and regression evidence, not part of the final MetaDrive dataset.

## Method

At each decision step, PACT propagates conservative intervals for obstacle clearance and lateral offset using odometry and bounded uncertainty growth. Fresh observations are intersected with the propagated intervals. The supervisor computes stopping feasibility margins and searches for an admissible next speed using a monotone one-step feasibility predicate (22 bisection iterations when needed). When compatible with hard feasibility, a soft contraction floor and acceleration-release limit reduce abrupt interventions. A finite post-stop reserve accounts for a target that may continue approaching. When the model does not admit a feasible successor or the current state is infeasible, the governor requests maximum model braking; the actuator adapter maps the request to simulator commands.

The default model uses a 0.1 s decision interval, 2.5 m/s² assumed braking, 0.2 s reaction allowance, 0.6 m/s bounded target approach speed and a 3 s post-stop reserve. See `baseline.py` and `pact.py` for the complete definitions. The assumed braking parameter is not a certified physical braking bound.

## Experimental design

| Component | Configuration |
| --- | --- |
| Main matrix | 9 methods × 8 scenarios × 2 road geometries × 30 seeds = 4,320 episodes |
| Additional speed sweep | 2 methods × 4 scenarios × 2 geometries × 30 seeds × 3 speed caps = 1,440 episodes |
| Total | 5,760 episodes |
| Main speed cap | 4 m/s |
| Additional speed caps | 2.5, 3.0 and 3.5 m/s |
| Seeds | 3200–3229 |
| Horizon | 600 decisions, 60 s maximum per episode |
| Geometries | Straight and curved roads |

The 4 m/s sweep observations are reused from the main matrix rather than counted as new episodes.

Methods: `hold`, `fixed_timeout`, `immediate_stop`, `cbf`, `cbf_dwell`, `cbf_smooth`, `pact_no_dwell`, `pact_latest`, and `pact`. The last two PACT variants isolate the removal of post-stop reserve or recursive memory respectively (`pact_no_dwell` and `pact_latest`). CBF variants are implementation-defined reference policies sharing the predecessor formulation, not faithful reproductions of independent published controllers.

| Scenario | Perception degradation / target behavior |
| --- | --- |
| `nominal` | No fault |
| `lane_dropout` | Lane updates withheld from 4 to 8 s |
| `range_freeze` | Clearance updates withheld from 5 to 9 s |
| `combined` | Both preceding faults |
| `long_dropout` | Both channels withheld from 3 to 13 s |
| `repeated` | Combined faults repeated every 10 s |
| `dynamic` | Combined faults; scripted approach at 0.4 m/s from 5 to 13 s |
| `closing_target` | Long dropout; scripted approach at 0.5 m/s from 10 to 26 s |

The additional speed sweep uses nominal, combined, repeated and closing-target scenarios. Methods receive paired seeds and noise realizations. Equal speed caps do not imply equal realized progress.

## Experimental results

Main matrix, 480 episodes per method, compared with CBF-smooth:

| Metric | CBF-smooth | PACT |
| --- | ---: | ---: |
| Observed collisions | 13/480 | 0/480 |
| Moving-step jerk RMS (m/s³) | 18.221 | 4.444 |
| Full-episode jerk RMS (m/s³) | 10.868 | 4.327 |
| Mean final progress (m) | 29.811 | 29.584 |
| Mean progress at 15 s (m) | 26.345 | 24.661 |
| Mean episode p95 decision latency (µs) | 169.635 | 120.707 |
| Moving steps without a robust admissible successor | 1,897 | 358 |

These are descriptive simulation measurements. PACT reduces moving-step jerk by approximately 75.6% with a 0.76% reduction in mean final progress and a larger reduction in 15 s progress. Across the main matrix and additional speed sweep, PACT had 0 observed collisions in 1,200 distinct episodes, versus 47 in 1,200 for CBF-smooth. Zero observed collisions does not establish zero collision risk. Latency is specific to the experimental execution environment.

## Data and reproducibility

The full MetaDrive results archive is linked in [results_link.txt](results_link.txt), including calibration, preflight reports, per-episode traces, configurations, and summary outputs. Download and extract the archive so that the `results/` directory is located at the repository root. The large archive is hosted separately rather than committed to Git.

[Download experimental results (Google Drive)](https://drive.google.com/file/d/1ymgA3Z5XPNEE7wOWR-P5Z2ihhxkJaTPk/view?usp=sharing)

Key generated outputs:

- `results/calibration/` and `results/preflight_*/`: calibration and preflight evidence.
- `results/paper/main_straight/`, `main_curve/` and `sweep_*/`: batch configurations, episode summaries and compressed per-case records under `cases/`.
- `results/paper/main_episodes.csv`, `main_summary.csv`, `geometry_scenario_summary.csv`: main matrix and summaries.
- `results/paper/paired_main.csv`: paired differences and descriptive 95% bootstrap intervals (10,000 resamples of 30 seed clusters).
- `results/paper/speed_sweep_episodes.csv`, `speed_sweep_summary.csv`, `operating_points.pdf`: operating-point analysis.
- Selected simulator captures and per-batch figures are generated during the protocol.

The `validation/` directory contains separate local validation logs and consolidated synthetic metrics, including 55 unit/regression tests, bicycle-model checks, test-double experiments and synthetic stress/endurance studies.

## Repository structure

| File or directory | Purpose |
| --- | --- |
| `pact.py` | Persistent interval estimator and predictive governor |
| `baseline.py` | Shared model parameters and reference policies |
| `actuator.py` | Actuator command adaptation and calibration utilities |
| `lateral.py`, `route.py` | Lateral control and route geometry |
| `metadrive_pilot.py` | Simulator integration, fault injection and per-case logging |
| `run_experiments.py` | Calibration, preflight, full matrix and resume orchestration |
| `pilot.py`, `robustness.py`, `run_endurance.py` | Local synthetic validation |
| `analyze.py`, `analyze_metadrive.py`, `paper_analysis.py` | Statistical aggregation and analysis |
| `plots.py`, `metadrive_plots.py` | Visualization utilities |
| `verify_*.py` | Adapter, benchmark and lateral verification |
| `tests/` | Automated regression tests |
| `validation/` | Local validation records |
| `requirements*.txt`, `run_*.bat` | Dependencies and Windows entry points |
| `results_link.txt` | External full experimental archive |

## Limitations and intended use

PACT is a research prototype for controlled simulation, not a certified vehicle safety system. The perception model uses idealized simulator geometry with injected faults and bounded uncertainty rather than validated real-world detector performance. Obstacles follow scripted trajectories. The formal one-step properties depend on model assumptions and feasibility; infeasible successors were observed even in collision-free PACT episodes. The finite post-stop reserve is not an indefinite safety guarantee. The implementation is not intended for deployment on public roads or safety-critical vehicles.

## Citation

When referring to this implementation, cite the manuscript when bibliographic details become available and include the repository URL and the Git commit identifier used in your experiments. The manuscript is a research work; no journal acceptance, DOI or publication date is asserted here.

Repository: https://github.com/vitor-souza-ime/pact

## License

The PACT source code is distributed under the MIT License. See the [LICENSE](LICENSE) file for details. Third-party dependencies remain subject to their respective licenses. This software license does not establish licensing terms for the separately hosted experimental dataset.
