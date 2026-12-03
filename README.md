# SHIELDON — code and data

Code, data and raw results for the article *SHIELDON: Selecting countermeasures
through Hybrid Immune Evolution and Leader–follower Defense Optimization over
Network attack graphs*. Every table
and figure of the results section can be regenerated from this folder.

The repository contains:

- the attack graph compiler and the countermeasure catalog, built from public
  vulnerability and defensive knowledge (CISA KEV, NVD, EPSS, MITRE ATT&CK and
  D3FEND);
- the best-path and multi-path risk models, the MILP used as certified
  reference, AIS-GA+, AIS-GA+ front and every competing strategy;
- the experimental campaign (configuration, runner and analysis) with the raw
  record of every execution;
- the isolated container testbed and the outcomes of every deployment.

## Layout

```
agcm/                 models and algorithms
  scenario.py           zoned enterprise networks with KEV vulnerabilities per host role
  compile_graph.py      CVSS/EPSS -> AND/OR attack graph (step probabilities, Section 4.1)
  countermeasures.py    D3FEND catalog, per-tactic effectiveness/cost, per-zone deployment
  profiles.py           operational profiles (prerequisites and exclusions)
  evaluate.py           best-path risk R_BP (Equations 3-5)
  complexity.py         synthetic instances with tunable complexity
  synthetic_graph.py    graph and catalog generator used by complexity.py
  solvers/exact.py      MILP certified reference (HiGHS through SciPy, Section 4.3)
  solvers/heuristics.py Random, Greedy ROI, Greedy Incremental, Greedy+LS, GA, AIS, Hybrid AIS-GA
  solvers/hybrid_plus.py AIS-GA+ and AIS-GA+ front (Section 4.5, Algorithm 1)
  solvers/sim_objective.py strategies on the simulated multi-path risk, ILS, fronts
  simulation/montecarlo.py multi-path risk R_MP with common random numbers, detection-aware attacker
  knowledge/fetch.py    retrieval of the public data (snapshot already in data/)
campaign/             experimental campaign
  config.py             every experiment (E1-E18): instances, strategies, seeds, budgets
  run.py                parallel, resumable runner
  instances.py          instance specification -> problem
  analyze.py            tables and statistics (W/T/L, Wilcoxon + Holm, Friedman)
  reeval.py             re-scoring of the E10/E12 portfolios under other attackers
  results/full/         raw results (see below)
experiments/          figures and checks
  make_result_figures.py figures 4, 5, 6 and 9 of the article
  check_derivation.py   double counting of shared prerequisites in Equation 4
  segmentation_baseline.py segmentation-only baselines (Section 6.2)
  robustness_summary.py summary of E16-E18 (Sections 6.2-6.4)
  timing_front.py       wall-time measurement of the front strategies
  front_cohorts.py      Table 9 per budget level, for each front cohort and pooled
  effort_sweep.py       attacker-effort sweep (5-100% of the steps, Section 6.2)
  table5_ci.py          95% bootstrap intervals of the certified gaps (Table 5)
  check_derivation_ranking.py  effect of the double counting on portfolio rankings
  verify_paper_numbers.py      recomputes the headline numbers and compares them with the article
  validate_detection.py agreement of the vectorized and sequential detection simulators
testbed/              isolated container testbed (Section 6.5)
  lab*.json             topologies of 8, 11, 20 and 42 hosts
  compose.py            Docker Compose generator with isolation checks
  run_lab.py            scan -> plan -> deploy -> emulate pipeline
  hooks/                scan (Nmap), host profiles (nftables) and attack emulation
  cube_table.py         testbed results table
  runs_cube/            scans, AIS-GA+ plans, deployments and outcomes
tests/                unit and invariant tests
data/                 snapshot of the public knowledge (retrieved 22 October 2026)
```

## Installation

Python 3.10. The campaign was run with the pinned versions of `requirements.txt`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q          # 68 tests, about 2-3 minutes
```

The testbed additionally requires Docker (see the testbed section).

## Data

`data/cve_catalog.json` contains the 1,754 CVEs of the CISA KEV catalog with
their CVSS vectors (NVD CVE API 2.0) and EPSS scores (FIRST EPSS API).
`data/d3fend_mapping.json` maps ATT&CK techniques to D3FEND defensive
techniques. Both were retrieved on 22 October 2026. Since these sources change
over time, the experiments use this snapshot; `python -m agcm.knowledge.fetch`
retrieves a fresh copy, which may lead to slightly different instances.

## Raw results

| File | Content |
|---|---|
| `campaign/results/full/tasks_shard0.jsonl` | one line per execution of E1-E15 (22,860 executions): instance, strategy, seed, portfolio, objective, time |
| `campaign/results/full/robustness/tasks_shard0.jsonl` | executions of E16-E18 |
| `campaign/results/full/reeval_e10.jsonl`, `reeval_e12.jsonl` | E10 and E12 portfolios re-scored under the perturbed, bounded and detection-aware attackers |
| `campaign/results/full/segmentation_baseline.jsonl` | segmentation-only baselines on the E10 instances |
| `campaign/results/full/derivation_check.json` | double-counting check of Equation 4 |
| `campaign/results/full/timing_front.jsonl` | wall-time of the front strategies |
| `campaign/results/full/front_cohorts.json` | Table 9 per cohort (n_c = 10 and n_c = 1) and pooled |
| `campaign/results/full/effort_sweep.jsonl`, `effort_sweep_summary.json` | E10 portfolios re-scored at 5-100% attacker effort |
| `campaign/results/full/table5_ci.json` | Table 5 gaps with 95% bootstrap intervals |
| `campaign/results/full/derivation_ranking.json` | rankings with and without double counting |
| `campaign/results/full/report.json`, `tables.tex` | output of `campaign.analyze` |
| `campaign/results/full/testbed_table.txt` | output of `testbed.cube_table` |
| `testbed/runs_cube/<topology>/` | scan, AIS-GA+ plans, deployments and outcomes per attacker profile |

## From the article to the code

| Article | Experiment | Command |
|---|---|---|
| Table 5 (certified gap), synthetic instances | E1 | `campaign.analyze` |
| Table 5, scaled instances | E3 | `campaign.analyze` |
| Table 5, real-data network-wide | E4 | `campaign.analyze` |
| Figure 4 (gap vs complexity) | E1 | `experiments.make_result_figures` |
| Per-zone instances (7.58% gap) | E9 | `campaign.analyze` |
| Sensitivity to the modeled parameters | E6 | `campaign.analyze` |
| Convergence | E7 | `campaign.analyze` |
| Table 6 (ablation) | E2 | `campaign.analyze` |
| Correlation of R_BP and R_MP (Spearman 0.93) | E5 | `campaign.analyze` |
| Simulated compromise on complex instances (49.4%) | E8 | `campaign.analyze` |
| Table 7 and Figure 5 (multi-path vs best-path) | E10 | `campaign.analyze`, `experiments.make_result_figures` |
| Perturbed, bounded and nominal-detector attackers | E10 re-scored | `campaign.reeval` |
| Two-fidelity variant | E11 | `campaign.analyze` |
| Alternative probability models | E16 | `experiments.robustness_summary` |
| Segmentation-only baselines | E10 instances | `experiments.segmentation_baseline` |
| Figure 6 and Tables 8-9 (risk-cost front) | E12, E13, E14 | `campaign.analyze`, `experiments.make_result_figures` |
| Front times | E12 | `experiments.timing_front` |
| Warm-started ILS front | E17 (E14 instances) | `experiments.robustness_summary` |
| Table 10 (strength of the detector) | E15 | `campaign.analyze` |
| Detection without attenuation | E18 | `experiments.robustness_summary` |
| Double counting in Equation 4 | - | `experiments.check_derivation`, `experiments.check_derivation_ranking` |
| Attacker-effort sweep | E10 re-scored | `experiments.effort_sweep` |
| Table 5 confidence intervals | E1, E3, E4 | `experiments.table5_ci` |
| Table 9 per cohort | E12, E14 | `experiments.front_cohorts` |
| Check of the headline numbers | all | `experiments.verify_paper_numbers` |
| Table 11 and Figure 9 (testbed) | testbed | `testbed.cube_table`, `experiments.make_result_figures` |

Table and figure numbers refer to the submitted version of the article.

## Regenerating the results from the raw data

These commands only read the included results; they take minutes.

```bash
python -m campaign.analyze --profile full            # tables and statistics -> campaign/results/full/
python -m experiments.make_result_figures            # result figures -> figures/
python -m experiments.robustness_summary             # E16-E18
python -m experiments.segmentation_baseline --summary
python -m testbed.cube_table --runs testbed/runs_cube
```

## Re-running the experiments

Note: the instance identifier does not include the detector scale kappa, so the
three kappa values of E15 share identifiers. E15 must be run in a single
invocation; resuming it partially would skip tasks. The analysis scripts group
E15 by the kappa stored in each record.

Each execution is deterministic given its seed. Development used seeds 0-19;
every reported result uses seeds from 100 onwards, which were never used
during design. The runner skips executions already present in the output
directory, so it can be interrupted and resumed.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
python -m campaign.run --profile full --only E1 --workers 31 --out runs/new    # one experiment
python -m campaign.run --profile full --only E16 E17 E18 --workers 31 --out runs/robustness
python -m campaign.reeval --help                                               # re-scoring of E10/E12
python -m experiments.segmentation_baseline --workers 31
python -m experiments.check_derivation
python -m campaign.run --profile smoke                                         # quick check of the pipeline
```

The full campaign ran over several weeks on a 32-thread Intel Xeon Gold 6326 with
31 workers; the multi-path experiments (E10-E18) account for most of it.

## Testbed

The testbed deploys the selected defenses on real services and measures the
hosts that an emulated attacker compromises. Exploitation is emulated: the
attacker checks with Nmap that the vulnerable service is reachable through the
router and then succeeds with the probability of its profile. No exploit code
is executed.

**Safety.** The hosts run software with known exploited vulnerabilities.
`testbed/compose.py` refuses to generate a lab that is not isolated (internal
networks only, no published ports, no host network, no privileged containers),
and `testbed/run_lab.py --check` verifies this before anything starts. Run it
only on a machine you are responsible for, and record the approval in
`testbed/lab_config.json` (`approved_by`, `approval_date`); the preflight
refuses to run without it.

```bash
python -m testbed.run_lab --check --lab testbed/lab_xlarge.json        # preflight only
for atk in aggressive standard stealthy; do
  LAB_ATTACKER=$atk python -m testbed.run_lab --lab testbed/lab_xlarge.json --runs testbed/runs_new/xlarge
done
python -m testbed.cube_table --runs testbed/runs_new
```

Each deployment brings up a fresh lab and tears it down afterwards. The
42-host topology starts about 84 containers per run.

## Citation

```
[to be completed upon publication]
```

## License

[to be completed by the authors]
