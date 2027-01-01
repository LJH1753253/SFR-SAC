# Per-deployment result coverage and consistency

Scope: R1 draft 2 (2026-12-31), using the table numbers in the clean PDFs.
“Covered” means that the repository working tree contains the per-deployment
evaluation summaries. It does not imply that the new files have been pushed.
All CSV paths below are relative to `results/paper/`.

## Mapping to reported results

| Location | Reported settings | Deployments per setting | CSV in `per_seed/` | Coverage |
|---|---|---:|---|---|
| Fig. 3 and Table II | Main comparison: 25 method/scale settings; at N=70 the table also includes 2 CPO and 4 confirmation settings | 5 | `main_study_per_seed.csv`, `cpo_per_seed.csv`, `confirmation_per_seed.csv` | Covered |
| Table III | Failure components and power: 5 main settings and confirmation-stream MB-greedy | 5 | `main_study_per_seed.csv`, `confirmation_per_seed.csv` | Covered |
| Table IV(a) | Fair Critics learner comparison: 4 settings | 5 | `fair_critics_per_seed.csv` | Previously released container rerun |
| Table IV(b) | Actor/critic factorial and SAC-Lagrangian: 5 settings | 5 | `confirmation_per_seed.csv` | Covered |
| Table IV(c) | Architecture-matched fixed penalty: 5 settings | 3 | `fair_critics_per_seed.csv` | Previously released container rerun; not the confirmation-stream penalty comparison |
| Table V | Per-slot optimization: 4 settings, 30 episodes per deployment | 5 | `per_slot_per_seed.csv` | Previously released container rerun |
| Table VI | Hinge and linear penalties: 6 settings | 3 | `penalty_form_per_seed.csv` | Covered |
| Table VII | Per-device summary metrics: 4 main and 2 confirmation settings | 5 | `main_study_per_seed.csv`, `confirmation_per_seed.csv` | Covered at deployment-summary level |
| Table VIII | Budget sensitivity: 5 settings | 5 | `main_study_per_seed.csv` | Previously released |
| Table S-III | SFR-SAC and CPO across scales: 5 SFR-SAC and 10 CPO settings | 5 | `main_study_per_seed.csv`, `cpo_per_seed.csv` | Covered |
| Table S-IV | SFR-SAC confirmation reference and 6 paired comparators | 5 | `confirmation_per_seed.csv`, `paired_comparisons.csv` | Covered; the latter is a derived paired summary |
| Table S-V | Nominal and model-mismatch controls: 18 settings | 3 | `mismatch_per_seed.csv` | Covered |
| Table S-VI | Background load, dual granularity, fixed penalty: 10 settings | 5 | `main_study_per_seed.csv` | Previously released |
| Table S-VII | Immediate and discounted reward horizons: 6 settings | 3 | `horizon_per_seed.csv` | Covered |
| Table S-VIII | AP association: 7 settings | 3 | `ap_per_seed.csv` | Covered |
| Table S-IX | Actor timing: 7 policy/size/weight combinations | Not a deployment sweep | [`tables/latency.csv`](tables/latency.csv) | Benchmark percentiles only |
| Table S-X | Window fraction sensitivity: 9 settings | 5 | `main_study_per_seed.csv` | Previously released |

Table I and Tables S-I/S-II list environment settings, learning configuration,
and baseline settings, not deployment results. The existing N=65 and N=70
diagnostic exports are unchanged.

## Files added and provenance

| File in `per_seed/` | Rows | Settings | Pairs per setting | Frozen source | Validator |
|---|---:|---:|---:|---|---|
| [`cpo_per_seed.csv`](per_seed/cpo_per_seed.csv) | 50 | 10 | 5 | Revision | Pass |
| [`confirmation_per_seed.csv`](per_seed/confirmation_per_seed.csv) | 60 | 12 | 5 | Evidence5 confirmation | Pass |
| [`penalty_form_per_seed.csv`](per_seed/penalty_form_per_seed.csv) | 18 | 6 | 3 | Revision | Pass |
| [`mismatch_per_seed.csv`](per_seed/mismatch_per_seed.csv) | 54 | 18 | 3 | Revision | Pass |
| [`horizon_per_seed.csv`](per_seed/horizon_per_seed.csv) | 18 | 6 | 3 | Revision | Pass |
| [`ap_per_seed.csv`](per_seed/ap_per_seed.csv) | 21 | 7 | 3 | Revision | Pass |

Revision: `revision_remaining_results_20261108.tar.gz`, under
`outputs/revision_remaining_20261107/manifest.json` and `test/<id>/`, source
`36c1289d0f1a5bba14e49f93f8713ae2128dec4dc3b66c587520145c9eab5777`, revision
`7e9709f3b0c2743d088af104f4fde80d2a7110c84c25ae2f81b89b2a5efeb03a`, protocol
`25c98d2abc8b0e88`. This is not the older local Fair Critics or Per-slot archive.

Evidence5: `evidence5_results.tar.gz`, under `evidence5/manifest.json`, `raw.csv`
and `test/<id>/`, source
`e942cebacf7dd4896d0a5b5647a47fb9c8246d7982c2fe21d72ba58b2f01d7d3`, add-on
`fc298c24ffdd4f1d86888a10551cdcaf43338e29ab05ecf97d14b108d9fe8d43`.
The export includes four factorial arms, four rule arms, Local-first,
SAC-Lagrangian, and the two reported split-actor penalty comparators
(`beta=2.75,3`). It excludes the four unreported confirmation penalty settings.

## Confirmation coverage: complete archive versus reported scope

The setting key is `(experiment, variant, agent, N, eta, d, b0, beta)`;
numeric spellings such as `3` and `3.0` are equivalent. All rows below have
`N=70`, `eta=0.30`, `d=0.10`, `b0=0.05`. `beta` is in the variant name for
the penalty arms and is unset in the archive case for the other arms.
`E5` is the frozen Evidence5 archive named above; its member for each test ID
is `evidence5/test/<test_id>/test_summary.json`. `C` means
`per_seed/confirmation_per_seed.csv` in the local working tree. For each
setting the manifest, `raw.csv`, held-out summaries and public aggregate
agree on the setting. Train seeds 0–4 pair with layouts 1000–1004 and test
seeds 3907000–3907004. All 80 original parent and test IDs are recorded.

| Experiment | Variant | Agent | Split | Expected seeds | Archive deployments | CSV deployments | Archive | Exported file | Task IDs complete | Duplicate in another per-deployment CSV | Finding |
|---|---|---|---|---:|---:|---:|---|---|---|---|---|
| actor_matched_penalty | beta2.5 | penalty_sac | confirmation | 5 | 5 | 0 | E5 | — | 5/5 | No | Archive only; not the beta=2.5 arm in Table IV(c) |
| actor_matched_penalty | beta2.75 | penalty_sac | confirmation | 5 | 5 | 5 | E5 | C | 5/5 | No | Reported in Table S-IV |
| actor_matched_penalty | beta3 | penalty_sac | confirmation | 5 | 5 | 5 | E5 | C | 5/5 | No | Reported in Table S-IV |
| actor_matched_penalty | beta3.25 | penalty_sac | confirmation | 5 | 5 | 0 | E5 | — | 5/5 | No | Archive only; not reported in the draft |
| actor_matched_penalty | beta4 | penalty_sac | confirmation | 5 | 5 | 0 | E5 | — | 5/5 | No | Archive only; not reported in the draft |
| actor_matched_penalty | beta5 | penalty_sac | confirmation | 5 | 5 | 0 | E5 | — | 5/5 | No | Archive only; not main-stream Penalty SAC beta=5 |
| fair_reference | local_first | local_first | confirmation | 5 | 5 | 5 | E5 | C | 5/5 | No | Reported in Table II |
| fair_reference | sac_lagrangian | safe | confirmation | 5 | 5 | 5 | E5 | C | 5/5 | No | Reported in Table IV(b) |
| fair_rules | constant_budget | const_ratio | confirmation | 5 | 5 | 5 | E5 | C | 5/5 | No | Reported in Tables II, VII and S-IV |
| fair_rules | constant_matched_mixture | const_ratio | confirmation | 5 | 5 | 5 | E5 | C | 5/5 | No | Reported in Table S-IV |
| fair_rules | mb_greedy_budget | mb_greedy | confirmation | 5 | 5 | 5 | E5 | C | 5/5 | No | Reported in Tables II, III, VII and S-IV |
| fair_rules | mb_greedy_matched_mixture | mb_greedy | confirmation | 5 | 5 | 5 | E5 | C | 5/5 | No | Reported in Tables II and S-IV |
| mechanism | shared_mlp | safe | confirmation | 5 | 5 | 5 | E5 | C | 5/5 | No | Reported in Table IV(b) |
| mechanism | shared_structured | safe | confirmation | 5 | 5 | 5 | E5 | C | 5/5 | No | Reported in Table IV(b) |
| mechanism | split_mlp | safe | confirmation | 5 | 5 | 5 | E5 | C | 5/5 | No | Reported in Table IV(b) |
| mechanism | split_structured | safe | confirmation | 5 | 5 | 5 | E5 | C | 5/5 | No | Reported in Table IV(b); reference in S-IV |

The complete archive has 80 distinct evaluations. None of their test IDs
appears in another repository deployment CSV. The four excluded groups are
present in `evidence5/raw.csv` and the original test summaries, and have
aggregate entries in `evidence5_summary.csv` and `paired_comparisons.csv`.
Those aggregate entries are not alternate per-deployment exports. The draft's
matched-penalty comparison (Table S-IV and the corresponding text) reports
only beta=2.75 and 3. Table IV(c) uses the separate three-deployment Fair
Critics study, including its own beta=2.5 arm. Main-study beta=5 uses the
fixed-test stream and its own tasks. No rows are missing from the 12 reported
confirmation settings, so the 20 archive-only observations were not added.

For provenance, the archive-only test IDs in train-seed order are:

| Variant | Test IDs for train seeds 0–4 |
|---|---|
| beta2.5 | `c4d0275147971d77`, `377dfc1f83cf8cde`, `b084dd1131cdf615`, `011f0f761599a1fc`, `42a1ce7c46aeddd9` |
| beta3.25 | `dc20a84115329ece`, `5b57c3f9c804d52f`, `f9ff1e6f52ea7f6f`, `ceed951dfe894085`, `7a49321967ce001c` |
| beta4 | `dbabd16a181523c6`, `65bf2d216cd55187`, `5e2a97775112ebbd`, `61be1220ae13ce6d`, `5d4c1ab941f4669d` |
| beta5 | `3ec4248f9f6ea878`, `f19b2fd4832f1659`, `93a091d1f4f7a295`, `a0b480d97a36a106`, `95759cf1a0210cd9` |

Archive SHA-256 values are recorded in [`data_sources.json`](data_sources.json).
The per-deployment files retain configuration and summary hashes, train and
test task IDs, evaluation resource and RNG seed. Non-learning rows use the
protocol's paired seed and parent ID, not a claim of neural training. The two
archives and RNG streams were kept separate.

## Validation and limits

- Counts: 221 rows in 59 settings. The 221 rows represent 206 distinct
  evaluation IDs; overlapping controls retain the same IDs and source hashes.
  Six of those IDs also occur in the existing Fair Critics file. Each setting
  has exactly the expected layout/training seed pairs; there are no duplicates
  within a file or missing cost, energy or BFSR values.
- Read-only regeneration (`--check`) matched all six exports. The SHA-256 of
  each CSV and both original archives remained unchanged before and after it.
- The validator reproduces the source-table means and sample SDs at their
  published precision, as well as the paired comparisons covered by the
  revision and confirmation exports. The revision interval checks use the
  original report's tabulated critical t values. Tested discount, penalty,
  AP and mismatch parameters agree with the archived settings.
- Direct comparison with the draft table source checked 794 mean/SD cells:
  793 agree at printed precision. Table S-V, cycles-per-bit +20%, SFR-SAC with
  true constants, prints device P95 as 22.4%. Train seeds 0, 1 and 2 record
  22.82741110328165%, 23.50946068430945% and 21.018832204741976%,
  respectively. Their mean is 22.45190133077769% with sample SD
  1.2870754631110901 percentage points (`ddof=1`). The canonical CSV and
  its repository LaTeX export display `22.45 +/- 1.29`. The archived table
  builder reads the already rounded CSV and formats device P95 again to
  one decimal; Python formatting of `22.45` as `:.1f` reproduces `22.4`.
  Formatting the full-precision mean directly yields `22.5 +/- 1.3`.
  Recommendation: round once from the full-precision statistics, or retain
  two decimals. No value in the draft or source data was changed.
- No deployment summaries are missing for the mapped deployment experiments.
  Table S-IX is a CPU microbenchmark, not a deployment sweep. Its archive
  contains the benchmark summary for task `5207b2a9bf9400cb` but no individual
  timing samples. The public table contains the archived percentiles to three
  decimal places. No per-deployment observations were inferred from them.
- The export level is one summary per deployment, not every slot or device
  trace. Within a summary, unavailable or inapplicable metrics are not
  imputed. No experiment, training, or evaluation was run for this export.

## Data-availability wording (after publication)

Per-deployment evaluation summaries are provided as CSV files under
`results/paper/per_seed/` for the main comparison and sensitivity analyses,
Fair Critics, per-slot optimization, CPO, confirmation-stream comparisons,
penalty form, model mismatch, reward horizon, and AP association. The files
retain deployment seeds and, where recorded, evaluation seeds and task IDs.
The actor-timing microbenchmark is available as summary percentiles in
`results/paper/tables/latency.csv`; it is not a deployment sweep. The data
sources and protocols are indexed in `PROVENANCE.md` and `data_sources.json`.
