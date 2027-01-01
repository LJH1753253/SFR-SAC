# Paper Results Provenance

## Canonical Sources

| Result family | Canonical source | Replication | Source identity |
|---|---|---:|---|
| Main scale comparison and final ablations | `results/final/` | 5 paired seeds | Confirmed final-study exports |
| Fair Critics | `results/revision_20261108/container_20261109/` | 5 pairs for learner comparison; 3 for fixed-penalty rows | Main digest `36c1289d...`; revision digest `7e9709f3...`; protocol `25c98d2abc8b0e88` |
| Per-slot optimization | `results/revision_20261108/container_20261109/` | 5 pairs; 20 tests | Same source and revision identity as Fair Critics |
| Other revision controls | `results/revision_20261108/tables/` | As recorded in each table | Revision provenance in `data/provenance.json` |

## Supplementary Per-Seed Statistics

The eleven files in the [coverage inventory](R2_4_DATA_AUDIT.md#public-data-inventory)
include the main study, the canonical container comparisons, the reported
revision and confirmation controls, and two checkpoint-linked diagnostics.
The N=65 diagnostic repeats the main metrics to retain checkpoint identity;
the N=70 diagnostic uses the same frozen policies but measures offloading
decisions, not another training replicate. The paired-comparisons file is a
derived summary, and the independent latency table contains only benchmark
percentiles, not per-deployment or individual timing records.

[main_study_per_seed.csv](per_seed/main_study_per_seed.csv) contains 245
per-deployment records for 49 settings, with five paired training and layout
seeds per setting. It covers the five-method, five-scale main comparison and
the budget, window fraction, background load, fixed penalty, and dual-update
studies. The records are held-out evaluation summaries, not slot-level logs.

The export selects `split=fill` from `evidence5/raw.csv` in the frozen
`evidence5_results.tar.gz` archive (raw CSV SHA-256:
`f4e55adc19179a434cb01225cc120f09086992b45ee75955b862fae8639c25d8`).
Training and evaluation task IDs, evaluation origin, and test RNG seeds come
from the archived manifest. The fixed test stream is `2900000 + 100*N + seed`,
with 100 episodes of 200 slots per evaluation. The 245 rows correspond to
220 unique evaluation task IDs: some sweep reference settings reuse an
evaluation from the main comparison. Do not count those rows as independent
replicates. Separate confirmation-stream experiments are not included.
Recorded metrics retain their original precision; blanks remain blank.
Means and sample standard deviations reproduce the corresponding rows of
[`summary/evidence5_summary.csv`](summary/evidence5_summary.csv). No training or
evaluation was rerun for this export.

The tables [near_zero_offloading_N70.csv](per_seed/near_zero_offloading_N70.csv)
and [main_N65_SFR_per_seed.csv](per_seed/main_N65_SFR_per_seed.csv) provide
additional statistics for the original frozen `split_exact` main experiment,
not new training runs. Each uses five paired training and layout seeds, with
100 evaluation episodes of 200 slots per deployment. The original source
digest is `e942cebacf7dd4896d0a5b5647a47fb9c8246d7982c2fe21d72ba58b2f01d7d3`.
Each row records the training task ID, held-out test ID, test random seed,
checkpoint configuration fingerprint, and SHA-256 of the archived `model.pt`;
the task ID and checkpoint configuration fingerprint are distinct identifiers.

The N=70 table records a previously completed post-hoc deterministic inference
diagnostic using the five frozen main-study checkpoints and their original
held-out random streams. The count is over all device-slot decisions with
decoded attempted-offloading ratio `x < 0.01`, not the successfully delivered
fraction. The recorded requested and executed attempted ratios were identical
for all decisions. Across the five models the mean and sample SD are
0.169143% and 0.134897%, respectively; the pooled count is 11,840 of 7,000,000.
The diagnostic was not rerun for this export.

The N=65 table transcribes the original main-study per-seed test summaries.
Its failure and energy values reproduce the N=65 `split_exact` aggregate in
`summary/evidence5_summary.csv`; across deployments they are 9.209346% +/-
0.427495% and 9.042879 +/- 2.440721 mJ/device/slot (mean +/- sample SD).

## Additional Per-Deployment Exports

The additional [per-deployment exports](R2_4_DATA_AUDIT.md) cover CPO,
confirmation-stream comparisons, penalty form, model mismatch, reward horizon,
and AP association. Each row is one held-out evaluation summary, not a
per-slot trace. Source identities and archive SHA-256 values are in
[`data_sources.json`](data_sources.json). Revision control rows use test seed
`2900000 + 100*N + train_seed`; confirmation rows use
`3900000 + 100*N + train_seed` and a different source digest. Shared controls
across tables retain the same evaluation task ID. They are not independent
replicates. Blank fields were not applicable or were not recorded.

Evidence5 contains 16 confirmation settings and 80 evaluations. This export
includes the 12 settings reported in R1 draft 2 (60 evaluations). The
split-actor penalty settings `beta2.5`, `beta3.25`, `beta4`, and `beta5`
remain in the original archive, not another deployment CSV. They are distinct
from the main-study penalty sweep and the Fair Critics fixed-penalty arms.
See the [coverage matrix](R2_4_DATA_AUDIT.md#confirmation-coverage-complete-archive-versus-reported-scope)
for the setting-by-setting mapping.

To compare the exports against copies of the original archives without writing
any files, run `python scripts/export_r2_4_per_deployment.py --revision
<revision-archive> --evidence5 <evidence5-archive> --check` from the repository
root. `scripts/validate_paper_results.py` checks the CSVs against the archived
summary tables without requiring either archive.

## Excluded From Canonical Aggregation

`results/revision_20261108/tables/per_slot.csv` is an earlier local Per-slot archive. It is retained for traceability, but excluded from `results/paper/` because its source, checkpoint, and hardware provenance differs from the container rerun.

## Units

- Energy: mJ/device/slot.
- Service-failure cost: percent.
- BFSR: percent of evaluation slots satisfying the budget.
- Decision latency: milliseconds for the measured policy or optimization path.
- Error bars in canonical figures represent sample SD unless stated otherwise.

## Reproduction

```bash
python -m pip install -r requirements.txt
python scripts/plot_paper_results.py
python scripts/validate_paper_results.py
```

The plotting script reads only `results/paper/tables/*.csv`, `results/paper/summary/*.csv`, and `results/paper/per_seed/*.csv`. It does not read historical output directories or hard-code experimental measurements. The validator checks table row counts, method sets, aggregate consistency, source identities, figure/contact-sheet completeness, sensitivity ordering, and core-source immutability on the finalization branch.

## Integrity Notes

- No training or numerical optimization was run during packaging.
- Existing historical result directories were not deleted or modified.
- Full checkpoints and replay buffers remain outside the public result package.
