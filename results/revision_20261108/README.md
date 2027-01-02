# Experiment Archives (November 2026)

See the [paper results](../paper/) for the published data package and the
[final experiment report](../paper/REPORT.md) for results from the server
Fair Critics and Per-slot evaluations.

## Contents

- `STRONG_EVIDENCE_SUMMARY.md`: historical summary with the earlier local Fair Critics and Per-slot results in Sections 1 and 7;
- `data/REVISION_REPORT.md`: complete runner report for the container stages;
- `data/fair_critics_local_report.md`: complete local five-pair Fair Critics report;
- `data/per_slot_report.md`: recovered five-pair per-slot optimization report;
- `data/`: protocol, manifest, suite status, and provenance files;
- `tables/`: CSV and LaTeX tables for Fair Critics, per-slot optimization, model mismatch, CPO, horizon, penalty form, AP, and latency;
- `figures/`: figures for this archive.

The earlier local Per-slot archive records its source digest and hardware in
[`data/per_slot_provenance.json`](data/per_slot_provenance.json).

[`container_20261109/`](container_20261109/) contains the server evaluations:
35 Fair Critics tests and 20 Per-slot tests, with their source digests,
checkpoint identities, summaries, and tables. The local and server evaluations
use different checkpoint identities and are reported separately.

## Reproducibility

See the [experiment protocol](../../EXPERIMENT_PROTOCOL.md) and the
[revision runner](../../run_revision.sh).

The container stages used the physical CPU-cycle and PA/circuit energy models, AP-dependent channel gains, `N=70` for the revision controls, the declared paired seeds, and 1,600 training episodes. The local Fair Critics stage used five paired deployments; the container controls used the pair counts declared in the protocol.
