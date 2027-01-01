"""Validate the canonical Paper1 result package without running experiments."""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

from export_r2_4_per_deployment import confirmation_scope, setting_identity


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "results" / "paper"
SUMMARY = PAPER / "summary"
REVISION_METRICS = {
    "Failure (%)": "cost_percent", "Energy (mJ)": "energy_mJ_device_slot",
    "BFSR (%)": "bfsr_percent", "Final lambda": "final_lambda",
    "Slot P95 (%)": "cost_p95_percent", "Device P95 (%)": "device_failure_p95_percent",
    "Offload x": "avg_offload_ratio", "Best AP (%)": "best_ap_percent", "AP-load CV": "ap_load_cv",
}
REVISION_STAGES = ("cpo", "penalty_form", "mismatch", "horizon", "ap")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    if not fields or len(fields) != len(set(fields)) or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Malformed CSV: {path.name}")
    return rows


def mean(values):
    return sum(values) / len(values)


def check(condition, message, failures):
    if not condition:
        failures.append(message)


def compare_aggregate(seed_rows, summary_rows, key, metrics, failures):
    grouped = defaultdict(list)
    for row in seed_rows:
        grouped[row[key]].append(row)
    summary_by = {row[key]: row for row in summary_rows}
    for group, items in grouped.items():
        if group not in summary_by:
            failures.append(f"Missing aggregate row: {key}={group}")
            continue
        target = summary_by[group]
        for source_key, summary_key in metrics:
            values = [float(item[source_key]) for item in items]
            actual = mean(values)
            expected = float(target[summary_key])
            if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-8):
                failures.append(f"Aggregate mismatch {group}/{summary_key}: {actual} != {expected}")


def published_number(actual, published):
    places = len(published.partition(".")[2])
    return abs(actual - float(published)) <= 0.5 * 10 ** -places + 1e-10


def validate_main_and_diagnostics(sources, summary_rows, failures):
    main = sources["main_results"]
    rows = read_csv(ROOT / main["per_seed_source"])
    expected = {setting_identity(r): r for r in summary_rows if r["split"] == "fill"}
    groups, task_signatures = defaultdict(list), {}
    for row in rows:
        key = setting_identity(row)
        groups[key].append(row)
        n, seed = int(row["N"]), int(row["train_seed"])
        check(row["source_digest"] == main["source_digest"] and row["split"] == "fill"
              and row["evaluation_origin"] in {"fill", "original_ch5_fixed_test"}
              and int(row["evaluation_rng_seed"]) == 2900000 + 100 * n + seed
              and row["eval_episodes"] == "100" and row["eval_slots"] == "20000",
              f"Main-study source or protocol mismatch: {key}/{seed}", failures)
        for field in ("evaluation_task_id", "train_task_id"):
            check(bool(re.fullmatch(r"[0-9a-f]{16}", row[field])), f"Invalid main-study {field}: {key}", failures)
        signature = tuple(row[k] for k in ("train_task_id", "N", "train_seed", "layout_seed", "evaluation_rng_seed",
                                           "cost_percent", "energy_mJ_device_slot", "bfsr_percent"))
        check(all(math.isfinite(float(row[k])) for k in ("cost_percent", "energy_mJ_device_slot", "bfsr_percent")),
              f"Missing or non-finite main-study metric: {key}/{seed}", failures)
        check(task_signatures.setdefault(row["evaluation_task_id"], signature) == signature,
              f"Conflicting reused main-study evaluation: {row['evaluation_task_id']}", failures)
    check(groups.keys() == expected.keys(), "Main-study settings do not match the summary", failures)
    for key, group in groups.items():
        if key not in expected:
            continue
        ref = expected[key]
        pairs = int(ref["expected_seeds"])
        check(len(group) == pairs == int(ref["completed_seeds"])
              and {(int(r["train_seed"]), int(r["layout_seed"])) for r in group} == {(i, 1000+i) for i in range(pairs)}
              and len({r["evaluation_task_id"] for r in group}) == pairs,
              f"Duplicate or missing main-study deployment: {key}", failures)
        validate_moments(group, ref, key, failures)
    diagnostics = sources["deployment_diagnostics"]
    for name, entry in diagnostics.items():
        data = read_csv(ROOT / entry["path"])
        parents = {r["train_seed"]: r for r in rows if r["experiment"] == "main"
                   and r["N"] == str(entry["N"]) and r["variant"] == entry["variant"]}
        check(len(data) == entry["pairs"] == len(parents)
              and {r["train_seed"] for r in data} == parents.keys(), f"Missing diagnostic deployments: {name}", failures)
        totals = [0, 0]
        for row in data:
            parent = parents[row["train_seed"]]
            check(all(row[k] == parent[k] for k in ("N", "layout_seed", "train_task_id",
                                                     "evaluation_task_id", "evaluation_rng_seed"))
                  and row["evaluation_episodes"] == parent["eval_episodes"]
                  and int(row["evaluation_episodes"]) * int(row["slots_per_episode"]) == int(parent["eval_slots"]),
                  f"Diagnostic parent mismatch: {name}/{row['train_seed']}", failures)
            for field, size in (("checkpoint_config_fingerprint", 16), ("checkpoint_sha256", 64)):
                check(bool(re.fullmatch(r"[0-9a-f]{%d}" % size, row[field])), f"Invalid diagnostic {field}: {name}", failures)
            if name == "n65_sfr":
                check(row["failure_percent"] == parent["cost_percent"]
                      and row["energy_mJ_device_slot"] == parent["energy_mJ_device_slot"],
                      "N65 diagnostic metrics differ from main study", failures)
            elif name == "n70_near_zero":
                requested, executed, count = (int(row[k]) for k in ("requested_near_zero_count",
                                                                   "executed_near_zero_count", "total_decisions"))
                check(row["M"] == "6" and 0 <= requested == executed <= count
                      and count == int(row["N"]) * int(parent["eval_slots"])
                      and float(row["max_abs_requested_executed_difference"]) == 0
                      and math.isclose(float(row["near_zero_percent"]), 100 * executed / count, abs_tol=1e-12),
                      "Near-zero diagnostic counts or percentage disagree", failures)
                totals[0] += executed
                totals[1] += count
        if name == "n70_near_zero":
            check(totals == [11840, 7000000], "Near-zero frozen totals disagree", failures)


def validate_moments(rows, ref, key, failures):
    for col, expected in ref.items():
        if not col.endswith(("_mean", "_std")):
            continue
        metric, moment = col.rsplit("_", 1)
        vals = [float(r[metric]) for r in rows if r.get(metric)]
        if not expected:
            check(not vals, f"Unexpected {key}/{col}", failures)
        else:
            check(len(vals) == len(rows) and len(vals) >= 2
                  and math.isclose((mean if moment == "mean" else statistics.stdev)(vals),
                                   float(expected), abs_tol=1e-10), f"Mismatch: {key}/{col}", failures)


def validate_container_rows(sources, dataset, rows, table, failures):
    entry = sources[dataset]
    check(rows == read_csv(ROOT / entry["per_seed_source"]), f"{dataset} differs from canonical container export", failures)
    container = ROOT / entry["source"]
    root = container.parent.parent
    seen, groups = set(), defaultdict(list)
    manifest = json.loads((root / "raw/manifest.json").read_text(encoding="utf-8"))
    tasks = {r["id"]: r for r in manifest["tasks"]}
    for row in rows:
        seed, layout = int(row["training_seed"]), int(row["layout_seed"])
        task_id = row["task_id"]
        check(task_id not in seen and layout == 1000 + seed
              and int(row["test_rng_seed"]) == 2907000 + seed, f"Duplicate or invalid container deployment: {task_id}", failures)
        seen.add(task_id)
        task = tasks[task_id]
        kind = "test" if dataset == "fair_critics" else "per_slot"
        relative = f"raw/{kind}/{task_id}"
        check(row["source_relative_path"] == relative and task["task"] == kind and task["seed"] == seed
              and task["layout_seed"] == layout and task["parent_id"] == row["parent_id"],
              f"Container task identity mismatch: {task_id}", failures)
        result = json.loads((root / relative / "test_summary.json").read_text(encoding="utf-8"))
        spec, summary = result["spec"], result["summary"]
        check(result["id"] == task_id and result["source_digest"] == entry["source_digest"]
              and spec["revision_source_digest"] == entry["revision_source_digest"]
              and int(spec["test_rng_seed"]) == int(row["test_rng_seed"])
              and summary["eval_episodes"] == (100 if kind == "test" else 30),
              f"Container summary provenance mismatch: {task_id}", failures)
        metrics = ["cost_percent", "energy_mJ_device_slot", "bfsr_percent"]
        if kind == "per_slot":
            metrics += ["decision_ms_median", "decision_ms_p95"]
        for field in metrics:
            check(float(row[field]) == summary[field], f"Container metric mismatch: {task_id}/{field}", failures)
        groups[row["variant"]].append(row)
    check(groups.keys() == {r["variant"] for r in table}, f"Container setting mismatch: {dataset}", failures)
    for ref in table:
        group = groups[ref["variant"]]
        pairs = int(ref["pairs"])
        check(len(group) == pairs and {int(r["training_seed"]) for r in group} == set(range(pairs)),
              f"Incomplete container seeds: {dataset}/{ref['variant']}", failures)
        for col, value in ref.items():
            if col.endswith("_sd"):
                metric = col[:-3]
                check(math.isclose(statistics.stdev(float(r[metric]) for r in group), float(value), abs_tol=1e-10),
                      f"Container sample SD mismatch: {dataset}/{ref['variant']}/{metric}", failures)


def validate_r2_exports(sources, summary_rows, fair_seed, failures):
    entries = sources["per_deployment_exports"]
    revisions = sources["revision_controls"]
    prefix = "results/paper/per_seed/"
    digest = r"[0-9a-f]{64}"
    identity = r"[0-9a-f]{16}"
    metrics = ("cost_percent", "energy_mJ_device_slot", "bfsr_percent")
    all_tests = {}
    for stage in (*REVISION_STAGES, "confirmation"):
        entry = entries[stage] if stage == "confirmation" else {**revisions, **entries["revision_archive"], **entries[stage]}
        check(entry["path"] == prefix + stage + "_per_seed.csv", f"Wrong export path: {stage}", failures)
        check(bool(re.fullmatch(digest, entry["archive_sha256"])), f"Missing archive SHA-256: {stage}", failures)
        for field in ("source_digest", "revision_source_digest", "addon_digest"):
            if field in entry:
                check(bool(re.fullmatch(digest, entry[field])), f"Invalid source identity: {stage}/{field}", failures)
        path = ROOT / entry["path"]
        if not path.is_file():
            failures.append(f"Missing export: {path.name}")
            continue
        rows = read_csv(path)
        groups = defaultdict(list)
        for row in rows:
            try:
                key = (row["experiment"], row["variant"], int(row["N"]))
                groups[key].append(row)
                check(key[0] == stage or stage == "confirmation", f"Wrong stage in {path.name}: {key}", failures)
                n, seed = int(row["N"]), int(row["train_seed"])
                stream_base = 3900000 if stage == "confirmation" else 2900000
                check(int(row["evaluation_rng_seed"]) == stream_base + 100 * n + seed
                      and row["evaluation_split"] == entry["evaluation_split"]
                      and row["eval_episodes"] == "100" and row["eval_slots"] == "20000",
                      f"Wrong evaluation protocol: {stage}/{key}/{seed}", failures)
                for field in ("source_digest", "revision_source_digest", "addon_digest", "protocol_hash"):
                    check(row[field] == entry.get(field, ""), f"Wrong provenance: {stage}/{key}/{field}", failures)
                for field, pattern in [("evaluation_task_id", identity), ("training_task_id", identity),
                                       ("config_hash", identity), ("test_summary_sha256", digest), ("evaluation_config_sha256", digest)]:
                    check(bool(re.fullmatch(pattern, row[field])), f"Invalid identity: {stage}/{key}/{field}", failures)
                check(all(math.isfinite(float(row[m])) for m in metrics), f"Missing critical metric: {stage}/{key}", failures)
                if stage in ("cpo", "horizon"):
                    check(float(row["gamma"]) == (0.99 if key[1].endswith("0.99") else 0), f"Wrong gamma: {key}", failures)
                if stage == "penalty_form":
                    mode, d = key[1].removeprefix("sfr_").split("_d")
                    check(row["penalty_mode"] == mode and float(row["d"]) == float(d), f"Wrong penalty setting: {key}", failures)
                if stage == "ap":
                    check(row["ap_dependent_gain"] == str(not key[1].endswith("_apind"))
                          and row["force_ap"] == "none"
                          and (row["actor_ap_rule"] == "max_gain") == (key[1] == "sfr_maxgain"),
                          f"Wrong AP setting: {key}", failures)
                if stage == "mismatch":
                    changes = {"mec_capacity": ("bs_cpu_base", "64000000000.0", 8.0e10),
                               "cycles": ("cycles_per_bit", "3600.0", 3000.0),
                               "pa_efficiency": ("tx_pa_efficiency", "0.25", 0.35),
                               "mec_sharing": ("mec_sharing", "max_min_fair", None)}
                    for case, (field, actual, nominal) in changes.items():
                        if key[1].startswith(f"mm_{case}_"):
                            assumptions = json.loads(row["model_assumptions"] or "{}")
                            expected = {field: nominal} if key[1].endswith("_sfr_wrong") and nominal is not None else {}
                            check(row[field] == actual and assumptions == expected, f"Wrong mismatch setting: {key}", failures)
                check(not re.search(r"[A-Za-z]:[/\\]|/public/home/|xwechat|/home/", " ".join(row.values()), re.I),
                      f"Private path in {path.name}", failures)
                test = row["evaluation_task_id"]
                fingerprint = tuple(row[f] for f in ("source_digest", "test_summary_sha256", "training_task_id", "evaluation_rng_seed"))
                check(all_tests.setdefault(test, fingerprint) == fingerprint, f"Inconsistent shared evaluation: {test}", failures)
            except (KeyError, ValueError, TypeError) as exc:
                failures.append(f"Invalid row in {path.name}: {exc}")
        pairs = entry["pairs"]
        check(len(groups) == entry["settings"] and len(rows) == entry["rows"] == len(groups) * pairs,
              f"Wrong coverage: {stage}", failures)
        check(len({r.get("evaluation_task_id") for r in rows}) == len(rows), f"Duplicate tests within {stage}", failures)
        for key, group in groups.items():
            check({(r.get("train_seed"), r.get("layout_seed")) for r in group} == {(str(i), str(1000+i)) for i in range(pairs)}
                  and len(group) == pairs, f"Seed mismatch: {key}", failures)
        if stage == "confirmation":
            validate_confirmation(groups, summary_rows, entry, failures)
        else:
            validate_revision_table(stage, groups, failures)
        fair_index = {r["task_id"]: r for r in fair_seed}
        for row in rows:
            ref = fair_index.get(row.get("evaluation_task_id"))
            if ref:
                check(row["training_task_id"] == ref["parent_id"] and row["evaluation_rng_seed"] == ref["test_rng_seed"]
                      and all(float(row[m]) == float(ref[m]) for m in metrics),
                      f"Inconsistent Fair Critics overlap: {row['evaluation_task_id']}", failures)


def validate_revision_table(stage, groups, failures):
    table = read_csv(PAPER / "tables" / f"{stage}.csv")
    reference = {"penalty_form": "sfr_hinge_d0.1", "mismatch": "nominal_sfr", "ap": "sfr"}.get(stage)
    check(groups.keys() == {(stage, r["Variant"], int(r["N"])) for r in table}, f"Table arm mismatch: {stage}", failures)
    for row in table:
        key = (stage, row["Variant"], int(row["N"]))
        group = groups.get(key, [])
        if len(group) != int(row["Pairs"]):
            failures.append(f"Missing paired deployments: {key}")
            continue
        for column, metric in REVISION_METRICS.items():
            if column not in row:
                continue
            vals = [float(r[metric]) for r in group]
            for actual, published in zip((mean(vals), statistics.stdev(vals)), row[column].split("\u00b1"), strict=True):
                check(published_number(actual, published), f"Statistic mismatch: {key}/{column}", failures)
        if reference and key[1] != reference:
            ref = groups.get((stage, reference, key[2]), [])
            validate_interval(group, ref, row[f"d Energy vs {reference}"], "energy_mJ_device_slot", failures, key)
            validate_interval(group, ref, row[f"d Failure vs {reference}"], "cost_percent", failures, key)


def paired_statistics(rows, refs, metric, *, revision_table=False):
    other = {(r["train_seed"], r["layout_seed"]): r for r in refs}
    values = [float(r[metric]) - float(other[r["train_seed"], r["layout_seed"]][metric]) for r in rows]
    m = mean(values)
    # Match the frozen revision report's tabulated critical values.
    critical = ({3: 4.303, 5: 2.776} if revision_table else {3: 4.302652729911275, 5: 2.7764451051977987})[len(values)]
    half = critical * statistics.stdev(values) / math.sqrt(len(values))
    return m, m - half, m + half


def validate_interval(rows, refs, cell, metric, failures, key):
    vals = re.findall(r"[+-]?\d+\.\d+", cell)
    check(len(vals) == 3 and all(published_number(a, b) for a, b in zip(paired_statistics(rows, refs, metric, revision_table=True), vals)),
          f"Paired interval mismatch: {key}/{metric}", failures)


def validate_confirmation(groups, summary_rows, entry, failures):
    scope = confirmation_scope(entry)
    summary = [r for r in summary_rows if r["split"] == "confirmation"]
    check(len(summary) == len({setting_identity(r) for r in summary}) == entry["archive_settings"] == len(scope)
          and {(r["experiment"], r["variant"]) for r in summary} == scope.keys(),
          "Confirmation archive inventory or scope differs from the summary", failures)
    check(all(int(r["expected_seeds"]) == int(r["completed_seeds"]) == entry["pairs"] for r in summary)
          and sum(int(r["completed_seeds"]) for r in summary) == entry["archive_rows"],
          "Confirmation archive seed totals differ from the summary", failures)
    index = {(r["experiment"], r["variant"], int(r["N"])): r for r in summary
             if scope.get((r["experiment"], r["variant"])) == "exported"}
    check(index.keys() == groups.keys(), "Confirmation arms differ from the configured export scope", failures)
    pairs = {(r["experiment"], r["reference"], int(r["N"])): r for r in read_csv(PAPER / "per_seed/paired_comparisons.csv")}
    reference_key = ("mechanism", "split_structured", 70)
    for key, rows in groups.items():
        if key not in index:
            continue
        ref = index[key]
        check(all(setting_identity(row) == setting_identity(ref) for row in rows),
              f"Confirmation eight-field setting identity mismatch: {key}", failures)
        for col, expected in ref.items():
            if not col.endswith(("_mean", "_std")):
                continue
            metric, moment = col.rsplit("_", 1)
            vals = [float(r[metric]) for r in rows if r.get(metric)]
            if not expected:
                check(not vals, f"Unexpected {key}/{col}", failures)
            else:
                check(len(vals) == 5 and math.isclose((mean if moment == "mean" else statistics.stdev)(vals),
                                                     float(expected), abs_tol=1e-10), f"Mismatch: {key}/{col}", failures)
        if key != reference_key and key in pairs and reference_key in groups:
            for metric in ("cost_percent", "energy_mJ_device_slot", "bfsr_percent"):
                got = paired_statistics(groups[reference_key], rows, metric)
                ref = pairs[key]
                check(all(math.isclose(a, float(ref[p + metric]), abs_tol=1e-8)
                          for a, p in zip(got, ("delta_", "ci95_low_", "ci95_high_"))),
                      f"Confirmation interval mismatch: {key}/{metric}", failures)


def main():
    failures = []
    required = [
        PAPER / "data_sources.json",
        SUMMARY / "evidence5_summary.csv",
        PAPER / "tables/main_results.csv",
        PAPER / "tables/fair_critics.csv",
        PAPER / "tables/per_slot.csv",
        PAPER / "per_seed/fair_critics_per_seed.csv",
        PAPER / "per_seed/per_slot_per_seed.csv",
    ]
    for path in required:
        check(path.exists(), f"Missing required file: {path}", failures)
    if failures:
        raise SystemExit("\n".join(failures))

    main_rows = read_csv(PAPER / "tables/main_results.csv")
    check(len(main_rows) == 25, "Main table must contain 25 rows", failures)
    check({int(row["N"]) for row in main_rows} == {50, 55, 60, 65, 70}, "Main N set mismatch", failures)
    check({row["Algorithm"] for row in main_rows} == {
        "SFR-SAC", "Penalty SAC", "Safe TD3", "Lyapunov-inspired rule", "Vanilla SAC"
    }, "Main algorithm set mismatch", failures)

    fair_seed = read_csv(PAPER / "per_seed/fair_critics_per_seed.csv")
    fair = read_csv(PAPER / "tables/fair_critics.csv")
    check(len(fair_seed) == 35, "Fair-Critics per-seed row count must be 35", failures)
    check(len([row for row in fair_seed if row["variant"] == "sfr"]) == 5, "Fair SFR seed count must be 5", failures)
    compare_aggregate(
        fair_seed, fair, "variant",
        (("cost_percent", "cost_percent_mean"), ("energy_mJ_device_slot", "energy_mJ_device_slot_mean"),
         ("bfsr_percent", "bfsr_percent_mean")), failures)

    slot_seed = read_csv(PAPER / "per_seed/per_slot_per_seed.csv")
    slot = read_csv(PAPER / "tables/per_slot.csv")
    check(len(slot_seed) == 20, "Per-slot per-seed row count must be 20", failures)
    check({row["variant"] for row in slot_seed} == {"actor", "critic_refine", "critic_scratch", "oracle"},
          "Per-slot method set mismatch", failures)
    compare_aggregate(
        slot_seed, slot, "variant",
        (("cost_percent", "cost_percent_mean"), ("energy_mJ_device_slot", "energy_mJ_device_slot_mean"),
         ("bfsr_percent", "bfsr_percent_mean")), failures)
    provenance = json.loads((ROOT / "results/revision_20261108/container_20261109/data/container_fair_per_slot_provenance.json").read_text(encoding="utf-8"))
    per_slot_protocol = provenance["protocol"]["per_slot_episodes"]
    check(per_slot_protocol == 30 and per_slot_protocol * 200 == 6000,
          "Per-slot protocol must specify 30 episodes and 6000 slots", failures)
    check(not (PAPER / "per_seed/evidence5_summary.csv").exists(),
          "Aggregate evidence5_summary must not be presented as per-seed data", failures)
    check(not (PAPER / "per_seed/per_slot.csv").exists(),
          "Historical local per-slot aggregate must not enter canonical per-seed data", failures)

    data_sources = json.loads((PAPER / "data_sources.json").read_text(encoding="utf-8"))
    summary_rows = read_csv(SUMMARY / "evidence5_summary.csv")
    try:
        validate_main_and_diagnostics(data_sources, summary_rows, failures)
        validate_container_rows(data_sources, "fair_critics", fair_seed, fair, failures)
        validate_container_rows(data_sources, "per_slot", slot_seed, slot, failures)
        validate_r2_exports(data_sources, summary_rows, fair_seed, failures)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        failures.append(f"Invalid per-deployment data: {exc}")
    check(len(summary_rows) == 65, "Summary row count must be 65", failures)
    check(data_sources["fair_critics"]["source_digest"].startswith("36c1289d"), "Fair source digest mismatch", failures)
    check(data_sources["per_slot"]["revision_source_digest"].startswith("7e9709f3"), "Per-slot revision digest mismatch", failures)
    check("container_20261109" in data_sources["fair_critics"]["source"], "Fair source is not latest container archive", failures)
    check("container_20261109" in data_sources["per_slot"]["source"], "Per-slot source is not latest container archive", failures)

    changed_core = subprocess.check_output(
        ["git", "diff", "--name-only", "main...HEAD", "--", "agents", "cloud24", "envs", "v2", "revision"],
        text=True,
    ).strip()
    check(not changed_core, f"Core source changed on finalization branch: {changed_core}", failures)

    figures = list((PAPER / "figures").glob("Fig[0-9]*.pdf"))
    pngs = list((PAPER / "figures").glob("Fig[0-9]*.png"))
    check(len(figures) == 11, f"Expected 11 generated PDF figures, found {len(figures)}", failures)
    check(len(pngs) == 11, f"Expected 11 generated PNG figures, found {len(pngs)}", failures)
    check((PAPER / "figures/Figures_contact_sheet.pdf").exists(), "Missing PDF contact sheet", failures)
    check((PAPER / "figures/Figures_contact_sheet.png").exists(), "Missing PNG contact sheet", failures)
    for filename, prefix in (("eta_sensitivity_N70.csv", "eta"), ("budget_sensitivity_N70.csv", "d"),
                             ("background_load_N70.csv", "b0"), ("penalty_beta_N70.csv", "beta")):
        sensitivity_rows = read_csv(PAPER / "tables" / filename)
        values = []
        for row in sensitivity_rows:
            label = row["Variant"]
            token = label.split("_", 1)[1] if prefix == "b0" else label[len(prefix):]
            values.append(float(token))
        check(values == sorted(values), f"Sensitivity order mismatch: {filename}", failures)
    if failures:
        raise SystemExit("\n".join(failures))
    print(json.dumps({"status": "passed", "main_rows": len(main_rows), "fair_seed_rows": len(fair_seed),
                      "additional_per_deployment_rows": sum(x["rows"] for x in data_sources["per_deployment_exports"].values() if "rows" in x),
                      "per_slot_seed_rows": len(slot_seed), "figures": len(figures)}, indent=2))


if __name__ == "__main__":
    main()
