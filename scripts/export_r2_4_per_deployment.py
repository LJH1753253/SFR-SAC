"""Export held-out summaries from frozen archives; no simulation imports."""

import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
from decimal import Decimal
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REVISION_STAGES = ("cpo", "penalty_form", "mismatch", "horizon", "ap")
ARCHIVES = {
    "revision": "8254e9bdca4adebb75ae2ebd2a414117a7c91d3d361a0c4cef8f7b938ccb434e",
    "evidence5": "5103ed67683250dd53b0c059f5f763803b161cd5e49e6390045c5bcd50e62aa8",
}
CORE = ("cost_percent", "energy_mJ_device_slot", "bfsr_percent")
SETTING_FIELDS = ("experiment", "variant", "agent", "N", "eta", "d", "b0", "beta")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def members(path, archive_key, names):
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == ARCHIVES[archive_key], f"Unexpected {archive_key} archive hash")
    found = {}
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            if member.isfile() and member.name in names:
                found[member.name] = tar.extractfile(member).read()
            if found.keys() == names:
                break
    require(found.keys() == names, f"Missing members: {names - found.keys()}")
    return found


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def setting_identity(row):
    return tuple(
        Decimal(str(row[f])) if f in ("N", "eta", "d", "b0", "beta") and row[f] not in (None, "")
        else "" if row[f] is None else row[f]
        for f in SETTING_FIELDS
    )


def confirmation_scope(entry):
    return {(exp, variant): status for exp, selections in entry["settings_by_experiment"].items()
            for status in ("exported", "archive_only") for variant in selections[status]}


def record(case, spec, result, raw_bytes, source, revision="", protocol_hash=""):
    task = case.get("task_id", case.get("test_id"))
    agent = case.get("agent", case.get("method"))
    cfg = result["configuration"]
    observed = result["spec"]
    for key in ("N", "seed", "layout_seed"):
        require(case[key] == spec[key] == observed[key] == cfg[key], f"Identity mismatch: {task}/{key}")
    for key in ("id", "parent_id", "config_hash", "test_episodes", "test_rng_seed", "resource"):
        require(spec[key] == observed[key], f"Manifest/test mismatch: {task}/{key}")
    require(task == spec["id"] == result["id"] and case["parent_id"] == spec["parent_id"], f"Parent/test mismatch: {task}")
    require(agent == spec["method"] == observed["method"] and result["source_digest"] == source, f"Source/agent mismatch: {task}")
    require(not revision or observed["revision_source_digest"] == revision, f"Revision digest mismatch: {task}")
    require(result["split"] == ("held_out_test" if revision else "confirmation"), f"Unexpected evaluation split: {task}")
    rng = (2900000 if revision else 3900000) + 100 * case["N"] + case["seed"]
    summary = result["summary"]
    require(spec["test_rng_seed"] == rng and spec["test_episodes"] == summary["eval_episodes"] == 100
            and summary["eval_slots"] == 20000, f"Evaluation protocol mismatch: {task}")
    require(all(k in summary and isinstance(summary[k], (int, float)) for k in CORE), f"Missing key metrics: {task}")
    environment, algo = cfg["environment"], cfg["algorithms"].get(agent, {})
    gamma = algo.get("gamma")
    metadata = dict(
        experiment=case["experiment"], variant=case["variant"], agent=agent, N=case["N"],
        train_seed=case["seed"], layout_seed=case["layout_seed"], evaluation_rng_seed=rng,
        training_task_id=case["parent_id"], evaluation_task_id=task,
        evaluation_split=result["split"], evaluation_resource=spec["resource"],
        config_hash=spec["config_hash"], source_digest=source, revision_source_digest=revision,
        addon_digest=result.get("addon_digest", ""), protocol_hash=protocol_hash,
        test_summary_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        evaluation_config_sha256=hashlib.sha256(encode(cfg).encode()).hexdigest(),
        gamma=cfg["training"]["gamma"] if gamma is None else gamma,
        eta=environment["ul_time_fraction"], d=cfg["cost_limit"],
        b0=environment["mec_background_load_base"],
        beta=case.get("beta") if case.get("beta") is not None else algo.get("penalty_sac_beta", ""),
        penalty_mode=algo.get("penalty_mode", ""), ap_dependent_gain=environment.get("ap_dependent_gain"),
        force_ap=environment.get("force_ap"), actor_ap_rule=algo.get("actor_ap_rule"),
        cycles_per_bit=environment.get("cycles_per_bit"),
        bs_cpu_base=environment.get("bs_cpu_base"), tx_pa_efficiency=environment.get("tx_pa_efficiency"),
        mec_sharing=environment.get("mec_sharing"), model_assumptions=encode(algo["model_assumptions"]) if "model_assumptions" in algo else "",
        rule_selection=encode(result["rule_selection"]) if "rule_selection" in result else "",
        executed_policy_counts=encode(result["executed_policy_counts"]) if "executed_policy_counts" in result else "",
    )
    require(not (metadata.keys() & summary.keys()), f"Duplicate fields: {task}")
    return {**metadata, **summary}


def export_revision(path):
    prefix = "outputs/revision_remaining_20261107/"
    manifests = {prefix + name for name in ("manifest.json", "protocol.json", "suite_status.json")}
    data = members(path, "revision", manifests)
    manifest = json.loads(data[prefix + "manifest.json"])
    status = json.loads(data[prefix + "suite_status.json"])
    protocol = json.loads(data[prefix + "protocol.json"])
    source, rev = manifest["source_digest"], manifest["revision_source_digest"]
    require(protocol == manifest["protocol"] and status["source_digest"] == source
            and protocol["revision_source_digest"] == status["revision_source_digest"] == rev, "Revision archive identity mismatch")
    tasks = {t["id"]: t for t in manifest["tasks"]}
    cases = [c for c in manifest["cases"] if c["experiment"] in REVISION_STAGES and c["task"] == "test"]
    names = {prefix + f"test/{c['task_id']}/{name}" for c in cases for name in ("test_summary.json", "revision_source.json")}
    data = members(path, "revision", names)
    out = {stage: [] for stage in REVISION_STAGES}
    for case in cases:
        task = case["task_id"]
        folder = prefix + f"test/{task}/"
        marker = json.loads(data[folder + "revision_source.json"])
        require(marker["main_source_digest"] == source and marker["revision_source_digest"] == rev, f"Invalid source marker: {task}")
        payload = data[folder + "test_summary.json"]
        out[case["experiment"]].append(record(case, tasks[task], json.loads(payload), payload, source, rev, status["protocol_hash"]))
    return out


def export_confirmation(path, entry, *, audit=False):
    prefix = "evidence5/"
    data = members(path, "evidence5", {prefix + k for k in ("manifest.json", "raw.csv", "protocol.json")})
    manifest = json.loads(data[prefix + "manifest.json"])
    protocol = json.loads(data[prefix + "protocol.json"])
    require(protocol == manifest["protocol"], "Evidence5 protocol mismatch")
    tasks = {t["id"]: t for t in manifest["evaluations"]}
    scope = confirmation_scope(entry)
    cases = [c for c in manifest["cases"] if c["split"] == "confirmation"]
    require({(c["experiment"], c["variant"]) for c in cases} == scope.keys(), "Confirmation archive inventory mismatch")
    require(len(cases) == entry["archive_rows"] and len(scope) == entry["archive_settings"], "Confirmation archive count mismatch")
    names = {prefix + f"test/{c['test_id']}/test_summary.json" for c in cases}
    raw_rows = [r for r in csv.DictReader(io.StringIO(data[prefix + "raw.csv"].decode("utf-8-sig"))) if r["split"] == "confirmation"]
    raw = {(setting_identity(r), r["test_id"]): r for r in raw_rows}
    require(len(raw) == len(raw_rows) == len(cases) == len(names), "Duplicate or missing confirmation evaluations")
    data = members(path, "evidence5", names)
    rows, archive_rows = [], []
    for case in cases:
        task = case["test_id"]
        spec = tasks[task]
        member = prefix + f"test/{task}/test_summary.json"
        payload = data[member]
        result = json.loads(payload)
        require(spec["split"] == "confirmation" and spec["addon_digest"] == protocol["addon_digest"], f"Confirmation manifest mismatch: {task}")
        require(result.get("addon_digest", result["spec"].get("addon_digest")) == protocol["addon_digest"], f"Confirmation test digest mismatch: {task}")
        r = record(case, spec, result, payload, protocol["source_digest"])
        r["addon_digest"] = protocol["addon_digest"]
        require(setting_identity(r) == setting_identity(case), f"Confirmation configuration mismatch: {task}")
        if case["experiment"] == "actor_matched_penalty":
            require(result["configuration"]["algorithms"]["penalty_sac"]["penalty_sac_beta"] == case["beta"],
                    f"Confirmation penalty coefficient mismatch: {task}")
        original = raw[setting_identity(case), task]
        require(int(original["seed"]) == case["seed"] and int(original["layout_seed"]) == case["layout_seed"]
                and original["parent_id"] == case["parent_id"], f"Evidence5 raw/manifest identity mismatch: {task}")
        require(Path(original["source"]).as_posix().endswith(f"/test/{task}/test_summary.json"), f"Evidence5 raw source mismatch: {task}")
        for key, value in result["summary"].items():
            if key in original and value is not None:
                require(str(value) == original[key] or isinstance(value, (int, float)) and float(original[key]) == value,
                        f"Evidence5 raw/test difference: {task}/{key}")
        status = scope[case["experiment"], case["variant"]]
        archive_rows.append({**r, "status": status, "archive_member": member})
        if status == "exported":
            rows.append(r)
    seed_pairs = {}
    for row in archive_rows:
        seed_pairs.setdefault(setting_identity(row), []).append((row["train_seed"], row["layout_seed"]))
    expected = [(i, 1000 + i) for i in range(entry["pairs"])]
    require(all(sorted(pairs) == expected for pairs in seed_pairs.values()), "Incomplete confirmation deployment pairs")
    return (rows, archive_rows) if audit else rows


def serialize(rows):
    rows.sort(key=lambda r: (r["experiment"], r["N"], r["variant"], r["train_seed"]))
    columns = list(dict.fromkeys(k for r in rows for k in r))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    result = stream.getvalue()
    require(not re.search(r"[A-Za-z]:[/\\]|/public/home/|xwechat|/home/", result, re.I), "Private path in export")
    return result.encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, type=Path)
    parser.add_argument("--evidence5", required=True, type=Path)
    parser.add_argument("--check", action="store_true", help="Compare with working-tree CSVs without writing")
    args = parser.parse_args()
    records = export_revision(args.revision)
    sources = json.loads((ROOT / "results/paper/data_sources.json").read_text(encoding="utf-8"))
    records["confirmation"] = export_confirmation(args.evidence5, sources["per_deployment_exports"]["confirmation"])
    for stage, rows in records.items():
        path = ROOT / "results/paper/per_seed" / f"{stage}_per_seed.csv"
        data = serialize(rows)
        if args.check:
            require(path.read_bytes().replace(b"\r\n", b"\n") == data, f"Export differs: {path.name}")
        else:
            path.write_bytes(data)
        print(f"{path.name}: {len(rows)} records")


if __name__ == "__main__":
    main()
