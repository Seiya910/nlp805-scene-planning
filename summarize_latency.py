"""Summarize measured JSONL; profile/scope/settings must match before pairing."""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

CONDITIONS = ("direct", "mccd", "sld", "sceneplan")
SHARED_FIELDS = ("model", "checkpoint", "checkpoint_identity", "revision", "generation",
                 "scheduler", "environment", "timing", "profile_id", "experiment_id",
                 "measurement_scope", "prompt_set_sha256", "cached_plans_sha256")


def stats(values):
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * 0.95
    lo, hi = int(pos), min(int(pos) + 1, len(values) - 1)
    return {"n": len(values), "mean": statistics.mean(values),
            "median": statistics.median(values),
            "p95": values[lo] + (values[hi] - values[lo]) * (pos - lo),
            "min": values[0], "max": values[-1]}


def group_key(row):
    return tuple(row[k] for k in ("profile_id", "experiment_id", "measurement_scope", "comparison_id"))


def shared_settings(row):
    return {key: row.get(key) for key in SHARED_FIELDS}


def read_records(paths):
    rows, seen, identities = [], set(), {}
    for path in paths:
        for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            required = ("comparison_id", "run_id", "model", "condition", "prompt_id", "prompt_sha256",
                        "seed", "repeat", "status", "latency_s", "stage_seconds", "agent_calls",
                        "model_load_s", "gpu_peak_allocated_mib", "gpu_peak_reserved_mib", "checkpoint",
                        "checkpoint_identity", "revision", "generation", "scheduler", "environment", "timing")
            if not isinstance(row, dict) or any(k not in row for k in required):
                raise ValueError(f"{path}:{line_no}: not a current latency record")
            if row["condition"] not in CONDITIONS or row["status"] not in ("ok", "failed"):
                raise ValueError(f"{path}:{line_no}: invalid condition/status")
            if row.get("schema_version", 1) >= 2 and any(
                    k not in row for k in ("profile_id", "experiment_id", "measurement_scope", "prompt_set_sha256")):
                raise ValueError(f"{path}:{line_no}: missing profile/scope identity")
            # 旧日志仍可读取；新的 fresh/cached 记录绝不能混为一个组。
            row.setdefault("profile_id", "legacy_mccd_20step")
            row.setdefault("experiment_id", "legacy")
            row.setdefault("measurement_scope", "fresh")
            if row["measurement_scope"] not in ("fresh", "cached"):
                raise ValueError(f"{path}:{line_no}: invalid measurement scope")
            if any(not isinstance(row[k], str) or not row[k].strip()
                   for k in ("comparison_id", "run_id", "profile_id", "experiment_id")):
                raise ValueError(f"{path}:{line_no}: IDs must be nonempty strings")
            if any(type(row[k]) is not int or row[k] < 0 for k in ("seed", "repeat")):
                raise ValueError(f"{path}:{line_no}: invalid seed/repeat")
            group = group_key(row)
            identity = json.dumps(shared_settings(row), sort_keys=True, ensure_ascii=False)
            if group in identities and identities[group] != identity:
                raise ValueError(f"{path}:{line_no}: comparison ID has inconsistent settings")
            identities[group] = identity
            key = group + tuple(row[k] for k in ("condition", "prompt_id", "prompt_sha256", "seed", "repeat"))
            if key in seen:
                raise ValueError(f"{path}:{line_no}: duplicate run; use repeat indices for repeated measurements")
            seen.add(key)
            if not isinstance(row["stage_seconds"], dict) or not isinstance(row["agent_calls"], dict):
                raise ValueError(f"{path}:{line_no}: stages and agent calls must be objects")
            numbers = list(row["stage_seconds"].values()) + [row["model_load_s"], row["gpu_peak_allocated_mib"], row["gpu_peak_reserved_mib"]]
            if row["status"] == "ok":
                numbers.append(row["latency_s"])
            if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0 for x in numbers):
                raise ValueError(f"{path}:{line_no}: invalid timing value")
            if any(type(x) is not int or x < 0 for x in row["agent_calls"].values()):
                raise ValueError(f"{path}:{line_no}: invalid agent count")
            if row["measurement_scope"] == "cached" and (
                    any(row["agent_calls"].values()) or "mcp" in row["stage_seconds"]):
                raise ValueError(f"{path}:{line_no}: cached run contains live MCP/API work")
            rows.append(row)
    if not rows:
        raise ValueError("no records")
    return rows


def paired_stats(paired, condition, baseline):
    pairs = [(row[baseline]["latency_s"], row[condition]["latency_s"])
             for row in paired.values() if baseline in row and condition in row]
    baseline_only = sum(baseline in row and condition not in row for row in paired.values())
    condition_only = sum(condition in row and baseline not in row for row in paired.values())
    return {"n": len(pairs), "unmatched_successes": baseline_only + condition_only,
            "baseline_only": baseline_only, "condition_only": condition_only,
            "difference_s": stats([b - a for a, b in pairs]),
            "ratio": stats([b / a for a, b in pairs if a > 0]),
            "ratio_of_paired_means": (sum(b for _, b in pairs) / sum(a for a, _ in pairs))
            if pairs and sum(a for a, _ in pairs) > 0 else None}


def summarize(rows, baseline="direct"):
    if baseline not in CONDITIONS:
        raise ValueError("unknown baseline")
    grouped = defaultdict(list)
    for row in rows:
        # Support callers passing old in-memory rows, as well as read_records().
        row = dict(row)
        row.setdefault("profile_id", "legacy_mccd_20step")
        row.setdefault("experiment_id", "legacy")
        row.setdefault("measurement_scope", "fresh")
        grouped[group_key(row)].append(row)
    output = []
    for _, group in grouped.items():
        conditions, paired = {}, defaultdict(dict)
        for condition in CONDITIONS:
            all_rows = [r for r in group if r["condition"] == condition]
            if not all_rows:
                continue
            good = [r for r in all_rows if r["status"] == "ok"]
            # load time 每个 session 只取一次，不按图片数量重复统计。
            loads = {r["run_id"]: r["model_load_s"] for r in all_rows}
            stages = sorted({name for r in good for name in r["stage_seconds"]})
            agents = sorted({name for r in good for name in r["agent_calls"]})
            planning = []
            for row in good:
                times = row["stage_seconds"]
                if "planning" in times:
                    planning.append(times["planning"])
                elif {"mcp", "layout_repair"}.intersection(times):
                    planning.append(times.get("mcp", 0) + times.get("layout_repair", 0))
                elif condition == "direct":
                    planning.append(0.0)
            total = stats([r["latency_s"] for r in good])
            conditions[condition] = {
                "successes": len(good), "failures": len(all_rows) - len(good),
                "latency_s": total,
                "end_to_end_s": total if group[0]["measurement_scope"] == "fresh" else None,
                "cached_pipeline_s": total if group[0]["measurement_scope"] == "cached" else None,
                "planning_s": stats(planning),
                "denoising_s": stats([r["stage_seconds"]["denoising"] for r in good
                                      if "denoising" in r["stage_seconds"]]),
                "decode_s": stats([r["stage_seconds"]["decode"] for r in good
                                   if "decode" in r["stage_seconds"]]),
                "generation_s": stats([r["stage_seconds"].get("hcd", r["stage_seconds"].get("generation"))
                                       for r in good if {"hcd", "generation"}.intersection(r["stage_seconds"])]),
                "model_load_s": stats(list(loads.values())),
                "stage_seconds": {name: stats([r["stage_seconds"][name] for r in good if name in r["stage_seconds"]]) for name in stages},
                "agent_calls": {name: stats([r["agent_calls"].get(name, 0) for r in good]) for name in agents},
                "total_agent_calls": stats([sum(r["agent_calls"].values()) for r in good]),
                "gpu_peak_allocated_mib": stats([r["gpu_peak_allocated_mib"] for r in good]),
                "gpu_peak_reserved_mib": stats([r["gpu_peak_reserved_mib"] for r in good]),
            }
            for r in good:
                key = tuple(r[k] for k in ("prompt_id", "prompt_sha256", "seed", "repeat"))
                paired[key][condition] = r
        comparisons = {condition: paired_stats(paired, condition, baseline)
                       for condition in conditions if condition != baseline}
        old_pair = paired_stats(paired, "sceneplan", "direct")
        first = group[0]
        output.append({
            "comparison_id": first["comparison_id"],
            "profile_id": first["profile_id"], "experiment_id": first["experiment_id"],
            "measurement_scope": first["measurement_scope"],
            "settings": shared_settings(first),
            "conditions": conditions,
            "baseline": baseline, f"paired_vs_{baseline}": comparisons,
            # Keep the original direct/ScenePlan fields for old consumers.
            "paired": {
                "n": old_pair["n"], "unmatched_successes": old_pair["unmatched_successes"],
                "sceneplan_minus_direct_s": old_pair["difference_s"],
                "sceneplan_divided_by_direct": old_pair["ratio"],
                "ratio_of_paired_means": old_pair["ratio_of_paired_means"],
            },
        })
    return {"note": "Measured seconds; load/warmup excluded. Planning uses the explicit stage or serial mcp + layout_repair. "
                    "Denoising/decode require explicit stage records; legacy hcd is not assumed to be denoising. "
                    "Other stage times are inclusive: do not sum nested or parallel stages. "
                    "Cached totals exclude live MCP. Memory is local allocated/reserved MiB, not remote LLM memory.",
            "groups": output}


def write_csv(summary, path):
    fields = ["comparison_id", "model", "condition", "successes", "failures", "mean_s", "median_s", "p95_s",
              "mcp_mean_s", "hcd_mean_s", "agent_calls_mean", "peak_allocated_mib_mean",
              "peak_reserved_mib_mean", "paired_n", "paired_overhead_s", "paired_ratio",
              "profile_id", "experiment_id", "measurement_scope", "baseline", "min_s", "max_s",
              "planning_mean_s", "denoising_mean_s", "decode_mean_s",
              "peak_allocated_mib_max", "peak_reserved_mib_max"]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for group in summary["groups"]:
            for condition, result in group["conditions"].items():
                latency = result["latency_s"] or {}
                pair = group[f"paired_vs_{group['baseline']}"].get(condition, {})
                # Legacy direct rows retained the ScenePlan paired figures too.
                if condition == "direct" and group["baseline"] == "direct" and "sceneplan" in group["conditions"]:
                    pair = group["paired_vs_direct"]["sceneplan"]
                writer.writerow({
                    "comparison_id": group["comparison_id"],
                    "model": group["settings"]["model"], "condition": condition,
                    "successes": result["successes"], "failures": result["failures"],
                    "mean_s": latency.get("mean"), "median_s": latency.get("median"), "p95_s": latency.get("p95"),
                    "mcp_mean_s": (result["stage_seconds"].get("mcp") or {}).get("mean"),
                    "hcd_mean_s": (result["stage_seconds"].get("hcd") or {}).get("mean"),
                    "agent_calls_mean": (result["total_agent_calls"] or {}).get("mean"),
                    "peak_allocated_mib_mean": (result["gpu_peak_allocated_mib"] or {}).get("mean"),
                    "peak_reserved_mib_mean": (result["gpu_peak_reserved_mib"] or {}).get("mean"),
                    "paired_n": pair.get("n", 0),
                    "paired_overhead_s": (pair.get("difference_s") or {}).get("mean"),
                    "paired_ratio": pair.get("ratio_of_paired_means"),
                    "profile_id": group["profile_id"], "experiment_id": group["experiment_id"],
                    "measurement_scope": group["measurement_scope"], "baseline": group["baseline"],
                    "min_s": latency.get("min"), "max_s": latency.get("max"),
                    "planning_mean_s": (result["planning_s"] or {}).get("mean"),
                    "denoising_mean_s": (result["denoising_s"] or {}).get("mean"),
                    "decode_mean_s": (result["decode_s"] or {}).get("mean"),
                    "peak_allocated_mib_max": (result["gpu_peak_allocated_mib"] or {}).get("max"),
                    "peak_reserved_mib_max": (result["gpu_peak_reserved_mib"] or {}).get("max"),
                })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", nargs="+", help="one or more JSONL files")
    p.add_argument("--output", help="save full JSON summary")
    p.add_argument("--csv", help="save a small result table")
    p.add_argument("--baseline", choices=CONDITIONS, default="direct")
    args = p.parse_args()
    try:
        summary = summarize(read_records(args.input), args.baseline)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.error(str(exc))
    encoded = json.dumps(summary, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(encoded + "\n", encoding="utf-8")
    if args.csv:
        write_csv(summary, args.csv)
    print(encoded)


if __name__ == "__main__":
    main()
