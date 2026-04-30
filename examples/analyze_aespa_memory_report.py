import argparse
import csv
from collections import defaultdict
from pathlib import Path


NUMERIC_FIELDS = {
    "logN",
    "dnum",
    "log_bs_slots",
    "level_budget_left",
    "level_budget_right",
    "encode_bs_fft",
    "no_bs",
    "auto_load_keys",
    "rot_list_limit",
    "exit_code",
    "load_elapsed_s",
    "load_delta_alloc_mb",
    "load_delta_reserved_mb",
    "ctx_total_known_cuda_mb",
    "ctx_total_known_cpu_mb",
    "ctx_encode_cache_cuda_mb",
    "ctx_rotation_keys_cuda_mb",
    "ctx_rotation_keys_cpu_mb",
    "ctx_workspace_outputs_cuda_mb",
    "ctx_keyswitch_mult_cuda_mb",
    "ctx_ntt_tables_cuda_mb",
    "rot_key_count",
    "rot_total_mb",
    "ring_dim",
    "ctx_logN",
    "ctx_dnum",
    "ctx_L",
    "ctx_K",
}


def _maybe_number(value):
    if value is None:
        return None
    value = value.strip()
    if value == "":
        return None
    if value in {"ok", "failed", "timeout", "error"}:
        return value
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def read_rows(paths):
    rows = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                parsed = {}
                for key, value in row.items():
                    if key in NUMERIC_FIELDS:
                        parsed[key] = _maybe_number(value)
                    else:
                        parsed[key] = value
                parsed["source_csv"] = path.name
                rows.append(parsed)
    return rows


def fmt_num(value, digits=2):
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def mean(values):
    values = [v for v in values if isinstance(v, (int, float))]
    if not values:
        return None
    return sum(values) / len(values)


def minmax(values):
    values = [v for v in values if isinstance(v, (int, float))]
    if not values:
        return (None, None)
    return (min(values), max(values))


def unique_sorted(rows, key):
    values = sorted({row.get(key) for row in rows})
    return [v for v in values if v is not None]


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_group_rows(rows, group_keys):
    buckets = defaultdict(list)
    for row in rows:
        key = tuple(row.get(k) for k in group_keys)
        buckets[key].append(row)

    group_rows = []
    for key, items in sorted(buckets.items()):
        out = {k: v for k, v in zip(group_keys, key)}
        out["cases"] = len(items)
        for metric in [
            "load_delta_alloc_mb",
            "load_delta_reserved_mb",
            "load_elapsed_s",
            "ctx_total_known_cuda_mb",
            "ctx_encode_cache_cuda_mb",
            "ctx_rotation_keys_cuda_mb",
            "ctx_rotation_keys_cpu_mb",
            "rot_total_mb",
        ]:
            vals = [row.get(metric) for row in items]
            lo, hi = minmax(vals)
            out[f"{metric}_avg"] = mean(vals)
            out[f"{metric}_min"] = lo
            out[f"{metric}_max"] = hi
        group_rows.append(out)
    return group_rows


def build_markdown(rows, ok_rows, group_rows, output_prefix, input_paths):
    top_alloc = sorted(
        ok_rows,
        key=lambda r: (r.get("load_delta_alloc_mb") is None, r.get("load_delta_alloc_mb") or -1),
        reverse=True,
    )[:8]
    top_rot = sorted(
        ok_rows,
        key=lambda r: (r.get("rot_total_mb") is None, r.get("rot_total_mb") or -1),
        reverse=True,
    )[:8]

    statuses = defaultdict(int)
    for row in rows:
        statuses[row.get("status", "unknown")] += 1

    lines = []
    lines.append("# AESPA CUDA Memory Sweep Report")
    lines.append("")
    lines.append(f"- output_prefix: `{output_prefix}`")
    lines.append(f"- input_csv_count: {len(input_paths)}")
    for path in input_paths:
        lines.append(f"- input: `{path.name}`")
    lines.append("")
    lines.append("## Coverage")
    lines.append("")
    lines.append(f"- total_cases: {len(rows)}")
    lines.append(f"- ok_cases: {len(ok_rows)}")
    lines.append(f"- statuses: {dict(statuses)}")
    for key in [
        "logN",
        "dnum",
        "log_bs_slots",
        "level_budget_left",
        "level_budget_right",
        "encode_bs_fft",
        "auto_load_keys",
        "rot_list_limit",
        "no_bs",
    ]:
        lines.append(f"- {key}: {unique_sorted(ok_rows, key)}")
    lines.append("")
    lines.append("## Key Findings")
    lines.append("")
    if ok_rows:
        avg_alloc = mean([r.get("load_delta_alloc_mb") for r in ok_rows])
        avg_elapsed = mean([r.get("load_elapsed_s") for r in ok_rows])
        lines.append(f"- average load_fhe_context alloc delta: {fmt_num(avg_alloc)} MB")
        lines.append(f"- average load_fhe_context elapsed: {fmt_num(avg_elapsed)} s")
    def summarize_by(key):
        buckets = defaultdict(list)
        for row in ok_rows:
            buckets[row.get(key)].append(row)
        out = []
        for value in sorted(buckets):
            items = buckets[value]
            out.append({
                key: value,
                "cases": len(items),
                "alloc_avg": mean([r.get("load_delta_alloc_mb") for r in items]),
                "elapsed_avg": mean([r.get("load_elapsed_s") for r in items]),
                "ctx_cuda_avg": mean([r.get("ctx_total_known_cuda_mb") for r in items]),
                "enc_avg": mean([r.get("ctx_encode_cache_cuda_mb") for r in items]),
                "rot_cuda_avg": mean([r.get("ctx_rotation_keys_cuda_mb") for r in items]),
                "rot_cpu_avg": mean([r.get("ctx_rotation_keys_cpu_mb") for r in items]),
            })
        return out

    for row in summarize_by("auto_load_keys"):
        lines.append(
            "- auto_load_keys={}: cases={}, avg_alloc={} MB, avg_ctx_cuda={} MB, avg_rot_cuda={} MB, avg_rot_cpu={} MB".format(
                row["auto_load_keys"],
                row["cases"],
                fmt_num(row["alloc_avg"]),
                fmt_num(row["ctx_cuda_avg"]),
                fmt_num(row["rot_cuda_avg"]),
                fmt_num(row["rot_cpu_avg"]),
            )
        )
    for row in summarize_by("encode_bs_fft"):
        lines.append(
            "- encode_bs_fft={}: cases={}, avg_alloc={} MB, avg_encode_cache={} MB, avg_elapsed={} s".format(
                row["encode_bs_fft"],
                row["cases"],
                fmt_num(row["alloc_avg"]),
                fmt_num(row["enc_avg"]),
                fmt_num(row["elapsed_avg"]),
            )
        )
    for row in summarize_by("logN"):
        lines.append(
            "- logN={}: cases={}, avg_alloc={} MB, avg_ctx_cuda={} MB, avg_rot_cpu={} MB".format(
                row["logN"],
                row["cases"],
                fmt_num(row["alloc_avg"]),
                fmt_num(row["ctx_cuda_avg"]),
                fmt_num(row["rot_cpu_avg"]),
            )
        )
    rot_sweep_rows = [
        row for row in ok_rows
        if row.get("logN") == 16
        and row.get("dnum") == 1
        and row.get("log_bs_slots") == 15
        and row.get("level_budget_left") == 5
        and row.get("level_budget_right") == 5
        and row.get("encode_bs_fft") == 1
        and row.get("auto_load_keys") == 1
    ]
    if rot_sweep_rows:
        rot_sweep_rows = sorted(rot_sweep_rows, key=lambda r: r.get("rot_list_limit") or -1)
        first = rot_sweep_rows[0]
        last = rot_sweep_rows[-1]
        lines.append(
            "- rot_list_limit sweep on (logN=16,dnum=1,b=15,lb=(5,5),enc_fft=1,auto_keys=1): alloc grew from {} MB at limit={} to {} MB at limit={}; rot_cuda grew from {} MB to {} MB".format(
                fmt_num(first.get("load_delta_alloc_mb")),
                first.get("rot_list_limit"),
                fmt_num(last.get("load_delta_alloc_mb")),
                last.get("rot_list_limit"),
                fmt_num(first.get("ctx_rotation_keys_cuda_mb")),
                fmt_num(last.get("ctx_rotation_keys_cuda_mb")),
            )
        )
    lines.append("")
    lines.append("## Top Cases By load_delta_alloc_mb")
    lines.append("")
    lines.append("| case_id | source_csv | logN | dnum | b | lb | enc_fft | auto_keys | rot_limit | alloc_mb | ctx_cuda_mb | encode_cache_mb | rot_cuda_mb | rot_cpu_mb | elapsed_s |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in top_alloc:
        lines.append(
            "| {case_id} | {source_csv} | {logN} | {dnum} | {log_bs_slots} | ({level_budget_left},{level_budget_right}) | "
            "{encode_bs_fft} | {auto_load_keys} | {rot_list_limit} | {alloc} | {ctx_cuda} | {enc_cache} | {rot_cuda} | {rot_cpu} | {elapsed} |".format(
                case_id=row.get("case_id", ""),
                source_csv=row.get("source_csv", ""),
                logN=row.get("logN", ""),
                dnum=row.get("dnum", ""),
                log_bs_slots=row.get("log_bs_slots", ""),
                level_budget_left=row.get("level_budget_left", ""),
                level_budget_right=row.get("level_budget_right", ""),
                encode_bs_fft=row.get("encode_bs_fft", ""),
                auto_load_keys=row.get("auto_load_keys", ""),
                rot_list_limit=row.get("rot_list_limit", ""),
                alloc=fmt_num(row.get("load_delta_alloc_mb")),
                ctx_cuda=fmt_num(row.get("ctx_total_known_cuda_mb")),
                enc_cache=fmt_num(row.get("ctx_encode_cache_cuda_mb")),
                rot_cuda=fmt_num(row.get("ctx_rotation_keys_cuda_mb")),
                rot_cpu=fmt_num(row.get("ctx_rotation_keys_cpu_mb")),
                elapsed=fmt_num(row.get("load_elapsed_s")),
            )
        )
    lines.append("")
    lines.append("## Top Cases By rot_total_mb")
    lines.append("")
    lines.append("| case_id | source_csv | logN | dnum | b | auto_keys | rot_limit | rot_total_mb | rot_key_count | alloc_mb |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in top_rot:
        lines.append(
            "| {case_id} | {source_csv} | {logN} | {dnum} | {log_bs_slots} | {auto_load_keys} | {rot_list_limit} | {rot_total} | {rot_key_count} | {alloc} |".format(
                case_id=row.get("case_id", ""),
                source_csv=row.get("source_csv", ""),
                logN=row.get("logN", ""),
                dnum=row.get("dnum", ""),
                log_bs_slots=row.get("log_bs_slots", ""),
                auto_load_keys=row.get("auto_load_keys", ""),
                rot_list_limit=row.get("rot_list_limit", ""),
                rot_total=fmt_num(row.get("rot_total_mb")),
                rot_key_count=row.get("rot_key_count", ""),
                alloc=fmt_num(row.get("load_delta_alloc_mb")),
            )
        )
    lines.append("")
    lines.append("## Group Summary")
    lines.append("")
    lines.append("| logN | dnum | b | lb_l | lb_r | enc_fft | auto_keys | rot_limit | cases | avg_alloc_mb | avg_ctx_cuda_mb | avg_encode_cache_mb | avg_rot_cuda_mb | avg_rot_cpu_mb | avg_elapsed_s |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in group_rows:
        lines.append(
            "| {logN} | {dnum} | {log_bs_slots} | {level_budget_left} | {level_budget_right} | {encode_bs_fft} | {auto_load_keys} | {rot_list_limit} | {cases} | {alloc} | {ctx_cuda} | {enc_cache} | {rot_cuda} | {rot_cpu} | {elapsed} |".format(
                logN=row.get("logN", ""),
                dnum=row.get("dnum", ""),
                log_bs_slots=row.get("log_bs_slots", ""),
                level_budget_left=row.get("level_budget_left", ""),
                level_budget_right=row.get("level_budget_right", ""),
                encode_bs_fft=row.get("encode_bs_fft", ""),
                auto_load_keys=row.get("auto_load_keys", ""),
                rot_list_limit=row.get("rot_list_limit", ""),
                cases=row.get("cases", ""),
                alloc=fmt_num(row.get("load_delta_alloc_mb_avg")),
                ctx_cuda=fmt_num(row.get("ctx_total_known_cuda_mb_avg")),
                enc_cache=fmt_num(row.get("ctx_encode_cache_cuda_mb_avg")),
                rot_cuda=fmt_num(row.get("ctx_rotation_keys_cuda_mb_avg")),
                rot_cpu=fmt_num(row.get("ctx_rotation_keys_cpu_mb_avg")),
                elapsed=fmt_num(row.get("load_elapsed_s_avg")),
            )
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True, help="Input sweep summary csv files")
    parser.add_argument("--output-prefix", required=True, help="Output file prefix without extension")
    args = parser.parse_args()

    input_paths = [Path(p) for p in args.inputs]
    output_prefix = Path(args.output_prefix)

    rows = read_rows(input_paths)
    ok_rows = [row for row in rows if row.get("status") == "ok"]

    combined_rows = sorted(
        rows,
        key=lambda r: (
            str(r.get("source_csv", "")),
            str(r.get("case_id", "")),
        ),
    )

    combined_fields = []
    for row in combined_rows:
        for key in row.keys():
            if key not in combined_fields:
                combined_fields.append(key)
    write_csv(output_prefix.with_suffix(".combined.csv"), combined_rows, combined_fields)

    group_keys = [
        "logN",
        "dnum",
        "log_bs_slots",
        "level_budget_left",
        "level_budget_right",
        "encode_bs_fft",
        "auto_load_keys",
        "rot_list_limit",
    ]
    group_rows = build_group_rows(ok_rows, group_keys)
    group_fields = []
    for row in group_rows:
        for key in row.keys():
            if key not in group_fields:
                group_fields.append(key)
    write_csv(output_prefix.with_suffix(".grouped.csv"), group_rows, group_fields)

    summary_md = build_markdown(rows, ok_rows, group_rows, output_prefix.name, input_paths)
    output_prefix.with_suffix(".summary.md").write_text(summary_md, encoding="utf-8")


if __name__ == "__main__":
    main()
