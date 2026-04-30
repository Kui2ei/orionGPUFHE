import csv
import itertools
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

try:
    import numpy as np
except Exception:
    np = None


@dataclass
class Case:
    case_id: str
    logN: int
    dnum: int
    log_bs_slots: int
    level_budget_left: int
    level_budget_right: int
    encode_bs_fft: int
    no_bs: int
    auto_load_keys: int
    rot_list_limit: int


FAIL_PATTERNS = [
    ("cuda_oom", r"CUDA out of memory|out of memory"),
    ("torch_cuda_error", r"RuntimeError:.*CUDA|CUDA error"),
    ("assertion_error", r"AssertionError|Assertion failed"),
    ("timeout", r"TimeoutExpired"),
    ("keyboard_interrupt", r"KeyboardInterrupt"),
    ("missing_data_dir", r"KeyError: 'DATA_DIR'|DATA_DIR"),
    ("module_not_found", r"ModuleNotFoundError|ImportError"),
    ("signal_abort", r"SIGABRT|exit code -6|code=-6"),
]


def _parse_int_list(name: str, default_values):
    raw = os.getenv(name)
    if not raw:
        return list(default_values)
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_level_budget_pairs(name: str, default_pairs):
    raw = os.getenv(name)
    if not raw:
        return list(default_pairs)
    pairs = []
    for part in raw.split(";"):
        part = part.strip()
        if not part:
            continue
        left, right = part.split(",")
        pairs.append((int(left), int(right)))
    return pairs


def _pick_evenly(items, max_count):
    if max_count <= 0 or len(items) <= max_count:
        return items
    if max_count == 1:
        return [items[0]]
    step = (len(items) - 1) / (max_count - 1)
    indices = sorted({int(round(i * step)) for i in range(max_count)})
    picked = [items[i] for i in indices]
    # Round-based picking can produce fewer elements due to dedup; fill sequentially.
    j = 0
    while len(picked) < max_count and j < len(items):
        if items[j] not in picked:
            picked.append(items[j])
        j += 1
    return picked[:max_count]


def _parse_bool(name: str, default=False):
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _base_case_from_env():
    return {
        "logN": int(os.getenv("SWEEP_BASE_LOGN", "16")),
        "dnum": int(os.getenv("SWEEP_BASE_DNUM", "1")),
        "log_bs_slots": int(os.getenv("SWEEP_BASE_LOG_BS_SLOTS", "15")),
        "level_budget_left": int(os.getenv("SWEEP_BASE_LEVEL_BUDGET_LEFT", "5")),
        "level_budget_right": int(os.getenv("SWEEP_BASE_LEVEL_BUDGET_RIGHT", "5")),
        "encode_bs_fft": int(os.getenv("SWEEP_BASE_ENCODE_BS_FFT", "1")),
        "no_bs": int(os.getenv("SWEEP_BASE_NO_BS", "0")),
        "auto_load_keys": int(os.getenv("SWEEP_BASE_AUTO_LOAD_KEYS", "0")),
        "rot_list_limit": int(os.getenv("SWEEP_BASE_ROT_LIST_LIMIT", "30")),
    }


def _build_cases_one_variable():
    base = _base_case_from_env()
    target = os.getenv("SWEEP_ONEVAR_TARGET", "logN").strip()
    target_map = {
        "logN": _parse_int_list("SWEEP_LOGN_LIST", [14, 15, 16]),
        "dnum": _parse_int_list("SWEEP_DNUM_LIST", [1, 2]),
        "log_bs_slots": _parse_int_list("SWEEP_LOG_BS_SLOTS_LIST", [12, 13, 14, 15]),
        "level_budget_left": _parse_int_list("SWEEP_LEVEL_BUDGET_LEFT_LIST", [3, 4, 5]),
        "level_budget_right": _parse_int_list("SWEEP_LEVEL_BUDGET_RIGHT_LIST", [3, 4, 5]),
        "encode_bs_fft": _parse_int_list("SWEEP_ENCODE_BS_FFT_LIST", [0, 1]),
        "auto_load_keys": _parse_int_list("SWEEP_AUTO_LOAD_KEYS_LIST", [0]),
        "rot_list_limit": _parse_int_list("SWEEP_ROT_LIST_LIMIT_LIST", [30]),
    }

    if target == "level_budget_pair":
        pairs = _parse_level_budget_pairs("SWEEP_LEVEL_BUDGET_PAIRS", [(3, 3), (4, 4), (5, 5)])
        values = pairs
    else:
        if target not in target_map:
            raise ValueError(f"Unsupported SWEEP_ONEVAR_TARGET={target}")
        values = target_map[target]

    cases = []
    for idx, value in enumerate(values, start=1):
        cfg = dict(base)
        if target == "level_budget_pair":
            cfg["level_budget_left"], cfg["level_budget_right"] = value
        else:
            cfg[target] = value
        cases.append(Case(case_id=f"case_{idx:03d}", **cfg))
    return cases


def classify_failure(status: str, exit_code: int, text: str):
    if status == "ok":
        return ("none", "")
    if status == "timeout":
        return ("timeout", "subprocess timeout")

    for tag, pattern in FAIL_PATTERNS:
        if re.search(pattern, text, re.I | re.S):
            m = re.search(pattern, text, re.I | re.S)
            signature = m.group(0) if m else tag
            return (tag, signature[:240])

    # fallback: last non-empty line
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    signature = lines[-1][:240] if lines else f"exit_code={exit_code}"
    return ("unknown", signature)


def _regex_float(text: str, pattern: str):
    m = re.search(pattern, text, re.S)
    if not m:
        return None
    return float(m.group(1))


def _regex_int(text: str, pattern: str):
    m = re.search(pattern, text, re.S)
    if not m:
        return None
    return int(m.group(1))


def parse_log_metrics(text: str):
    return {
        "load_elapsed_s": _regex_float(text, r"\[STAGE-END\] load_fhe_context elapsed=([0-9.]+)s"),
        "load_delta_alloc_mb": _regex_float(text, r"\[STAGE-END\] load_fhe_context .*?delta_alloc=\+?([0-9.]+)MB"),
        "load_delta_reserved_mb": _regex_float(text, r"\[STAGE-END\] load_fhe_context .*?delta_reserved=\+?([0-9.]+)MB"),
        "ctx_total_known_cuda_mb": _regex_float(text, r"\[CTX-BREAKDOWN\] total_known \| ([0-9.]+) \|"),
        "ctx_total_known_cpu_mb": _regex_float(text, r"\[CTX-BREAKDOWN\] total_known \| [0-9.]+ \| ([0-9.]+)"),
        "ctx_encode_cache_cuda_mb": _regex_float(text, r"\[CTX-BREAKDOWN\] encode_cache \| ([0-9.]+) \|"),
        "ctx_rotation_keys_cuda_mb": _regex_float(text, r"\[CTX-BREAKDOWN\] rotation_keys \| ([0-9.]+) \|"),
        "ctx_rotation_keys_cpu_mb": _regex_float(text, r"\[CTX-BREAKDOWN\] rotation_keys \| [0-9.]+ \| ([0-9.]+)"),
        "ctx_workspace_outputs_cuda_mb": _regex_float(text, r"\[CTX-BREAKDOWN\] workspace_outputs \| ([0-9.]+) \|"),
        "ctx_keyswitch_mult_cuda_mb": _regex_float(text, r"\[CTX-BREAKDOWN\] keyswitch_mult \| ([0-9.]+) \|"),
        "ctx_ntt_tables_cuda_mb": _regex_float(text, r"\[CTX-BREAKDOWN\] ntt_tables \| ([0-9.]+) \|"),
        "rot_key_count": _regex_int(text, r"\[ROTKEY\] left_rot_key_map key_count=([0-9]+)"),
        "rot_total_mb": _regex_float(text, r"\[ROTKEY-MEM\] [0-9]+ \| [0-9.]+ \| [0-9.]+ \| ([0-9.]+)"),
        "ring_dim": _regex_int(text, r"ring_dim=2\^logN=([0-9]+)"),
        "ctx_logN": _regex_int(text, r"logN=([0-9]+) levels\(L\)="),
        "ctx_dnum": _regex_int(text, r"levels\(L\)=[0-9]+ K=[0-9]+ dnum=([0-9]+)"),
        "ctx_L": _regex_int(text, r"levels\(L\)=([0-9]+)"),
        "ctx_K": _regex_int(text, r"levels\(L\)=[0-9]+ K=([0-9]+)"),
    }


def write_csv(path: Path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _read_csv_rows(path: Path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_cases():
    mode = os.getenv("SWEEP_MODE", "grid").strip().lower()
    if mode in {"onevar", "one_variable", "single_variable"}:
        return _build_cases_one_variable()

    # Default range is intentionally broad for more stable fitting.
    logN_list = _parse_int_list("SWEEP_LOGN_LIST", [14, 15, 16])
    dnum_list = _parse_int_list("SWEEP_DNUM_LIST", [1, 2])
    b_list = _parse_int_list("SWEEP_LOG_BS_SLOTS_LIST", [12, 13, 14, 15])
    level_budget_pairs = _parse_level_budget_pairs("SWEEP_LEVEL_BUDGET_PAIRS", [(3, 3), (4, 4), (5, 5)])
    encode_bs_fft_list = _parse_int_list("SWEEP_ENCODE_BS_FFT_LIST", [0, 1])
    auto_load_keys_list = _parse_int_list("SWEEP_AUTO_LOAD_KEYS_LIST", [0])
    rot_list_limit_list = _parse_int_list("SWEEP_ROT_LIST_LIMIT_LIST", [30])

    default_no_bs = int(os.getenv("SWEEP_NO_BS", "0"))
    if default_no_bs != 0:
        raise ValueError("SWEEP_NO_BS defaults to 0 (BS enabled). Set 0 for this study.")

    tuples = list(itertools.product(
        logN_list,
        dnum_list,
        b_list,
        level_budget_pairs,
        encode_bs_fft_list,
        auto_load_keys_list,
        rot_list_limit_list,
    ))

    # CKKS slot count is upper-bounded by ringDim/2, i.e., 2^b <= 2^(logN-1).
    raw_count = len(tuples)
    tuples = [t for t in tuples if t[2] <= (t[0] - 1)]
    filtered_count = raw_count - len(tuples)
    if filtered_count > 0:
        print(
            f"[SWEEP] filtered_invalid_slot_cases={filtered_count} "
            f"(log_bs_slots must satisfy <= logN-1)"
        )

    max_cases = int(os.getenv("SWEEP_MAX_CASES", "48"))
    tuples = _pick_evenly(tuples, max_cases)

    cases = []
    for idx, (logN, dnum, b, (lb_l, lb_r), enc_fft, auto_keys, rot_limit) in enumerate(tuples, start=1):
        cases.append(Case(
            case_id=f"case_{idx:03d}",
            logN=logN,
            dnum=dnum,
            log_bs_slots=b,
            level_budget_left=lb_l,
            level_budget_right=lb_r,
            encode_bs_fft=enc_fft,
            no_bs=0,
            auto_load_keys=auto_keys,
            rot_list_limit=rot_limit,
        ))
    return cases


def fit_models(summary_rows, fit_summary_path: Path, fit_points_path: Path):
    ok_rows = [r for r in summary_rows if r.get("status") == "ok" and r.get("ctx_encode_cache_cuda_mb") not in (None, "")]

    fit_points = []
    for r in ok_rows:
        try:
            logN = int(r["logN"])
            dnum = int(r["dnum"])
            b = int(r["log_bs_slots"])
            enc = int(r["encode_bs_fft"])
            lb_sum = int(r["level_budget_left"]) + int(r["level_budget_right"])
            L = int(r["ctx_L"])
            K = int(r["ctx_K"])
            S = L + K
            enc_cache = float(r["ctx_encode_cache_cuda_mb"])
            fit_points.append({
                "case_id": r["case_id"],
                "logN": logN,
                "dnum": dnum,
                "b": b,
                "enc": enc,
                "lb_sum": lb_sum,
                "L": L,
                "K": K,
                "S": S,
                "N": 1 << logN,
                "encode_cache_cuda_mb": enc_cache,
            })
        except Exception:
            continue

    write_csv(
        fit_points_path,
        fit_points,
        ["case_id", "logN", "dnum", "b", "enc", "lb_sum", "L", "K", "S", "N", "encode_cache_cuda_mb"],
    )

    with fit_summary_path.open("w", encoding="utf-8") as f:
        f.write(f"ok_rows={len(ok_rows)}\n")

        if np is None:
            f.write("numpy_missing=1\n")
            return

        # Pair points: same parameters except ENCODE_BS_FFT toggled 0/1.
        index = {}
        for p in fit_points:
            key = (p["logN"], p["dnum"], p["b"], p["lb_sum"], p["L"], p["K"], p["enc"])
            index[key] = p

        pairs = []
        for p in fit_points:
            if p["enc"] != 1:
                continue
            k0 = (p["logN"], p["dnum"], p["b"], p["lb_sum"], p["L"], p["K"], 0)
            if k0 in index:
                p0 = index[k0]
                pairs.append((p, p0, p["encode_cache_cuda_mb"] - p0["encode_cache_cuda_mb"]))

        f.write(f"paired_points={len(pairs)}\n")
        f.write("paired_points_note=same(logN,dnum,b,lb_sum,L,K), only ENCODE_BS_FFT differs\n")

        if pairs:
            X = []
            y = []
            for p1, _, extra in pairs:
                scale = (p1["N"] * p1["S"]) / (1024 ** 2)
                X.append([
                    scale,
                    scale * (p1["b"] - 14),
                    scale * ((10.0 / p1["lb_sum"]) - 1.0),
                ])
                y.append(extra)
            X = np.array(X, dtype=float)
            y = np.array(y, dtype=float)
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            pred = X @ coef
            err = y - pred
            f.write(f"fft_extra_coef={coef.tolist()}\n")
            f.write(f"fft_extra_mae_mb={float(np.mean(np.abs(err))):.6f}\n")
            f.write(f"fft_extra_max_abs_err_mb={float(np.max(np.abs(err))):.6f}\n")

        # Fit non-fft encode cache baseline from enc=0 rows.
        enc0 = [p for p in fit_points if p["enc"] == 0]
        if enc0:
            X2 = []
            y2 = []
            for p in enc0:
                X2.append([
                    1.0,
                    (p["N"] * p["S"]) / (1024 ** 2),
                    (2 ** p["b"]) / 1024.0,
                    10.0 / p["lb_sum"],
                ])
                y2.append(p["encode_cache_cuda_mb"])
            X2 = np.array(X2, dtype=float)
            y2 = np.array(y2, dtype=float)
            coef2, *_ = np.linalg.lstsq(X2, y2, rcond=None)
            pred2 = X2 @ coef2
            err2 = y2 - pred2
            f.write(f"nonfft_coef={coef2.tolist()}\n")
            f.write(f"nonfft_mae_mb={float(np.mean(np.abs(err2))):.6f}\n")
            f.write(f"nonfft_max_abs_err_mb={float(np.max(np.abs(err2))):.6f}\n")


def main():
    repo_root = Path(__file__).resolve().parents[2]
    examples_dir = Path(__file__).resolve().parent
    script_path = examples_dir / "easyresnet_cuda.py"

    out_dir = examples_dir / "sweep_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    process_csv = out_dir / f"memory_sweep_process_{ts}.csv"
    summary_csv = out_dir / f"memory_sweep_summary_{ts}.csv"
    fit_points_csv = out_dir / f"memory_fit_points_{ts}.csv"
    fit_summary_txt = out_dir / f"memory_fit_summary_{ts}.txt"
    fail_summary_txt = out_dir / f"memory_fail_summary_{ts}.txt"
    fail_cases_csv = out_dir / f"memory_fail_cases_{ts}.csv"
    temp_data_root = out_dir / f"tmp_context_data_{ts}"
    temp_data_root.mkdir(parents=True, exist_ok=True)

    python_bin = os.getenv("SWEEP_PYTHON", str(repo_root / ".venv" / "bin" / "python"))
    timeout_s = int(os.getenv("SWEEP_CASE_TIMEOUT_S", "7200"))

    cases = build_cases()

    resume_summary_env = os.getenv("SWEEP_RESUME_SUMMARY", "").strip()
    process_rows = []
    summary_rows = []
    if resume_summary_env:
        resume_summary_path = Path(resume_summary_env)
        if not resume_summary_path.is_absolute():
            resume_summary_path = (examples_dir / resume_summary_path).resolve()
        if not resume_summary_path.exists():
            raise FileNotFoundError(f"SWEEP_RESUME_SUMMARY not found: {resume_summary_path}")

        resume_name = resume_summary_path.name
        m = re.match(r"memory_sweep_summary_(\d{8}_\d{6})\.csv$", resume_name)
        if not m:
            raise ValueError(
                "SWEEP_RESUME_SUMMARY must look like memory_sweep_summary_YYYYMMDD_HHMMSS.csv"
            )
        resume_ts = m.group(1)
        ts = resume_ts
        process_csv = out_dir / f"memory_sweep_process_{ts}.csv"
        summary_csv = out_dir / f"memory_sweep_summary_{ts}.csv"
        fit_points_csv = out_dir / f"memory_fit_points_{ts}.csv"
        fit_summary_txt = out_dir / f"memory_fit_summary_{ts}.txt"
        fail_summary_txt = out_dir / f"memory_fail_summary_{ts}.txt"
        fail_cases_csv = out_dir / f"memory_fail_cases_{ts}.csv"

        summary_rows = _read_csv_rows(summary_csv)
        process_rows = _read_csv_rows(process_csv)
        done_ok = {r.get("case_id") for r in summary_rows if r.get("status") == "ok"}
        old_total = len(cases)
        cases = [c for c in cases if c.case_id not in done_ok]
        print(
            f"[SWEEP] resume_from={summary_csv} done_ok={len(done_ok)} "
            f"remaining={len(cases)} total={old_total}"
        )
    print(f"[SWEEP] total_cases={len(cases)}")
    print(f"[SWEEP] process_csv={process_csv}")
    print(f"[SWEEP] summary_csv={summary_csv}")

    cudnn_lib = repo_root / ".venv" / "lib" / "python3.12" / "site-packages" / "nvidia"
    ld_paths = [
        cudnn_lib / "cudnn" / "lib",
        cudnn_lib / "cublas" / "lib",
        cudnn_lib / "cuda_runtime" / "lib",
        cudnn_lib / "cusparse" / "lib",
        cudnn_lib / "cufft" / "lib",
        cudnn_lib / "curand" / "lib",
        cudnn_lib / "cusolver" / "lib",
    ]

    for case in cases:
        start = datetime.now()
        log_path = out_dir / f"{ts}_{case.case_id}.log"
        case_data_dir = temp_data_root / case.case_id
        case_data_dir.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env.update({
            "ENABLE_TORCH_PROFILER": "0",
            "STOP_AFTER_CONTEXT": "1",
            "NO_BS": str(case.no_bs),
            "AUTO_LOAD_KEYS": str(case.auto_load_keys),
            "ENCODE_BS_FFT": str(case.encode_bs_fft),
            "LOGN": str(case.logN),
            "DNUM": str(case.dnum),
            "LOG_BS_SLOTS": str(case.log_bs_slots),
            "LEVEL_BUDGET_LEFT": str(case.level_budget_left),
            "LEVEL_BUDGET_RIGHT": str(case.level_budget_right),
            "ROT_LIST_LIMIT": str(case.rot_list_limit),
            "DATA_DIR": str(case_data_dir),
        })
        env["LD_LIBRARY_PATH"] = ":".join([str(p) for p in ld_paths] + [env.get("LD_LIBRARY_PATH", "")])

        cmd = [python_bin, str(script_path)]
        status = "ok"
        exit_code = 0
        text = ""

        try:
            completed = subprocess.run(
                cmd,
                cwd=str(repo_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
                text=True,
            )
            text = completed.stdout
            exit_code = completed.returncode
            if exit_code != 0:
                status = "failed"
        except subprocess.TimeoutExpired as e:
            status = "timeout"
            exit_code = -1
            text = e.stdout or ""
            if isinstance(text, bytes):
                text = text.decode("utf-8", errors="ignore")
        except Exception as e:
            status = "error"
            exit_code = -2
            text = str(e)

        # Context cache files are huge; remove per-case data to keep disk usage bounded.
        shutil.rmtree(case_data_dir, ignore_errors=True)

        log_path.write_text(text or "", encoding="utf-8")

        end = datetime.now()
        runtime_s = (end - start).total_seconds()

        process_rows.append({
            "case_id": case.case_id,
            "start_time": start.isoformat(),
            "end_time": end.isoformat(),
            "runtime_s": round(runtime_s, 3),
            "status": status,
            "exit_code": exit_code,
            "log_path": str(log_path),
            "cmd": " ".join(cmd),
        })

        failure_reason, failure_signature = classify_failure(status, exit_code, text)

        metrics = parse_log_metrics(text)
        summary_rows.append({
            "case_id": case.case_id,
            "status": status,
            "exit_code": exit_code,
            "runtime_s": round(runtime_s, 3),
            "log_path": str(log_path),
            "logN": case.logN,
            "dnum": case.dnum,
            "log_bs_slots": case.log_bs_slots,
            "level_budget_left": case.level_budget_left,
            "level_budget_right": case.level_budget_right,
            "encode_bs_fft": case.encode_bs_fft,
            "no_bs": case.no_bs,
            "auto_load_keys": case.auto_load_keys,
            "rot_list_limit": case.rot_list_limit,
            "failure_reason": failure_reason,
            "failure_signature": failure_signature,
            **metrics,
        })

        print(
            f"[SWEEP][{case.case_id}] status={status} code={exit_code} "
            f"logN={case.logN} dnum={case.dnum} b={case.log_bs_slots} "
            f"lb=({case.level_budget_left},{case.level_budget_right}) "
            f"enc={case.encode_bs_fft} auto={case.auto_load_keys} rt={runtime_s:.1f}s"
            + (f" fail={failure_reason}" if status != "ok" else "")
        )

        write_csv(
            process_csv,
            process_rows,
            ["case_id", "start_time", "end_time", "runtime_s", "status", "exit_code", "log_path", "cmd"],
        )

        summary_fields = [
            "case_id", "status", "exit_code", "runtime_s", "log_path",
            "logN", "dnum", "log_bs_slots", "level_budget_left", "level_budget_right",
            "encode_bs_fft", "no_bs", "auto_load_keys", "rot_list_limit",
            "failure_reason", "failure_signature",
            "load_elapsed_s", "load_delta_alloc_mb", "load_delta_reserved_mb",
            "ctx_total_known_cuda_mb", "ctx_total_known_cpu_mb", "ctx_encode_cache_cuda_mb",
            "ctx_rotation_keys_cuda_mb", "ctx_rotation_keys_cpu_mb",
            "ctx_workspace_outputs_cuda_mb", "ctx_keyswitch_mult_cuda_mb", "ctx_ntt_tables_cuda_mb",
            "rot_key_count", "rot_total_mb", "ring_dim", "ctx_logN", "ctx_dnum", "ctx_L", "ctx_K",
        ]
        write_csv(summary_csv, summary_rows, summary_fields)

    # Failure reports for direct debugging.
    fail_rows = [r for r in summary_rows if r.get("status") != "ok"]
    fail_fields = [
        "case_id", "status", "exit_code", "runtime_s", "log_path",
        "logN", "dnum", "log_bs_slots", "level_budget_left", "level_budget_right",
        "encode_bs_fft", "no_bs", "auto_load_keys", "rot_list_limit",
        "failure_reason", "failure_signature",
    ]
    write_csv(fail_cases_csv, fail_rows, fail_fields)

    reason_count = {}
    for r in fail_rows:
        key = r.get("failure_reason", "unknown")
        reason_count[key] = reason_count.get(key, 0) + 1
    with fail_summary_txt.open("w", encoding="utf-8") as f:
        f.write(f"total_cases={len(summary_rows)}\n")
        f.write(f"ok_cases={len(summary_rows)-len(fail_rows)}\n")
        f.write(f"failed_cases={len(fail_rows)}\n")
        for k in sorted(reason_count):
            f.write(f"reason[{k}]={reason_count[k]}\n")
        f.write("\n# failed_examples\n")
        for r in fail_rows[:20]:
            f.write(
                f"{r['case_id']}: reason={r.get('failure_reason')} "
                f"sig={r.get('failure_signature')} log={r.get('log_path')}\n"
            )

    fit_models(summary_rows, fit_summary_txt, fit_points_csv)
    shutil.rmtree(temp_data_root, ignore_errors=True)
    print(f"[SWEEP] done. process={process_csv}")
    print(f"[SWEEP] done. summary={summary_csv}")
    print(f"[SWEEP] done. fail_cases={fail_cases_csv}")
    print(f"[SWEEP] done. fail_summary={fail_summary_txt}")
    print(f"[SWEEP] done. fit_points={fit_points_csv}")
    print(f"[SWEEP] done. fit_summary={fit_summary_txt}")


if __name__ == "__main__":
    main()
