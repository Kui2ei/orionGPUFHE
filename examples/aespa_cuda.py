import warnings
warnings.filterwarnings("ignore")

import os
import sys
import time
from contextlib import nullcontext

sys.path.insert(0, os.path.expanduser("~/PRNG_COMPARE/PNP/GPU-FHE"))
sys.path.append("/".join(os.getcwd().split("/")[:-1]))
sys.path.append("/".join(os.getcwd().split("/")[:-2]))
sys.path.append("/".join(os.getcwd().split("/")[:-3]))

import torch
import torch.fhe as fhe
from torch.profiler import ProfilerActivity, profile, record_function
import orion
import orion.models as models
from orion.core.utils import get_cifar_datasets
from orion.backend.python.tensors import CipherTensor


def _mb(value):
    return value / (1024 ** 2)


def _format_mb(value):
    return f"{value:.2f}MB"


def snapshot_cuda_memory(device_index=0):
    if not torch.cuda.is_available():
        return None
    torch.cuda.synchronize(device_index)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
    return {
        "allocated_mb": _mb(torch.cuda.memory_allocated(device_index)),
        "reserved_mb": _mb(torch.cuda.memory_reserved(device_index)),
        "peak_allocated_mb": _mb(torch.cuda.max_memory_allocated(device_index)),
        "peak_reserved_mb": _mb(torch.cuda.max_memory_reserved(device_index)),
        "free_mb": _mb(free_bytes),
        "total_mb": _mb(total_bytes),
    }


def print_memory_snapshot(tag, snapshot):
    if snapshot is None:
        print(f"[MEM][{tag}] CUDA not available")
        return
    print(
        f"[MEM][{tag}] "
        f"alloc={_format_mb(snapshot['allocated_mb'])} "
        f"reserved={_format_mb(snapshot['reserved_mb'])} "
        f"peak_alloc={_format_mb(snapshot['peak_allocated_mb'])} "
        f"peak_reserved={_format_mb(snapshot['peak_reserved_mb'])} "
        f"free={_format_mb(snapshot['free_mb'])} "
        f"total={_format_mb(snapshot['total_mb'])}"
    )


class StageTracker:
    def __init__(self, device_index=0):
        self.device_index = device_index
        self.results = []

    def _snapshot(self):
        return snapshot_cuda_memory(self.device_index)

    def run(self, tag, fn):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device_index)

        before = self._snapshot()
        print(f"\n[STAGE-BEGIN] {tag}")
        print_memory_snapshot(f"{tag}:before", before)
        start_time = time.time()

        result = fn()

        after = self._snapshot()
        elapsed = time.time() - start_time

        record = {
            "tag": tag,
            "elapsed_s": elapsed,
            "before": before,
            "after": after,
        }
        self.results.append(record)

        if after is None or before is None:
            print(f"[STAGE-END] {tag} elapsed={elapsed:.3f}s")
            return result

        delta_alloc = after["allocated_mb"] - before["allocated_mb"]
        delta_reserved = after["reserved_mb"] - before["reserved_mb"]
        peak_alloc_increase = after["peak_allocated_mb"] - before["allocated_mb"]
        peak_reserved_increase = after["peak_reserved_mb"] - before["reserved_mb"]

        print_memory_snapshot(f"{tag}:after", after)
        print(
            f"[STAGE-END] {tag} "
            f"elapsed={elapsed:.3f}s "
            f"delta_alloc={delta_alloc:+.2f}MB "
            f"delta_reserved={delta_reserved:+.2f}MB "
            f"peak_alloc_increase={peak_alloc_increase:+.2f}MB "
            f"peak_reserved_increase={peak_reserved_increase:+.2f}MB"
        )
        return result

    def print_summary(self):
        if not self.results:
            return

        print("\n[STAGE-SUMMARY] name | elapsed_s | alloc_before_mb | alloc_after_mb | "
              "delta_alloc_mb | peak_alloc_mb | reserved_before_mb | reserved_after_mb | "
              "delta_reserved_mb | peak_reserved_mb")
        for item in self.results:
            before = item["before"]
            after = item["after"]
            if before is None or after is None:
                print(f"[STAGE-SUMMARY] {item['tag']} | {item['elapsed_s']:.3f} | CUDA unavailable")
                continue

            print(
                f"[STAGE-SUMMARY] {item['tag']} | "
                f"{item['elapsed_s']:.3f} | "
                f"{before['allocated_mb']:.2f} | {after['allocated_mb']:.2f} | "
                f"{after['allocated_mb'] - before['allocated_mb']:+.2f} | "
                f"{after['peak_allocated_mb']:.2f} | "
                f"{before['reserved_mb']:.2f} | {after['reserved_mb']:.2f} | "
                f"{after['reserved_mb'] - before['reserved_mb']:+.2f} | "
                f"{after['peak_reserved_mb']:.2f}"
            )


def build_profiler():
    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)
    return profile(
        activities=activities,
        record_shapes=False,
        profile_memory=True,
        with_stack=False,
    )


def print_profiler_summary(profiler):
    key_avg = profiler.key_averages()

    if torch.cuda.is_available():
        self_mem_attr = "self_cuda_memory_usage"
        total_mem_attr = "cuda_memory_usage"
        device_label = "CUDA"
    else:
        self_mem_attr = "self_cpu_memory_usage"
        total_mem_attr = "cpu_memory_usage"
        device_label = "CPU"

    rows = []
    for item in key_avg:
        self_mem_bytes = int(getattr(item, self_mem_attr, 0) or 0)
        total_mem_bytes = int(getattr(item, total_mem_attr, 0) or 0)
        if self_mem_bytes == 0 and total_mem_bytes == 0:
            continue
        rows.append((self_mem_bytes, total_mem_bytes, item))

    rows.sort(key=lambda x: x[0], reverse=True)

    print(f"\n[PROFILER-MEM] Top operators by self {device_label} memory usage")
    print("[PROFILER-MEM] rank | calls | self_mem_mb | total_mem_mb | op")
    for rank, (self_mem_bytes, total_mem_bytes, item) in enumerate(rows[:20], start=1):
        print(
            f"[PROFILER-MEM] {rank:>2d} | {item.count:>5d} | "
            f"{_mb(self_mem_bytes):+9.2f} | {_mb(total_mem_bytes):+11.2f} | {item.key}"
        )

    if not rows:
        print("[PROFILER-MEM] no non-zero memory operators captured")


CONTEXT_CATEGORY_ATTRS = {
    "common_rns": [
        "primes", "barret_k", "barret_ratio", "q_mu", "moduliQ",
        "PModq", "max_int_diffs",
    ],
    "qp_special_maps": [
        "QmuplusPmu_map", "QplusP_map",
        "QbarretKplusPbarretK_map", "QbarretRatioplusPbarretRatio_map",
        "QmaxdiffplusPmaxdiff_map",
    ],
    "workspace_outputs": [
        "automorphism_transform_out", "inner_out",
        "moddown_out_ax", "moddown_out_bx", "modup_out",
        "rescale_out", "mod_raise_out", "inner_workspace",
    ],
    "modup_moddown": [
        "hat_inverse_vec_moddown", "hat_inverse_vec_shoup_moddown",
        "prod_inv_moddown", "prod_inv_shoup_moddown",
        "prod_q_i_mod_q_j_moddown", "hat_inverse_vec_modup",
        "hat_inverse_vec_shoup_modup", "prod_q_i_mod_q_j_modup",
        "q_inv_mod_q", "q_inv_mod_q_shoup",
        "qlql_inv_mod_ql_div_ql_mod_q", "qlql_inv_mod_ql_div_ql_mod_q_shoup",
    ],
    "keyswitch_mult": ["mult_swk_ax", "mult_swk_bx"],
    "ntt_tables": [
        "inverse_power_of_roots_div_two",
        "inverse_scaled_power_of_roots_div_two",
        "power_of_roots",
        "power_of_roots_shoup",
    ],
    "rotation_keys": ["left_rot_key_map", "precompute_auto_map"],
    "encode_cache": [
        "encode_values", "encode_params_ksiPows",
        "encode_params_rotGroup", "encode_bitrev_indices",
    ],
}


def tensor_storage_nbytes(tensor):
    storage = tensor.untyped_storage()
    return storage.nbytes()


def _collect_tensor_bytes(obj, device_type, seen_storages, seen_objects):
    total = 0
    if torch.is_tensor(obj):
        if obj.device.type != device_type:
            return 0
        storage = obj.untyped_storage()
        key = (
            obj.device.type,
            obj.device.index,
            storage.data_ptr(),
            storage.nbytes(),
        )
        if key in seen_storages:
            return 0
        seen_storages.add(key)
        return storage.nbytes()

    obj_id = id(obj)
    if obj_id in seen_objects:
        return 0
    seen_objects.add(obj_id)

    if isinstance(obj, dict):
        for key, value in obj.items():
            total += _collect_tensor_bytes(key, device_type, seen_storages, seen_objects)
            total += _collect_tensor_bytes(value, device_type, seen_storages, seen_objects)
        return total

    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            total += _collect_tensor_bytes(item, device_type, seen_storages, seen_objects)
        return total

    if hasattr(obj, "__dict__"):
        return _collect_tensor_bytes(vars(obj), device_type, seen_storages, seen_objects)

    return 0


def object_tensor_bytes(obj, device_type):
    return _collect_tensor_bytes(obj, device_type, set(), set())


def context_category_bytes(context, attrs, device_type):
    seen_storages = set()
    seen_objects = set()
    total = 0
    for attr in attrs:
        if not hasattr(context, attr):
            continue
        total += _collect_tensor_bytes(
            getattr(context, attr),
            device_type,
            seen_storages,
            seen_objects,
        )
    return total


def print_context_memory_breakdown(context, label="cryptoContext"):
    print(f"\n[CTX-BREAKDOWN] {label}")
    print("[CTX-BREAKDOWN] category | cuda_mb | cpu_mb")
    total_cuda = 0
    total_cpu = 0
    for category, attrs in CONTEXT_CATEGORY_ATTRS.items():
        cuda_bytes = context_category_bytes(context, attrs, "cuda")
        cpu_bytes = context_category_bytes(context, attrs, "cpu")
        total_cuda += cuda_bytes
        total_cpu += cpu_bytes
        print(
            f"[CTX-BREAKDOWN] {category} | "
            f"{_mb(cuda_bytes):.2f} | {_mb(cpu_bytes):.2f}"
        )
    print(
        f"[CTX-BREAKDOWN] total_known | "
        f"{_mb(total_cuda):.2f} | {_mb(total_cpu):.2f}"
    )


def print_context_memory_model(
    context,
    rot_list,
    logBsSlots_list,
    levelBudget_list,
    config,
):
    ring_dim = 1 << context.logN
    levels = context.L
    special_limbs = context.K
    alpha = (levels + context.dnum - 1) // context.dnum
    rot_key_count = len(getattr(context, "left_rot_key_map", {}))
    bootstrap_slots = sum(1 << slot for slot in logBsSlots_list if slot > 0)
    level_budget_sum = sum(sum(level_budget) for level_budget in levelBudget_list)

    mult_key_exact_bytes = 2 * context.dnum * (levels + special_limbs) * ring_dim * 8

    rot_key_exact_bytes = 0
    left_rot_key_map = getattr(context, "left_rot_key_map", {})
    for tensors in left_rot_key_map.values():
        for tensor in tensors:
            if torch.is_tensor(tensor):
                rot_key_exact_bytes += tensor_storage_nbytes(tensor)

    print("\n[CTX-MODEL] Approximate memory model")
    print(
        f"[CTX-MODEL] ring_dim=2^logN={ring_dim} "
        f"logN={context.logN} levels(L)={levels} K={special_limbs} "
        f"dnum={context.dnum} alpha={alpha}"
    )
    print(
        f"[CTX-MODEL] rot_list_len={len(rot_list)} "
        f"loaded_rot_keys={rot_key_count} "
        f"logBsSlots_list={logBsSlots_list} "
        f"levelBudget_list={levelBudget_list}"
    )
    print(
        "[CTX-MODEL] M_context ~= "
        "M_common(logN,L,K) + M_multswk(dnum,L,K,logN) + "
        "I(AUTO_LOAD_KEYS)*M_rotkeys(rot_list,dnum,L,K,logN) + "
        "I(ENCODE_BS_FFT)*M_bs_fft(logBsSlots_list,levelBudget_list,logN)"
    )
    print(
        f"[CTX-MODEL] M_multswk_exact = "
        f"2 * dnum * (L + K) * 2^logN * 8 bytes = {_mb(mult_key_exact_bytes):.2f}MB"
    )
    print(
        f"[CTX-MODEL] M_rotkeys_exact_current = sum(storage(left_rot_key_map)) "
        f"= {_mb(rot_key_exact_bytes):.2f}MB "
        f"(currently {'would move to CUDA' if config.AUTO_LOAD_KEYS else 'mostly stays on CPU'} "
        f"because AUTO_LOAD_KEYS={config.AUTO_LOAD_KEYS})"
    )
    print(
        f"[CTX-MODEL] Bootstrap pressure proxy = "
        f"sum(2^logBsSlots) * sum(levelBudget) = "
        f"{bootstrap_slots} * {level_budget_sum} = {bootstrap_slots * level_budget_sum}"
    )
    print(
        "[CTX-MODEL] Sensitivity: "
        "logN is exponential through 2^logN; "
        "rot_list is near-linear in rotation-key memory when AUTO_LOAD_KEYS=1; "
        "logBsSlots is exponential in bootstrap slots; "
        "levelBudget increases bootstrap depth and precompute size; "
        "dnum is near-linear in key-switch key size."
    )


def print_rotkey_memory_stats(context):
    left_rot_key_map = getattr(context, "left_rot_key_map", {})
    precompute_auto_map = getattr(context, "precompute_auto_map", {})

    rot_key_bytes = object_tensor_bytes(left_rot_key_map, "cuda") + object_tensor_bytes(left_rot_key_map, "cpu")
    precompute_bytes = object_tensor_bytes(precompute_auto_map, "cuda") + object_tensor_bytes(precompute_auto_map, "cpu")
    key_count = len(left_rot_key_map)

    avg_rot_key_mb = _mb(rot_key_bytes / key_count) if key_count else 0.0
    avg_precompute_mb = _mb(precompute_bytes / key_count) if key_count else 0.0
    avg_total_mb = _mb((rot_key_bytes + precompute_bytes) / key_count) if key_count else 0.0

    print("\n[ROTKEY-MEM] key_count | rotkeys_mb | precompute_mb | total_mb")
    print(
        f"[ROTKEY-MEM] {key_count} | {_mb(rot_key_bytes):.2f} | "
        f"{_mb(precompute_bytes):.2f} | {_mb(rot_key_bytes + precompute_bytes):.2f}"
    )
    print("[ROTKEY-MEM] avg_per_key_rot_mb | avg_per_key_precompute_mb | avg_per_key_total_mb")
    print(
        f"[ROTKEY-MEM] {avg_rot_key_mb:.2f} | {avg_precompute_mb:.4f} | {avg_total_mb:.2f}"
    )


def _tensor_nbytes_maybe(obj):
    if torch.is_tensor(obj):
        return tensor_storage_nbytes(obj)
    return 0


def print_generation_formula_breakdown(context):
    """Print formula-vs-exact bytes for memory-heavy context components."""
    N = int(getattr(context, "N", 0))
    L = int(getattr(context, "L", 0))
    K = int(getattr(context, "K", 0))
    dnum = int(getattr(context, "dnum", 0))
    alpha = int(getattr(context, "alpha", 1))

    print("\n[GEN-FORMULA] component | exact_mb | formula_mb | note")

    # keyswitch mult: two uint64 tensors with shape [dnum, L + K, N].
    mult_exact = (
        _tensor_nbytes_maybe(getattr(context, "mult_swk_ax", None))
        + _tensor_nbytes_maybe(getattr(context, "mult_swk_bx", None))
    )
    mult_formula = 2 * dnum * (L + K) * N * 8
    print(
        f"[GEN-FORMULA] keyswitch_mult | {_mb(mult_exact):.2f} | {_mb(mult_formula):.2f} | "
        f"2*dnum*(L+K)*N*8"
    )

    # rotation key map: each key stores [bx, ax], each uint64 with shape [beta, limb+K, N].
    # exact per-key formula is 2*beta*(limb+K)*N*8 bytes; beta/limb are inferred from tensor shape.
    rot_map = getattr(context, "left_rot_key_map", {})
    rot_exact = object_tensor_bytes(rot_map, "cpu") + object_tensor_bytes(rot_map, "cuda")
    rot_formula = 0
    inferred_stats = []
    for _, pair in rot_map.items():
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            continue
        bx = pair[0]
        if not torch.is_tensor(bx) or bx.ndim != 3:
            continue
        beta = int(bx.shape[0])
        limb_plus_k = int(bx.shape[1])
        limb = max(0, limb_plus_k - K)
        rot_formula += 2 * beta * (limb + K) * N * 8
        inferred_stats.append((beta, limb))

    note = "sum_k 2*beta_k*(limb_k+K)*N*8"
    if inferred_stats:
        unique_stats = sorted(set(inferred_stats))
        if len(unique_stats) == 1:
            beta0, limb0 = unique_stats[0]
            note += f" (uniform beta={beta0}, limb={limb0})"
        else:
            note += f" (mixed={len(unique_stats)} profiles)"
    print(
        f"[GEN-FORMULA] rotation_keys | {_mb(rot_exact):.2f} | {_mb(rot_formula):.2f} | {note}"
    )

    pre_map = getattr(context, "precompute_auto_map", {})
    pre_exact = object_tensor_bytes(pre_map, "cpu") + object_tensor_bytes(pre_map, "cuda")
    pre_formula = len(pre_map) * N * 4
    print(
        f"[GEN-FORMULA] precompute_auto_map | {_mb(pre_exact):.2f} | {_mb(pre_formula):.2f} | "
        f"rot_key_count*N*4 (int32)"
    )

    # NTT tables: 4 uint64 tables with shape [L+K, N].
    ntt_exact = (
        _tensor_nbytes_maybe(getattr(context, "inverse_power_of_roots_div_two", None))
        + _tensor_nbytes_maybe(getattr(context, "inverse_scaled_power_of_roots_div_two", None))
        + _tensor_nbytes_maybe(getattr(context, "power_of_roots", None))
        + _tensor_nbytes_maybe(getattr(context, "power_of_roots_shoup", None))
    )
    ntt_formula = 4 * (L + K) * N * 8
    print(
        f"[GEN-FORMULA] ntt_tables | {_mb(ntt_exact):.2f} | {_mb(ntt_formula):.2f} | "
        f"4*(L+K)*N*8"
    )

    # Encode cache is mixed structures; provide structural decomposition.
    enc = getattr(context, "encode_values", {})
    total_enc = 0
    c2s_bytes = 0
    s2c_bytes = 0
    mask_bytes = 0
    other_bytes = 0
    for key, value in enc.items():
        item_bytes = 0
        if hasattr(value, "cv"):
            for t in value.cv:
                item_bytes += _tensor_nbytes_maybe(t)
        if hasattr(value, "encoded_values"):
            item_bytes += _tensor_nbytes_maybe(value.encoded_values)
        total_enc += item_bytes
        if str(key).startswith("C2S_"):
            c2s_bytes += item_bytes
        elif str(key).startswith("S2C_"):
            s2c_bytes += item_bytes
        elif str(key).startswith("slot_conversion_mask_"):
            mask_bytes += item_bytes
        else:
            other_bytes += item_bytes

    print(
        f"[GEN-FORMULA] encode_cache_total | {_mb(total_enc):.2f} | n/a | "
        f"C2S/S2C/masks are precomputed tensors"
    )
    print(
        f"[GEN-FORMULA] encode_cache_split | c2s={_mb(c2s_bytes):.2f} "
        f"s2c={_mb(s2c_bytes):.2f} masks={_mb(mask_bytes):.2f} other={_mb(other_bytes):.2f}"
    )

    dnum_est = (L + alpha - 1) // alpha if alpha > 0 else 0
    print(
        f"[GEN-FORMULA] rule_of_thumb_rotkey_per_key_mb ~ "
        f"2*beta*(limb+K)*N*8/MB, beta≈{dnum_est} when limb≈L"
    )


def _env_int(name, default):
    value = os.getenv(name)
    return int(value) if value is not None else default


def _env_bool(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


if torch.cuda.is_available():
    # Warm up CUDA context once to reduce first-op noise.
    _ = torch.empty(1, device="cuda")
    torch.cuda.synchronize()
print_memory_snapshot("startup", snapshot_cuda_memory())

maxLevelsRemaining = _env_int("MAX_LEVELS_REMAINING", 15)
logBsSlots_list = [_env_int("LOG_BS_SLOTS", 15)]
logN = _env_int("LOGN", 16)
dnum = _env_int("DNUM", 1)
dcrtBits = _env_int("DCRT_BITS", 59)
firstMod = _env_int("FIRST_MOD", 60)
level_budget_left = _env_int("LEVEL_BUDGET_LEFT", 5)
level_budget_right = _env_int("LEVEL_BUDGET_RIGHT", 5)
levelBudget_list = [[level_budget_left, level_budget_right]]
rescaleTech = "FLEXIBLEAUTO"  # "FLEXIBLEAUTO"  "FIXEDMANUAL"  "FIXEDAUTO"
path = os.environ["DATA_DIR"]
secretKeyDist = "SPARSE_TERNARY"  # "SPARSE_TERNARY"  "UNIFORM_TERNARY"
device = "cuda"  # "cuda"  "cpu"
auto_load_keys = _env_bool("AUTO_LOAD_KEYS", False)
encode_bs_fft = _env_bool("ENCODE_BS_FFT", True)
no_bs = _env_bool("NO_BS", False)
stop_after_context = _env_bool("STOP_AFTER_CONTEXT", False)
config = torch.fhe.config.Config(AUTO_LOAD_KEYS=auto_load_keys, ENCODE_BS_FFT=encode_bs_fft)
rot_list = [i for i in range(1, 67)] + [
    94, 95, 96, 97, 126, 127, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416,
    448, 480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800, 832, 864, 896,
    928, 960, 991, 992, 993, 1008, 1012, 1016, 1020, 1023, 1024, 1088, 1152,
    1216, 1792, 1856, 1920, 1984, 2048, 2112, 2176, 2240, 2816, 2880, 2944, 3008,
    3072, 3136, 3200, 3264, 3840, 3904, 3968, 4032, 4096, 4160, 4992, 5056, 5120,
    5184, 6016, 6080, 6144, 6208, 7040, 7104, 7168, 7232, 8064, 8128, 8192, 9216,
    10240, 11264, 12288, 13312, 14336, 15360, 32752, 32756, 32760, 32764,
]
a = [1, 2, 3, 4, 5, 6, 7, 12, 16, 20, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 44, 48, 52, 56, 57, 58, 59, 60, 61, 62, 63, 65, 94, 95, 96, 97, 126, 127, 128, 192, 256, 320, 384, 448, 576, 640, 704, 768, 832, 896, 960, 991, 992, 993, 1023, 1024, 1088, 1152, 1216, 1792, 1856, 1920, 1984, 2048, 2112, 2176, 2240, 2816, 2880, 2944, 3008, 3072, 3136, 3200, 3264, 3840, 3904, 3968, 4032, 4160, 4992, 5056, 5120, 5184, 6016, 6080, 6144, 6208, 7040, 7104, 7168, 7232, 8064, 8128, 9216, 10240, 11264, 13312, 14336, 15360]
rot_list = a
rot_list_limit = _env_int("ROT_LIST_LIMIT", len(rot_list))
rot_list = rot_list[: max(1, min(rot_list_limit, len(rot_list)))]

if no_bs:
    logBsSlots_list = [0]
    levelBudget_list = [[0, 0]]

tracker = StageTracker()
profiler_enabled = os.getenv("ENABLE_TORCH_PROFILER", "1") == "1"
profiler_context = build_profiler() if profiler_enabled else nullcontext()

with profiler_context as prof:
    def profiled_stage(tag, fn):
        context = record_function(tag) if profiler_enabled else nullcontext()
        with context:
            return tracker.run(tag, fn)

    cryptoContext, openfhe_context = profiled_stage(
        "load_fhe_context",
        lambda: fhe.utils.try_load_context(
            int(maxLevelsRemaining),
            rot_list,
            logBsSlots_list,
            int(logN),
            int(dnum),
            int(dcrtBits),
            int(firstMod),
            levelBudget_list,
            secretKeyDist,
            rescaleTech,
            device,
            save_dir=path,
            config=config,
        ),
    )

    left_rot_key_map = getattr(cryptoContext, "left_rot_key_map", None)
    if isinstance(left_rot_key_map, dict):
        rot_keys = sorted(left_rot_key_map.keys())
        print(f"[ROTKEY] left_rot_key_map key_count={len(rot_keys)}")
        print(f"[ROTKEY] left_rot_key_map keys={rot_keys}")
    else:
        print("[ROTKEY] cryptoContext.left_rot_key_map not found or not a dict")

    # time.sleep(10000)
    cryptoContext.levelBudget_list = levelBudget_list
    cryptoContext.openfhe_context = openfhe_context
    torch.manual_seed(42)
    print_context_memory_breakdown(cryptoContext)
    print_context_memory_model(
        cryptoContext,
        rot_list=rot_list,
        logBsSlots_list=logBsSlots_list,
        levelBudget_list=levelBudget_list,
        config=config,
    )
    print_rotkey_memory_stats(cryptoContext)
    print_generation_formula_breakdown(cryptoContext)

    if stop_after_context:
        print("[RUN] STOP_AFTER_CONTEXT=1, skipping model compile/inference stages")
        conv_outlink1_flat = None
        out_fhe_conv_dec_flat = None
        true_label = None
    else:

        scheme = profiled_stage(
            "init_orion_scheme",
            lambda: orion.init_scheme(
                os.path.expanduser("~/PRNG_COMPARE/PNP/Orion-GPUFHE/configs/easyres.yml"),
                cryptoContext,
            ),
        )

        trainloader, testloader = get_cifar_datasets(
            data_dir=os.path.expanduser("~/PRNG_COMPARE/PNP/Orion-GPUFHE/data"),
            batch_size=1,
        )
        data_iter = iter(testloader)
        WEIGHTS_PATH = os.path.expanduser(
            "~/PRNG_COMPARE/PNP/Orion-GPUFHE/examples/resnet20_cifar10_weights.pth"
        )
        net = models.myaespaResNet20()

        def _load_weights():
            state_dict = torch.load(WEIGHTS_PATH, map_location=torch.device("cuda:0"))
            net.load_state_dict(state_dict)
            del state_dict

        profiled_stage("load_weights", _load_weights)

        print("Weights loaded successfully onto GPU.")
        cifar10_classes = (
            "plane", "car", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck",
        )

        first_img, true_label = next(data_iter)
        inp = first_img

        def _encrypt_input():
            flat_img = first_img.flatten()
            padded_inp = torch.zeros(1 << 15, dtype=flat_img.dtype)
            padded_inp[:flat_img.numel()] = flat_img
            ctx = openfhe_context.encrypt(
                padded_inp.tolist(),
                cryptoContext.device,
                1,
                0,
                (1 << 15),
            )
            return CipherTensor(scheme, [ctx], inp.shape, inp.shape)

        vec_ctxt = profiled_stage("encrypt_input", _encrypt_input)

        def _fit_and_plain_forward():
            orion.fit(net, inp)
            net.eval()
            conv_out_link1 = net(inp)
            return conv_out_link1.flatten()

        conv_outlink1_flat = profiled_stage("fit_and_plain_forward", _fit_and_plain_forward)

        profiled_stage("compile_he", lambda: orion.compile(net))
        profiled_stage("switch_he_mode", lambda: net.he())
        output = profiled_stage("he_forward", lambda: net(vec_ctxt))

        def _decrypt_output():
            out_fhe_conv_dec = output.decrypt()[0]
            return out_fhe_conv_dec.flatten()

        out_fhe_conv_dec_flat = profiled_stage("decrypt_output", _decrypt_output)

if out_fhe_conv_dec_flat is not None and conv_outlink1_flat is not None:
    print("Label Prediction:")

    predicted_label_fhe = torch.argmax(out_fhe_conv_dec_flat).item()
    predicted_label_clear = torch.argmax(conv_outlink1_flat).item()
    true_label_val = true_label.item()

    if predicted_label_fhe == predicted_label_clear:
        print("FHE Prediction is CORRECT!")
    else:
        print("FHE Prediction is INCORRECT.")

tracker.print_summary()
print_memory_snapshot("final", snapshot_cuda_memory())
if profiler_enabled:
    print_profiler_summary(prof)
