"""Utilities to extract required BSGS rotation key indices for linear transforms.

This module does not depend on ciphertext objects. It only inspects diagonal layout
and mirrors the key-index selection behavior in EasyFHEBackend.bsgsEvaluateLinearTransform.
"""

from typing import Callable, Dict, List, Sequence


def _bsgs_index(non_zero_diags: Sequence[int], slots: int, n1: int) -> tuple[int, int]:
    rot_n1_map = set()
    rot_n2_map = set()

    for rot in non_zero_diags:
        rot &= (slots - 1)
        idx_n1 = ((rot // n1) * n1) & (slots - 1)
        idx_n2 = rot & (n1 - 1)
        rot_n1_map.add(idx_n1)
        rot_n2_map.add(idx_n2)

    return len(rot_n1_map) - 1, len(rot_n2_map) - 1


def find_best_bsgs_ratio(non_zero_diags: Sequence[int], max_n: int, log_max_ratio: int = 0) -> int:
    max_ratio = float(1 << log_max_ratio)

    n1 = 1
    while n1 < max_n:
        num_rot_n1, num_rot_n2 = _bsgs_index(non_zero_diags, max_n, n1)

        if num_rot_n1 == 0:
            return n1

        current_ratio = float(num_rot_n2) / float(num_rot_n1)

        if current_ratio == max_ratio:
            return n1

        if current_ratio > max_ratio:
            return n1 // 2 if n1 > 1 else 1

        n1 <<= 1

    return 1


def get_bsgs_diagonals(matrix_diags: Dict[int, List[float]], b_step: int, g_step: int, slots: int) -> Dict[int, List[float]]:
    res: Dict[int, List[float]] = {}
    keyset = set(matrix_diags.keys())

    for j in range(g_step):
        for i in range(b_step):
            rot = (j * b_step) % slots
            row = j * b_step + i
            if row in keyset:
                row_data = matrix_diags[row]
                rotated = row_data[-rot:] + row_data[:-rot] if rot != 0 else row_data.copy()
                res[row] = rotated

    return res


def collect_bsgs_linear_rot_key_indices(
    A: Dict[int, List[float]],
    norm_rot_index: Callable[[int], int],
    slots: int = 2**15,
    log_max_ratio: int = 0,
) -> Dict[str, object]:
    """Collect normalized rotation key indices required by BSGS linear transform.

    Args:
        A: diagonal map. key is diagonal index, value is the diagonal vector.
        norm_rot_index: function that maps rotation amount -> normalized key index,
            e.g. cryptoContext.norm_rot_index.
        slots: slot count used by linear transform.
        log_max_ratio: same meaning as in _find_best_bsgs_ratio.

    Returns:
        dict with bStep/gStep and sorted required normalized indices.
    """
    if slots <= 0 or (slots & (slots - 1)) != 0:
        raise ValueError("slots must be a positive power of two")

    non_zero_diags = list(A.keys())
    b_step = find_best_bsgs_ratio(non_zero_diags, slots, log_max_ratio)
    g_step = (slots + b_step - 1) // b_step

    rotA = get_bsgs_diagonals(A, b_step, g_step, slots)
    rotA = {k: v for k, v in rotA.items() if any(x != 0.0 for x in v)}
    keyset = set(rotA.keys())

    required_norm_indices = set()

    for i in range(1, b_step):
        if i in keyset:
            required_norm_indices.add(int(norm_rot_index(i)))

    for j in range(1, g_step):
        changed = (b_step * j) in keyset

        for i in range(1, b_step):
            if (b_step * j + i) in keyset:
                required_norm_indices.add(int(norm_rot_index(i)))
                changed = True

        if changed:
            required_norm_indices.add(int(norm_rot_index(b_step * j)))

    return {
        "slots": slots,
        "log_max_ratio": log_max_ratio,
        "bStep": b_step,
        "gStep": g_step,
        "required_norm_indices": sorted(required_norm_indices),
    }
