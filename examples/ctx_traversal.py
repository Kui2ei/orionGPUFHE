import re
import sys, os
sys.path.insert(0, os.path.expanduser("~/PNP/GPU-FHE"))
sys.path.append("/".join(os.getcwd().split("/")[:-1]))
sys.path.append("/".join(os.getcwd().split("/")[:-2]))
sys.path.append("/".join(os.getcwd().split("/")[:-3]))
from dataclasses import dataclass
from collections import defaultdict
from typing import List, Optional, Tuple, Dict, Any
import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt
import torch
import torch.fhe as fhe
import torch.fhe.homo_ops as homo_ops

def build_moves(src_tidx2pos, dst_tidx2pos):
    moves = []
    common = set(src_tidx2pos.keys()) & set(dst_tidx2pos.keys())
    for tidx in common:
        for (sc, ss) in src_tidx2pos[tidx]:
            for (dc, ds) in dst_tidx2pos[tidx]:
                moves.append((sc, ss, dc, ds))
    return moves

def moves_to_offset_buckets_left(moves, slot_size):
    buckets = defaultdict(lambda: defaultdict(list))
    for sc, ss, dc, ds in moves:
        k = (ss - ds) % slot_size   
        buckets[(sc, dc)][k].append(ds)
    return buckets

def make_mask(slot_size, positions):
    m = np.zeros((slot_size,), dtype=np.int64)
    for p in positions:
        m[p] = 1
    return m

def compile_bsgs_from_buckets(buckets, slot_size, B):
    bsgs_plan = {}
    for (sc, dc), rbucket in buckets.items():
        M = defaultdict(dict)

        for r, dst_slots in rbucket.items():
            a = r % B
            b = r // B

            shift = (b * B) % slot_size
            dst_slots_adj = [ (ds + shift) % slot_size for ds in dst_slots ]

            M[b][a] = make_mask(slot_size, dst_slots_adj)

        bsgs_plan[(sc, dc)] = {
            "B": B,
            "M": {b: dict(a2m) for b, a2m in M.items()},
            "baby_rots": sorted({a for b in M for a in M[b] if a != 0}),
            "giant_rots": sorted({b * B for b in M if b != 0}),
        }
    return bsgs_plan

class Dimension:
    def __init__(self, kind: str, dim: int, extent: int, stride: int):
        self.kind = kind
        self.dim = dim
        self.extent = extent
        self.stride = stride
class TraversalDim:
    def __init__(self, input: str,cryptoContext,openfhe_context):
        self.vector_dims,self.slot_dims=self.parse_layout(input)
        self.cryptoContext = cryptoContext
        self.openfhe_context = openfhe_context

    def enumerate_positions(
        self, shape: Tuple[int, ...], slot_size: int
    ) -> Tuple[
        List[Tuple[Tuple[int, ...], int, int, int]],                 # pos_list
        List[List[Optional[Tuple[int, ...]]]],                        # slot_table
        Dict[Tuple[int, ...], List[Tuple[int, int]]],                 # tidx2pos
    ]:
        rank = len(shape)
        if rank == 0:
            raise ValueError("shape cannot be empty")

        # num_ct：与明文版一致，vector_dims 每一维 extent 都会展开（包含 R/G）
        num_ct = 1
        for d in self.vector_dims:
            num_ct *= d.extent
        if num_ct <= 0:
            num_ct = 1

        slot_table: List[List[Optional[Tuple[int, ...]]]] = [
            [None for _ in range(slot_size)] for _ in range(num_ct)
        ]
        pos_list: List[Tuple[Tuple[int, ...], int, int, int]] = []
        tidx2pos: Dict[Tuple[int, ...], List[Tuple[int, int]]] = defaultdict(list)

        rolls = getattr(self, "rolls", [])
        have_rolls = getattr(self, "have_rolls", False)

        slot_dim_count = len(self.slot_dims)
        slot_trav_vals = [0] * slot_dim_count

        def flat_id(tidx: Tuple[int, ...]) -> int:
            fid = 0
            mul = 1
            for k in range(rank - 1, -1, -1):
                fid += tidx[k] * mul
                mul *= shape[k]
            return fid

        def apply_roll(idx: List[int]) -> List[int]:
            if not have_rolls or not rolls:
                return idx
            idx2 = idx.copy()
            for (i, j) in rolls:
                # i,j 是 slot_dims 的索引（与你明文版一致）
                di = self.slot_dims[i]
                if di.kind == "T":
                    shift = slot_trav_vals[j]
                    idx2[di.dim] = (idx2[di.dim] + shift) % shape[di.dim]
            return idx2

        # slot 枚举：完全复刻你明文版 gap_ok/slot_trav_vals 的语义
        def enum_slots_for_one_ct(ct_id: int, base_idx: List[int], gap_ok_init: bool):
            slot_pos = 0

            def enum_slot(k: int, idx: List[int], gap_ok: bool):
                nonlocal slot_pos
                if slot_pos >= slot_size:
                    return

                if k == slot_dim_count:
                    if gap_ok:
                        idx_used = apply_roll(idx)
                        tidx = tuple(idx_used)
                        slot_table[ct_id][slot_pos] = tidx
                        tidx2pos[tidx].append((ct_id, slot_pos))
                        pos_list.append((tidx, ct_id, slot_pos, flat_id(tidx)))
                    else:
                        slot_table[ct_id][slot_pos] = None
                    slot_pos += 1
                    return

                d = self.slot_dims[k]

                if d.kind == "T":
                    for t in range(d.extent):
                        if slot_pos >= slot_size:
                            break
                        old = slot_trav_vals[k]
                        slot_trav_vals[k] = t

                        idx2 = idx.copy()
                        idx2[d.dim] = (t * d.stride) % shape[d.dim]
                        enum_slot(k + 1, idx2, gap_ok)

                        slot_trav_vals[k] = old

                elif d.kind == "R":
                    for r in range(d.extent):
                        if slot_pos >= slot_size:
                            break
                        old = slot_trav_vals[k]
                        slot_trav_vals[k] = r

                        enum_slot(k + 1, idx, gap_ok)

                        slot_trav_vals[k] = old

                elif d.kind == "G":
                    # 与你明文版一致：只有 g==0 的那条路径 gap_ok 才保持 True，其余都是填 0/空洞
                    for g in range(d.extent):
                        if slot_pos >= slot_size:
                            break
                        old = slot_trav_vals[k]
                        slot_trav_vals[k] = g

                        enum_slot(k + 1, idx, gap_ok and (g == 0))

                        slot_trav_vals[k] = old
                else:
                    raise ValueError(f"Unknown dim.kind={d.kind}")

            slot_trav_vals[:] = [0] * slot_dim_count
            enum_slot(0, base_idx, gap_ok_init)

        # vector_dims 枚举：支持 T/R/G，并保持 gap_ok 语义（与你明文版一致）
        vector_dim_count = len(self.vector_dims)

        def enum_vector(i: int, cur_idx: List[int], gap_ok: bool, ct_linear: int):
            if i == vector_dim_count:
                enum_slots_for_one_ct(ct_linear, cur_idx.copy(), gap_ok)
                return

            d = self.vector_dims[i]

            if d.kind == "T":
                for t in range(d.extent):
                    idx2 = cur_idx.copy()
                    idx2[d.dim] = (t * d.stride) % shape[d.dim]
                    enum_vector(i + 1, idx2, gap_ok, ct_linear * d.extent + t)

            elif d.kind == "R":
                # repeat：tensor index 不变，但 ct_id 会展开
                for r in range(d.extent):
                    enum_vector(i + 1, cur_idx, gap_ok, ct_linear * d.extent + r)

            elif d.kind == "G":
                # 与明文版一致：只有 g==0 保持 gap_ok
                for g in range(d.extent):
                    enum_vector(i + 1, cur_idx, gap_ok and (g == 0), ct_linear * d.extent + g)

            else:
                raise ValueError(f"Unknown vector dim.kind={d.kind}")

        enum_vector(0, [0] * rank, True, 0)
        return dict(tidx2pos)

    def compile(self,src,tensor,slot_size,B):
        src_tidx2pos = src.enumerate_positions(tensor.shape, slot_size)
        dst_tidx2pos =self.enumerate_positions(tensor.shape, slot_size)
        moves = build_moves(src_tidx2pos, dst_tidx2pos)
        buckets = moves_to_offset_buckets_left(moves, slot_size)
        bsgs_plan = compile_bsgs_from_buckets(buckets, slot_size,B)
        self.bsgs_plan=bsgs_plan
        return bsgs_plan
    
    def encode_mask(self,mask,encode_slots):
        result=homo_ops.encode(mask, "mask", 0, encode_slots, False, self.cryptoContext).deep_copy()
        return result
    
    def mul_mask(self, ctx, mask):
        result=homo_ops.homo_mul_pt(ctx, mask, self.cryptoContext).deep_copy()
        return result
    
    def _add(self, a, b):
        result=homo_ops.homo_add(a, b, self.cryptoContext).deep_copy()
        return result

    def _rot(self, ct, k: int):
        if k == 0:
            return ct
        result=homo_ops.homo_rotate(ct, k, self.cryptoContext).deep_copy()
        return result

    def simulate_layout(self, ctx, B, encode_slots, use_cache):
        src_ctxs = list(ctx) if isinstance(ctx, (list, tuple)) else [ctx]
        max_dst = -1
        for (sc, dc) in self.bsgs_plan.keys():
            max_dst = max(max_dst, dc)
        num_dst = max_dst + 1 if max_dst >= 0 else 1
        dst_ctxs = [None for _ in range(num_dst)]

        if use_cache:
            if not hasattr(self, "_mask_pt_cache"):
                self._mask_pt_cache = {}
            mask_pt_cache = self._mask_pt_cache
        else:
            mask_pt_cache = {}

        baby_cache = {}

        for (sc, dc), plan in self.bsgs_plan.items():
            ct_src = src_ctxs[sc]
            M = plan["M"]  
            for b, a2mask in M.items():
                for a in a2mask.keys():
                    if a == 0:
                        continue
                    key = (sc, a)
                    if key not in baby_cache:
                        baby_cache[key] = self._rot(ct_src, a)
            for b, a2mask in M.items():
                zeros=[0]*16
                inner=self.openfhe_context.encrypt(zeros, self.cryptoContext.device, 1, 0, slots)
                for a, mask_vec in a2mask.items():
                    ct_a = ct_src if a == 0 else baby_cache[(sc, a)]
                    cache_key = (sc, dc, b, a, encode_slots)
                    if cache_key in mask_pt_cache:
                        pt_mask = mask_pt_cache[cache_key]
                    else:
                        mask_arr = mask_vec.tolist()
                        pt_mask = self.encode_mask(mask_arr, encode_slots)
                        mask_pt_cache[cache_key] = pt_mask

                    term = self.mul_mask(ct_a, pt_mask)
                    inner = self._add(inner, term)

                rot_by = b * B
                outer = self._rot(inner, rot_by)
                dst_ctxs[dc] = outer if dst_ctxs[dc] is None else self._add(dst_ctxs[dc], outer)

        if hasattr(self, "vector_dims") and len(self.vector_dims) == 0:
            return dst_ctxs[0]
        return dst_ctxs

    def _parse_dims(self,part: str):
        part = part.replace(" ", "")
        tokens = re.findall(r"\[([^\]]+)\]", part)
        dims = []
        for tok in tokens:
            if tok.startswith("R:"):
                extent = int(tok.split(":")[1])
                dim=Dimension("R",None,extent,1)

            elif tok.startswith("G:"):
                extent = int(tok.split(":")[1])
                dim=Dimension("G",None,extent,1)

            else:
                pieces = tok.split(":")
                if len(pieces) not in (2, 3):
                    raise ValueError(f"无法解析 traversal dimension: [{tok}]")
                d = int(pieces[0])
                extent = int(pieces[1])
                stride = int(pieces[2]) if len(pieces) == 3 else 1
                dim=Dimension("T",d,extent,stride)
            dims.append(dim)
                
        return dims

    def parse_layout(self,layout: str) :
        rolls = re.findall(r"Roll\(\s*(\d+)\s*,\s*(\d+)\s*\)", layout)
        self.rolls = [(int(a), int(b)) for a, b in rolls]
        if self.rolls:
            self.have_rolls = True
        else:
            self.have_rolls = False
        layout_clean = re.sub(r"Roll\(\s*\d+\s*,\s*\d+\s*\)", "", layout).strip()
        if ";" in layout_clean:
            left, right = layout_clean.split(";", 1)
            vector_dims = self._parse_dims(left)
            slot_dims = self._parse_dims(right)
        else:
            vector_dims = []
            slot_dims = self._parse_dims(layout_clean)
        return vector_dims, slot_dims

class TraversalDim_plain:
    def __init__(self, input: str):
        self.vector_dims,self.slot_dims=self.parse_layout(input)

    def simulate_layout(self,tensor,slot_size):
        rank = tensor.ndim
        shape = tensor.shape
        base_idx = [0] * rank
        slot_dim_count=len(self.slot_dims)
        slots = np.zeros((slot_size,), dtype=np.int64)
        slot_pos = 0
        rolls = self.rolls 
        slot_trav_vals = [0] * slot_dim_count

        def apply_roll(idx):
            idx2 = idx.copy()
            for (i, j) in rolls:
                di = self.slot_dims[i]
                if di.kind == "T":
                    shift = slot_trav_vals[j]
                    idx2[di.dim] = (idx2[di.dim] + shift) % shape[di.dim]
            return idx2

        def enum_slot(j, idx, gap_ok):
            nonlocal slot_pos
            if slot_pos >= slot_size:
                return
            if j == slot_dim_count:
                if slot_pos >= slot_size:
                    return
                if gap_ok:
                    if self.have_rolls:
                        idx_used = apply_roll(idx)
                    else:
                        idx_used = idx
                    val = tensor[tuple(idx_used)]
                    slots[slot_pos] = int(val)
                else:
                    slots[slot_pos] = 0
                slot_pos += 1
                return

            d = self.slot_dims[j]
            if d.kind == "T":
                for t in range(d.extent):
                    if slot_pos >= slot_size:
                        break
                    idx2 = idx.copy()

                    old_tv = slot_trav_vals[j]
                    slot_trav_vals[j] = t

                    idx2[d.dim] = (t * d.stride) % shape[d.dim]
                    enum_slot(j + 1, idx2, gap_ok)

                    slot_trav_vals[j] = old_tv

            elif d.kind == "R":
                for r in range(d.extent):
                    if slot_pos >= slot_size:
                        break

                    old_tv = slot_trav_vals[j]
                    slot_trav_vals[j] = r

                    enum_slot(j + 1, idx, gap_ok)

                    slot_trav_vals[j] = old_tv
            else:
                for g in range(d.extent):
                    if slot_pos >= slot_size:
                        break

                    old_tv = slot_trav_vals[j]
                    slot_trav_vals[j] = g

                    enum_slot(j + 1, idx, gap_ok and (g == 0))

                    slot_trav_vals[j] = old_tv

        if self.vector_dims:
            ciphertexts = []
            vector_dim_count = len(self.vector_dims)

            def materialize_one_ciphertext(cur_idx, gap_ok_init, ct_id):
                nonlocal slots, slot_pos
                slots = np.zeros((slot_size,), dtype=np.int64)
                slot_pos = 0
                slot_trav_vals[:] = [0] * slot_dim_count
                enum_slot(0, cur_idx.copy(), gap_ok_init)
                return slots

            def enum_vector(i, cur_idx, gap_ok, ct_id):
                if i == vector_dim_count:
                    ct_slots = materialize_one_ciphertext(cur_idx, gap_ok, ct_id)
                    ciphertexts.append(ct_slots)
                    return

                d = self.vector_dims[i]
                if d.kind == "T":
                    for t in range(d.extent):
                        idx2 = cur_idx.copy()
                        idx2[d.dim] = (t * d.stride) % shape[d.dim]
                        enum_vector(i + 1, idx2, gap_ok, ct_id + [t])
                elif d.kind == "R":
                    for r in range(d.extent):
                        enum_vector(i + 1, cur_idx, gap_ok, ct_id + [r])
                else:
                    for g in range(d.extent):
                        enum_vector(i + 1, cur_idx, gap_ok and (g == 0), ct_id + [g])

            enum_vector(0, base_idx.copy(), True, [])
            ciphertexts = np.stack(ciphertexts, axis=0) if len(ciphertexts) > 0 else np.zeros((0, slot_size), dtype=np.int64)
            return ciphertexts

        enum_slot(0, base_idx.copy(), True)
        return slots
        
    def _parse_dims(self,part: str):
        """
        解析形如 [0:4], [1:8:2], [R:4], [G:2] 的序列
        """
        part = part.replace(" ", "")
        tokens = re.findall(r"\[([^\]]+)\]", part)
        dims = []
        for tok in tokens:
            if tok.startswith("R:"):
                extent = int(tok.split(":")[1])
                dim=Dimension("R",None,extent,1)

            elif tok.startswith("G:"):
                extent = int(tok.split(":")[1])
                dim=Dimension("G",None,extent,1)

            else:
                pieces = tok.split(":")
                if len(pieces) not in (2, 3):
                    raise ValueError(f"无法解析 traversal dimension: [{tok}]")
                d = int(pieces[0])
                extent = int(pieces[1])
                stride = int(pieces[2]) if len(pieces) == 3 else 1
                dim=Dimension("T",d,extent,stride)
            dims.append(dim)
                
        return dims

    def parse_layout(self,layout: str) :
        """
        解析 layout 字符串，返回 (vector_dims, slot_dims)
        """
        rolls = re.findall(r"Roll\(\s*(\d+)\s*,\s*(\d+)\s*\)", layout)
        self.rolls = [(int(a), int(b)) for a, b in rolls]
        if self.rolls:
            self.have_rolls = True
        else:
            self.have_rolls = False
        layout_clean = re.sub(r"Roll\(\s*\d+\s*,\s*\d+\s*\)", "", layout).strip()
        if ";" in layout_clean:
            left, right = layout_clean.split(";", 1)
            vector_dims = self._parse_dims(left)
            slot_dims = self._parse_dims(right)
        else:
            vector_dims = []
            slot_dims = self._parse_dims(layout_clean)
        return vector_dims, slot_dims
    def print_layout(self):
        print("Vector Dims:")
        for dim in self.vector_dims:
            print(f"  Kind: {dim.kind}, Dim: {dim.dim}, Extent: {dim.extent}, Stride: {dim.stride}")
        print("Slot Dims:")
        for dim in self.slot_dims:
            print(f"  Kind: {dim.kind}, Dim: {dim.dim}, Extent: {dim.extent}, Stride: {dim.stride}")

tensor = torch.randint(1, 100, (8, 8))
slots = 64
# traversals=['[0:4][1:4]',
#            '[R:4][0:4]',
#            '[1:4][G:4]',
#            '[G:4][1:4]',
#            '[1:4];[0:4]',
#            'Roll(0,1)[1:8][0:4]',
#            'Roll(0,1)[0:4][1:4]']
traversals=['Roll(0,1)[1:8][0:4]']
src_traversal='[0:4][1:8]'
print("Original Tensor:")
print(tensor)
maxLevelsRemaining = 3
logBsSlots_list = []
logN = 16
dnum = 1
dcrtBits = 52
firstMod = 55
levelBudget_list = []
rescaleTech = "FLEXIBLEAUTO"  
path = os.environ["DATA_DIR"]
secretKeyDist = "SPARSE_TERNARY"  
device = "cpu"  
config = torch.fhe.config.Config(AUTO_LOAD_KEYS=True,ENCODE_BS_FFT=True)
rot_list  = [i for i in range(1,33)]
cryptoContext, openfhe_context = fhe.utils.try_load_context(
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
)

src=TraversalDim(src_traversal,cryptoContext,openfhe_context)
B=math.ceil(math.sqrt(slots))

for traversal in traversals:
    print(f"Layout: {traversal}")
    dim=TraversalDim(traversal,cryptoContext,openfhe_context)
    rot=dim.compile(src,tensor,slots,B )
    ptx=tensor.flatten().numpy().tolist()
    ct = openfhe_context.encrypt(ptx, cryptoContext.device, 1, 0, slots)
    ctx=dim.simulate_layout(ct,B, slots,True)
    res=[]
    if isinstance(ctx, list):
        for i, c in enumerate(ctx):
            out = openfhe_context.decrypt(c)
            res.append(out)
    else:
        out = openfhe_context.decrypt(ctx)
        res.append(out)
    print("Decrypted Output:")
    print(res)
traversal=['Roll(0,1)[1:8][0:4]']
print("Original Tensor:")
print(tensor)
for layout in traversal:
    print(f"Layout: {layout}")
    dim=TraversalDim_plain(layout)
    plain_res = dim.simulate_layout(tensor,slots)
    print("After traverse:")
    print(plain_res)
def compare_results(homo_res, plain_res):
    """
    比较同态加密计算结果和普通计算结果是否一致。

    Args:
        homo_res (list): 包含一个或多个 torch.Tensor 的列表。
        plain_res (np.ndarray): NumPy 数组。
    """
    # 1. 从列表中提取 torch.Tensor 并转换为 NumPy 数组
    if isinstance(homo_res, list) and len(homo_res) > 0:
        # 假设当有多个密文时，明文结果也是一个二维数组
        if len(homo_res) > 1:
             # 将每个 tensor 转换为 numpy array
            homo_np_arrays = [np.round(t.numpy()).astype(np.int64) for t in homo_res]
            # 将 list of arrays 堆叠成一个 2D array
            homo_np = np.stack(homo_np_arrays)
        else: # 只有一个密文/tensor
            homo_np = np.round(homo_res[0].numpy()).astype(np.int64)
    else:
        print("错误：同态加密结果格式无法识别。")
        return

    # 2. 确保两个数组的形状一致
    if homo_np.shape != plain_res.shape:
        print(f"结果不一致：形状不同。 同态: {homo_np.shape}, 普通: {plain_res.shape}")
        return

    # 3. 逐元素比较
    are_equal = np.array_equal(homo_np, plain_res)

    if are_equal:
        print("\n✅ 结果一致")
    else:
        print("\n❌ 结果不一致")
        # 可选：打印出不匹配的位置
        diff_indices = np.where(homo_np != plain_res)
        print("不匹配的位置:", diff_indices)
        print("同态结果在不匹配位置的值:", homo_np[diff_indices])
        print("普通结果在不匹配位置的值:", plain_res[diff_indices])

compare_results(res, plain_res)