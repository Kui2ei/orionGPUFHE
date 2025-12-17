import re
import sys, os
sys.path.insert(0, os.path.expanduser("~/PNP/GPU-FHE"))
sys.path.append("/".join(os.getcwd().split("/")[:-1]))
sys.path.append("/".join(os.getcwd().split("/")[:-2]))
sys.path.append("/".join(os.getcwd().split("/")[:-3]))
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.fhe as fhe

class Dimension:
    def __init__(self, kind: str, dim: int, extent: int, stride: int):
        self.kind = kind
        self.dim = dim
        self.extent = extent
        self.stride = stride
class TraversalDim:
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


tensor= torch.arange(1, 33).reshape(4, 8)
# traversal=['[0:4][1:4]',
#            '[R:4][0:4]',
#            '[1:4][G:4]',
#            '[G:4][1:4]',
#            '[1:4];[0:4]',
#            'Roll(0,1)[1:8][0:4]',
#            'Roll(0,1)[0:8][1:4]']
traversal=['Roll(0,1)[1:8][0:4]']
print("Original Tensor:")
print(tensor)
for layout in traversal:
    print(f"Layout: {layout}")
    dim=TraversalDim(layout)
    slots = dim.simulate_layout(tensor,32)
    print("After traverse:")
    print(slots)