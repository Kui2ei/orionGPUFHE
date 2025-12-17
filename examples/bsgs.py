import sys, os
sys.path.insert(0, os.path.expanduser("~/PNP/GPU-FHE"))
sys.path.append("/".join(os.getcwd().split("/")[:-1]))
sys.path.append("/".join(os.getcwd().split("/")[:-2]))
sys.path.append("/".join(os.getcwd().split("/")[:-3]))
import torch.fhe as fhe 
import numpy as np
import torch

def get_bsgs_diagonals(M, bStep, gStep):
    n = M.shape[0]
    base_diags = []
    for i in range(n):
        diag = [(M[k, (i + k) % n]) for k in range(n)]
        base_diags.append(diag)
    diagonals = []
    for j in range(gStep):
        for i in range(bStep):
            rot = (j * bStep) % n
            row = j * bStep + i
            rotated = base_diags[row][-rot:] + base_diags[row][:-rot] if rot != 0 else base_diags[row].copy()
            diagonals.append(rotated)

    return np.array(diagonals)
def eval_linear_transform(A, ct, cryptoContext,bStep,gStep):
    if ct.noise_deg > 1:
        ct= fhe.homo_ops.force_rescale(ct,1, cryptoContext)
    slots = bStep*gStep
    digits = fhe.hybrid_keyswitch.modup_to_ext(fhe.homo_ops.extract_cv(ct, 1,cryptoContext), cryptoContext)
    fastRotationExt = [] 
    
    for j in range(1, bStep):
        fastRotationExt.append(fhe.homo_ops.eval_fast_rotate(digits, ct, j,True,False, cryptoContext))
    inner_ext_copy = fhe.hybrid_keyswitch.key_switch_P_ext(ct, cryptoContext)
    result_ext = fhe.homo_ops.homo_mul_pt(inner_ext_copy, A[0], cryptoContext)
    for i in range(1, bStep):
        if i<slots:
            tmp_ext = fhe.homo_ops.homo_mul_pt(fastRotationExt[i - 1], A[i], cryptoContext)
            
            result_ext = fhe.homo_ops.homo_add(result_ext, tmp_ext, cryptoContext)
    
    inner_ext = fhe.homo_mul_scalar_int(inner_ext_copy, 0, cryptoContext)
    for j in range(1, gStep):
        inner_ext = fhe.homo_ops.homo_mul_pt(inner_ext_copy, A[bStep * j], cryptoContext)
        
        for i in range(1,bStep):
            if bStep*j+i<slots:
                tmp_ext = fhe.homo_ops.homo_mul_pt(fastRotationExt[i - 1], A[bStep * j + i], cryptoContext)
                inner_ext = fhe.homo_ops.homo_add(inner_ext, tmp_ext, cryptoContext)
        inner_ax = fhe.hybrid_keyswitch.moddown_from_ext(fhe.homo_ops.extract_cv(inner_ext, 1,cryptoContext), cryptoContext) #todo: rename to inner_Down
        inner_digits = fhe.hybrid_keyswitch.modup_to_ext(inner_ax, cryptoContext)
        tmp = fhe.homo_ops.eval_fast_rotate(inner_digits, inner_ext, bStep * j, True, False, cryptoContext)
        result_ext = fhe.homo_ops.homo_add(result_ext, tmp, cryptoContext)
    result = fhe.hybrid_keyswitch.moddown_from_ext(result_ext, cryptoContext)
    result=fhe.force_rescale(result, 1, cryptoContext)
    return result

maxLevelsRemaining = 3
logBsSlots_list = []
logN = 16
dnum = 1
dcrtBits = 52
firstMod = 55
levelBudget_list = []
rescaleTech = "FLEXIBLEAUTO"  # "FLEXIBLEAUTO"  "FIXEDMANUAL"  "FIXEDAUTO"
path = os.environ["DATA_DIR"]
secretKeyDist = "SPARSE_TERNARY"  # "SPARSE_TERNARY"  "UNIFORM_TERNARY"
device = "cpu"  # "cuda"  "cpu"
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

slots = 32
M = np.random.rand(slots, slots)
ptx = np.random.rand(slots)    
bStep=8
gStep=4
Mdiag_raw = get_bsgs_diagonals(M,bStep,gStep)
ct = openfhe_context.encrypt(ptx, cryptoContext.device, 1, 0, slots)
Mdiag = [fhe.encode(diag, "name", cryptoContext.L-ct.cur_limbs , slots, True, cryptoContext) for i, diag in enumerate(Mdiag_raw)]
ctx=eval_linear_transform(Mdiag, ct, cryptoContext,bStep, gStep)
fhe_bsgs_out = openfhe_context.decrypt(ctx)
plain_out = M @ ptx 
print("FHE BSGS output:", fhe_bsgs_out)
print("Plain matrix output:", plain_out)