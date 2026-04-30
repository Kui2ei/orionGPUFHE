import torch.fhe as fhe
from torch.fhe.client.encrypt import _encrypt
import numpy as np
import torch
import os
class EasyFHEBackend:
    def __init__(self, scheme, params,crypto_context):
        self.scheme = scheme
        self.params = params
        self.crypto_context = crypto_context or scheme.crypto_context
        self.openfhe_context = self.crypto_context.openfhe_context

    def NewEvaluator(self):
        return self

    def AddRotationKey(self, amount: int):
        return self

    def Negate(self, ctxt):
        return fhe.homo_ops._cipher_neg(ctxt, self.crypto_context)
    
    def Rotate(self, ctxt, amount):
        ctxt = fhe.homo_ops.homo_rotate(ctxt, amount, self.crypto_context).deep_copy()
        return ctxt

    def RotateNew(self, ctxt, amount):
        return fhe.homo_ops.homo_rotate(ctxt, amount, self.crypto_context)

    def AddScalar(self, ctxt, scalar):
        if isinstance(scalar, float) and scalar.is_integer():
            scalar = int(scalar) 
        if isinstance(scalar, int):
            ctxt = fhe.homo_ops.homo_add_scalar_int(ctxt, scalar, self.crypto_context).deep_copy()
            return ctxt
        else:
            ctxt = fhe.homo_ops.homo_add_scalar_double(ctxt, scalar, self.crypto_context).deep_copy()
            return ctxt

    def AddScalarNew(self, ctxt, scalar):
        if isinstance(scalar, float) and scalar.is_integer():
            scalar = int(scalar) 
        if isinstance(scalar, int):
            return fhe.homo_ops.homo_add_scalar_int(ctxt, scalar, self.crypto_context)
        else:
            return fhe.homo_ops.homo_add_scalar_double(ctxt, scalar, self.crypto_context)

    def SubScalar(self, ctxt, scalar):
        if isinstance(scalar, float) and scalar.is_integer():
            scalar = int(scalar)  
        if isinstance(scalar, int):
            return fhe.homo_ops.homo_add_scalar_int(ctxt, -scalar, self.crypto_context).deep_copy()
        else:
            return fhe.homo_ops.homo_add_scalar_double(ctxt, -float(scalar), self.crypto_context).deep_copy()

    def SubScalarNew(self, ctxt, scalar):
        if isinstance(scalar, float) and scalar.is_integer():
            scalar = int(scalar)  
        if isinstance(scalar, int):
            return fhe.homo_ops.homo_add_scalar_int(ctxt, -scalar, self.crypto_context)
        else:
            return fhe.homo_ops.homo_add_scalar_double(ctxt, -float(scalar), self.crypto_context)

    def MulScalarInt(self, ctxt, scalar):
        ctxt = fhe.homo_ops.homo_mul_scalar_int(ctxt, scalar, self.crypto_context).deep_copy()
        return ctxt

    def MulScalarIntNew(self, ctxt, scalar):
        return fhe.homo_ops.homo_mul_scalar_int(ctxt, scalar, self.crypto_context)

    def MulScalarFloat(self, ctxt, scalar):
        ctxt = fhe.homo_ops.homo_mul_scalar_double(ctxt, scalar, self.crypto_context).deep_copy()
        return ctxt

    def MulScalarFloatNew(self, ctxt, scalar):
        return fhe.homo_ops.homo_mul_scalar_double(ctxt, scalar, self.crypto_context)

    def AddPlaintext(self, ctxt, ptxt):
        ctxt = fhe.homo_ops.homo_add_pt(ctxt, ptxt, self.crypto_context).deep_copy()
        return ctxt

    def AddPlaintextNew(self, ctxt, ptxt):
        return fhe.homo_ops.homo_add_pt(ctxt, ptxt, self.crypto_context)

    def SubPlaintext(self, ctxt, ptxt):
        neg_ptxt = fhe.homo_ops._cipher_neg(ptxt, self.crypto_context)
        ctxt = fhe.homo_ops.homo_add_pt(ctxt, neg_ptxt, self.crypto_context).deep_copy()
        return ctxt

    def SubPlaintextNew(self, ctxt, ptxt):
        neg_ptxt = fhe.homo_ops._cipher_neg(ptxt, self.crypto_context)
        return fhe.homo_ops.homo_add_pt(ctxt, neg_ptxt, self.crypto_context)

    def MulPlaintext(self, ctxt, ptxt):
        ctxt = fhe.homo_ops.homo_mul_pt(ctxt, ptxt, self.crypto_context).deep_copy()
        return ctxt

    def MulPlaintextNew(self, ctxt, ptxt):
        return fhe.homo_ops.homo_mul_pt(ctxt, ptxt, self.crypto_context)

    def AddCiphertext(self, ctxt0, ctxt1):
        ctxt0 = fhe.homo_ops.homo_add(ctxt0, ctxt1, self.crypto_context).deep_copy()
        return ctxt0

    def AddCiphertextNew(self, ctxt0, ctxt1):
        return fhe.homo_ops.homo_add(ctxt0, ctxt1, self.crypto_context)

    def SubCiphertext(self, ctxt0, ctxt1):
        ctxt0 = fhe.homo_ops.homo_sub(ctxt0, ctxt1, self.crypto_context).deep_copy()
        return ctxt0

    def SubCiphertextNew(self, ctxt0, ctxt1):
        return fhe.homo_ops.homo_sub(ctxt0, ctxt1, self.crypto_context)

    def MulRelinCiphertext(self, ctxt0, ctxt1):
        ctxt0 = fhe.homo_mul(ctxt0, ctxt1, self.crypto_context).deep_copy()
        return ctxt0

    def MulRelinCiphertextNew(self, ctxt0, ctxt1):
        return fhe.homo_ops.homo_mul(ctxt0, ctxt1, self.crypto_context)

    def Rescale(self, ctxt):
        ctxt = fhe.force_rescale(ctxt, 1, self.crypto_context).deep_copy()
        return ctxt

    def RescaleNew(self, ctxt):
        return fhe.homo_ops.force_rescale(ctxt, 1, self.crypto_context)

    def GetLivePlaintexts(self):
        return self

    def GetLiveCiphertexts(self):
        return self

    def NewEncryptor(self):
        return self

    def NewDecryptor(self):
        return self

    def Encrypt(self, plaintext_id):
        test_pk=self.openfhe_context.publicKey.GetKeyValue()
        pk0_np = test_pk[0]
        pk1_np = test_pk[1]
        pk0_np = np.array(pk0_np, dtype=np.uint64)
        pk1_np = np.array(pk1_np, dtype=np.uint64)
        pk0 = torch.from_numpy(pk0_np).to(self.crypto_context.device)
        pk1 = torch.from_numpy(pk1_np).to(self.crypto_context.device)
        # cipher=fhe.homo_ops.encrypt(pk0, pk1, plaintext_id, self.crypto_context.device, self.crypto_context)
        cipher=_encrypt(pk0, pk1, plaintext_id, self.crypto_context.device, self.crypto_context) #for new version only
        return cipher
    
    def Decrypt(self, ciphertext_id):
        return self.openfhe_context.decrypt(ciphertext_id)
    
    def NewBootstrapper(self,logp, slots):
        return self
    
    def Bootstrap(self, ctxt, slots):
        levelBudget_list = self.crypto_context.levelBudget_list
        output= fhe.bootstrapping.homo_bootstrap(ctxt,self.crypto_context.L, 15, levelBudget_list[0], self.crypto_context)
        return output
    
    def NewEncoder(self):
        return self
    def Encode(self,to_encode, level, scale):
        num_slots = 2**15
        return fhe.homo_ops.encode(to_encode, "name", 0, num_slots, False, self.crypto_context)

    def Decode(self,ptx):
        return self
    
    def GetModuliChain(self):
        return  self.crypto_context.moduliQ
    
    def GenerateSecretKey(self):
        return self
    
    def GenerateRelinearizationKey(self):
        return self

    def GeneratePublicKey(self):
        return self
    
    def GenerateEvaluationKeys(self):
        return self
    
    def SerializeSecretKey(self):
        return self
    
    def LoadSecretKey(self):
        return self
    
    def NewPolynomialEvaluator(self):
        return self
    
    def GenerateMonomial(self,a):
        return self
    
    def GenerateChebyshev(self,a):
        return self
    
    def EvaluatePolynomial(self,ctxt, poly, out_scale):
        return self
    
    def GenerateMinimaxSignCoeffs(self,degrees, prec, logalpha, logerr,debug):
        return self
    
    def GetPolyDepth(self, poly):
        return self
    
    def DeletePlaintext(self, idx):
        return self
    
    def GetPlaintextScale(self,a):
        return self
    
    def SetPlaintextScale(self,a, scale):
        return self

    def GetPlaintextLevel(self,a):
        return self
    
    def GetPlaintextSlots(self,a):
        return a.slots   

    def DeleteCiphertext(self, idx):
        return self
    
    def GetCiphertextScale(self,a):
        return self
    
    def SetCiphertextScale(self,a, scale):
        return self

    def GetCiphertextLevel(self,a):
        return self
    
    def GetCiphertextSlots(self,a):
        return a.slots  
    
    def GetCiphertextDegree(self,a):
        return self
    
    def NewLinearTransformEvaluator(self):
        return self
    def _bsgs_index(self, non_zero_diags, slots, n1):
        rot_n1_map = set()
        rot_n2_map = set()

        for rot in non_zero_diags:
            rot &= (slots - 1)
            idx_n1 = ((rot // n1) * n1) & (slots - 1)
            idx_n2 = rot & (n1 - 1)
            rot_n1_map.add(idx_n1)
            rot_n2_map.add(idx_n2)
        
        # Return the number of unique rotations needed
        return len(rot_n1_map)-1, len(rot_n2_map)-1

    def _find_best_bsgs_ratio(self, non_zero_diags, max_n, log_max_ratio):
        max_ratio = float(1 << log_max_ratio)
        
        n1 = 1
        while n1 < max_n:
            num_rot_n1, num_rot_n2 = self._bsgs_index(non_zero_diags, max_n, n1)
            
            # Avoid division by zero if there's only one giant step (rotation 0)
            if num_rot_n1 == 0:
                return n1

            current_ratio = float(num_rot_n2) / float(num_rot_n1)

            if current_ratio == max_ratio:
                return n1
            
            if current_ratio > max_ratio:
                return n1 // 2 if n1 > 1 else 1

            n1 <<= 1
        
        return  1
    def get_bsgs_diagonals(self,M, bStep, gStep,slots):
        res={}
        keylist=list(M.keys())   
        n =slots
        for j in range(gStep):
            for i in range(bStep):
                rot = (j * bStep) % n
                row = j * bStep + i
                if row in keylist:
                    rotated = M[row][-rot:] + M[row][:-rot] if rot != 0 else M[row].copy()
                    res[row]=rotated
        return res
    def bsgsEvaluateLinearTransform( self, A, ct, cryptoContext):
        ll=[]
        if ct.noise_deg > 1:
            ct= fhe.homo_ops.force_rescale(ct,1, cryptoContext)
        slots =  2**15
        non_zero_diags = list(A.keys())
        log_max_ratio =0
        bStep = self._find_best_bsgs_ratio(non_zero_diags, slots, log_max_ratio)
        gStep = (slots + bStep - 1) // bStep
        rotA=self.get_bsgs_diagonals(A, bStep, gStep,slots)
        rotA = {k: v for k, v in rotA.items() if any(x != 0.0 for x in v)}
        keylist=list(rotA.keys())
        if os.getenv("EASYFHE_DEBUG_BSGS_KEYS", "0") == "1":
            print(keylist)
        encoded_A = {key: fhe.encode(value, "name", cryptoContext.L-ct.cur_limbs, slots, True, cryptoContext) for key, value in rotA.items()}
        zeros=[0]*slots
        ezero=fhe.encode(zeros, "name", cryptoContext.L-ct.cur_limbs, slots, True, cryptoContext)
        digits = fhe.hybrid_keyswitch.modup_to_ext(fhe.homo_ops.extract_cv(ct, 1,cryptoContext), cryptoContext)
        fastRotationExt = [None] * (bStep)
        inner_ext_copy = fhe.hybrid_keyswitch.key_switch_P_ext(ct, cryptoContext)
        ptx_zero=fhe.homo_ops.homo_mul_pt(inner_ext_copy, ezero, cryptoContext)
        if 0 in keylist:
            result_ext = fhe.homo_ops.homo_mul_pt(inner_ext_copy, encoded_A[0], cryptoContext)
        else:
            result_ext = ptx_zero
        for i in range(1, bStep):
            if i in keylist:
                if fastRotationExt[i] is None: # 检查是否已计算
                    fastRotationExt[i] = fhe.homo_ops.eval_fast_rotate(digits, ct, i,True,False, cryptoContext)
                    norm_index = cryptoContext.norm_rot_index(i)
                tmp_ext = fhe.homo_ops.homo_mul_pt(fastRotationExt[i], encoded_A[i], cryptoContext)
                result_ext = fhe.homo_ops.homo_add(result_ext, tmp_ext, cryptoContext)
        for j in range(1, gStep):
            changed=0
            if bStep * j in keylist:
                inner_ext = fhe.homo_ops.homo_mul_pt(inner_ext_copy, encoded_A[bStep * j], cryptoContext)
                changed=1
            else:
                inner_ext = ptx_zero
            for i in range(1,bStep):
                if  bStep*j+i in keylist:
                    if fastRotationExt[i] is None: 
                        fastRotationExt[i] = fhe.homo_ops.eval_fast_rotate(digits, ct, i,True,False, cryptoContext)
                        norm_index = cryptoContext.norm_rot_index(i)
                        ll.append(norm_index)
                    tmp_ext = fhe.homo_ops.homo_mul_pt(fastRotationExt[i ], encoded_A[bStep * j + i], cryptoContext)
                    inner_ext = fhe.homo_ops.homo_add(inner_ext, tmp_ext, cryptoContext)
                    changed=1
            if changed==1:
                inner_ax = fhe.hybrid_keyswitch.moddown_from_ext(fhe.homo_ops.extract_cv(inner_ext, 1,cryptoContext), cryptoContext) #todo: rename to inner_Down
                inner_digits = fhe.hybrid_keyswitch.modup_to_ext(inner_ax, cryptoContext)
                norm_index = cryptoContext.norm_rot_index( bStep * j)
                tmp = fhe.homo_ops.eval_fast_rotate(inner_digits, inner_ext, bStep * j, True, False, cryptoContext)
                result_ext = fhe.homo_ops.homo_add(result_ext, tmp, cryptoContext)
        result = fhe.hybrid_keyswitch.moddown_from_ext(result_ext, cryptoContext)
        return result
    
    def GenerateLinearTransform(self,diags_idxs, diags_data, level, bsgs_ratio, io_mode):
        return self
    
    def GetLinearTransformRotationKeys(self, transform_id):
        return self
    
    def GenerateLinearTransformRotationKey(self, transform_id):
        return self
    
    def GenerateAndSerializeRotationKey(self, transform_id):
        return self
    
    def FreeCArray(self, transform_id):
        return self
    
    def DeleteLinearTransform(self, transform_id):
        return self
    
    def SerializeDiagonal(self, lintransf_id, diag_idx):
        return self
    
    def LoadPlaintextDiagonal(self, serial_diag, transform_id, diag_idx):
        return self
    
    def LoadRotationKey(self, serial_key, key):
        return self
    
    def RemoveRotationKeys(self):
        return self

    def RemovePlaintextDiagonals(self, transform_id):
        return self

    def NewKeyGenerator(self):
        return self

    def DeleteBootstrappers(self):
        return self

    def DeleteScheme(self):
        return self
