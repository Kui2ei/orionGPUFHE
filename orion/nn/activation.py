import math 
import sys, os
sys.path.insert(0, os.path.expanduser("~/PNP/GPU-FHE"))
sys.path.append("/".join(os.getcwd().split("/")[:-1]))
sys.path.append("/".join(os.getcwd().split("/")[:-2]))
sys.path.append("/".join(os.getcwd().split("/")[:-3]))
import torch.fhe as fhe
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import orion.nn as on
from orion.nn.module import Module, timer
from orion.nn.operations import Mult,Add
from orion.backend.python.tensors import CipherTensor
from orion.core import packing
class Activation(Module):
    def __init__(self, coeffs):
        super().__init__()
        self.coeffs = coeffs 
        self.output_scale = None
        self.set_depth()

    def extra_repr(self):
        return super().extra_repr() + f", degree={len(self.coeffs)-1}"
    
    def set_depth(self):
        self.depth = int(math.ceil(math.log2(len(self.coeffs))))

    def set_output_scale(self, output_scale):
        self.output_scale = output_scale

    def compile(self):
        self.poly = self.scheme.poly_evaluator.generate_monomial(self.coeffs)

    @timer
    def forward(self, x):
        if self.he_mode:
            return self.scheme.poly_evaluator.evaluate_polynomial( 
                x, self.poly, self.output_scale)
        
        # Horner's method
        out = 0
        for coeff in self.coeffs:
            out = coeff + x * out
            
        return out
    

class Quad(Module):
    def __init__(self):
        super().__init__()
        self.set_depth(1)

    def forward(self, x):
        out = x * x 
        if self.he_mode:
            out.set_scale(x.scale()) 
        return out
    

class Chebyshev(Module):
    def __init__(self, degree: int, fn, within_composite=False):
        super().__init__()
        self.degree = degree
        self.fn = fn
        self.within_composite = within_composite
        self.coeffs = None
       
        self.output_scale = None
        self.prescale = 1 
        self.constant = 0

    def extra_repr(self):
        return super().extra_repr() + f", degree={self.degree}"

    def fit(self):
        if not self.within_composite:
            center = (self.input_min + self.input_max) / 2 
            half_range = (self.input_max - self.input_min) / 2
            self.low = (center - (self.margin * half_range)).item()
            self.high = (center + (self.margin * half_range)).item()

            nodes = np.polynomial.chebyshev.chebpts1(self.degree + 1)
            if self.low < -1 or self.high > 1:
                self.prescale = 2 / (self.high - self.low) 
                self.constant = -self.prescale * (self.low + self.high) / 2 
                evals = (nodes + 1) * (self.high - self.low) / 2 + self.low
            else:
                evals = nodes
            
            evals = torch.tensor(evals)
            T = np.polynomial.Chebyshev.fit(nodes, self.fn(evals), self.degree)
            self.set_coeffs(T.coef.tolist())
            self.set_depth()

    def set_coeffs(self, coeffs):
        self.coeffs = coeffs

    def set_depth(self):
        self.depth = int(math.ceil(math.log2(self.degree+1)))
        if self.prescale != 1: # additional level needed
            self.depth += 1

    def set_output_scale(self, output_scale):
        self.output_scale = output_scale

    def compile(self):
        self.poly = self.scheme.poly_evaluator.generate_chebyshev(self.coeffs)

    @timer
    def forward(self, x):  
        if not self.he_mode:
            return self.fn(x)

        # Scale into [-1, 1] if needed.
        if not self.fused:
            if self.prescale != 1:
                x *= self.prescale 
            if self.constant != 0:
                x += self.constant

        return self.scheme.poly_evaluator.evaluate_polynomial(
            x, self.poly, self.output_scale)
    

class ELU(Chebyshev):
    def __init__(self, alpha=1.0, degree=31):
        self.alpha = alpha
        super().__init__(degree, self.fn) 
        
    def fn(self, x):
        return torch.where(x > 0, x, self.alpha * (torch.exp(x) - 1))
    

class Hardshrink(Chebyshev): 
    def __init__(self, degree=31, lambd=0.5):
        self.lambd = lambd
        super().__init__(degree, self.fn) 
    
    def fn(self, x):
        return torch.where((x > self.lambd) | (x < -self.lambd), x, torch.tensor(0.0))
    

class GELU(Chebyshev): 
    def __init__(self, degree=31):
        super().__init__(degree, self.fn) 
    
    def fn(self, x):
        return F.gelu(x)
    

class SiLU(Chebyshev):
    def __init__(self, degree=31):
        super().__init__(degree, self.fn) 

    def fn(self, x):
        return F.silu(x)
    

class Sigmoid(Chebyshev):
    def __init__(self, degree=31):
        super().__init__(degree, self.fn) 
        
    def fn(self, x):
        return F.sigmoid(x)
    

class SELU(Chebyshev):
    def __init__(self, degree=31):
        super().__init__(degree, self.fn) 
        
    def fn(self, x):
        alpha = 1.6732632423543772
        scale = 1.0507009873554805
        return scale * torch.where(x > 0, x, alpha * (torch.exp(x) - 1))
    

class Softplus(Chebyshev):
    def __init__(self, degree=31):
        super().__init__(degree, self.fn) 
        
    def fn(self, x):
        return F.softplus(x)
    

class Mish(Chebyshev):
    def __init__(self, degree=31):
        super().__init__(degree, self.fn) 
        
    def fn(self, x):
        return x * torch.tanh(F.softplus(x))
    

class _Sign(Module):
    def __init__(
        self, 
        degrees=[15,15,27],
        prec=128,
        logalpha=6,
        logerr=12,
    ):
        super().__init__()
        self.degrees = degrees
        self.prec = prec 
        self.logalpha = logalpha 
        self.logerr = logerr 
        self.mult = Mult()

        acts = []
        for i, degree in enumerate(degrees):
            is_last = (i == len(degrees) - 1)
            fn = self.fn1 if not is_last else self.fn2
            act = Chebyshev(degree, fn, within_composite=True)
            acts.append(act)
        
        self.acts = nn.Sequential(*acts)

    def extra_repr(self):
        return super().extra_repr() + f", degrees={self.degrees}"
            
    def fit(self):
        debug = self.scheme.params.get_debug_status()
        self.coeffs = self.scheme.poly_evaluator.generate_minimax_sign_coeffs(
            self.degrees, self.prec, self.logalpha, self.logerr, debug)
        
        for i, coeffs in enumerate(self.coeffs):
            self.acts[i].set_coeffs(coeffs)
            self.acts[i].set_depth()
                
    def fn1(self, x):
        return torch.where(x <= 0, torch.tensor(-1.0), torch.tensor(1.0))
    
    def fn2(self, x):
        return torch.where(x <= 0, torch.tensor(0.0), torch.tensor(1.0))

    def forward(self, x):
        if self.he_mode:
            l1 = x.level() 
            l2 = self.acts[-1].level - self.acts[-1].depth 
            
            # We'll calculate the output level of sign on the fly by 
            # comparing and taking the minimum of x and sign(x), as FHE
            # multiplication will do the same. Then, we'll set the output
            # scale of sign to be the modulus in the chain at this level.
            # This way, rescaling divides ql / ql and is exact.
            output_level = min(l1, l2)
            ql = self.scheme.encoder.get_moduli_chain()[output_level]
            self.acts[-1].set_output_scale(ql)

        # Composite polynomial evaluation
        for act in self.acts:
            x = act(x)
        return x


class ReLU(Module):
    def __init__(self, 
                 degrees=[15,15,27],
                 prec=128,
                 logalpha=6,
                 logerr=12,
    ):
        super().__init__()
        self.degrees = degrees 
        self.prec = prec 
        self.logalpha = logalpha
        self.logerr = logerr 
        self.sign = _Sign(degrees, prec, logalpha, logerr)
        self.mult1 = Mult()
        self.mult2 = Mult()

        self.prescale = 1 
        self.postscale = 1

    def extra_repr(self):
        return super().extra_repr() + f", degrees={self.degrees}"
    
    def fit(self):
        self.input_min = self.mult1.input_min 
        self.input_max = self.mult1.input_max

        absmax = max(abs(self.input_min), abs(self.input_max)) * self.margin
        if absmax > 1:
            self.postscale = int(math.ceil(absmax))
            self.prescale = 1 / self.postscale
    
    @timer
    def forward(self, x):
        x = self.mult1(x, self.prescale)
        x = self.mult2(x, self.sign(x))
        x *= self.postscale # integer mult, no level consumed
        return x
    
class _Relu(Module):
    def __init__(self, degree: int = 119,scale: int =1):
        super().__init__()
        self.degree = 115
        self.depth = 9
        self.scale=scale

    def set_scale(self, scale: int):
        self.scale = scale

    def set_depth(self):
        self.depth =9

    def fit(self):
        self.set_depth()

    @timer
    def forward(self, x):
        if not self.he_mode:
            return torch.nn.functional.relu(x)
        def relu_fn(z):
            return 0 if z < 0 else  z
        ctxs = []
        import examples.utils.approx as approx
        for ctxt in x.ids:
            result = approx.eval_chebyshev_function(
                relu_fn, ctxt, -1, 1, self.degree, self.scheme.crypto_context
            )
            ctxs.append(result)
        return CipherTensor(self.scheme, ctxs, x.shape, x.on_shape)

class newReLU(Module):
    def __init__(self):
        super().__init__()
        self.add1 = Add()
        self.prescale = 1.0
        self.postscale = 1.0
        self.relu= _Relu() 


    def fit(self):
        self.input_min = self.add1.input_min 
        self.input_max = self.add1.input_max
        absmax = max(abs(self.input_min), abs(self.input_max))* 3
        if absmax > 1:
            self.postscale = float(math.ceil(absmax))
            self.prescale = 1.0 / self.postscale
        else:
            self.postscale = 1.0
            self.prescale = 1.0
        self.relu.set_scale(1)

    @timer
    def forward(self, x):
        if not self.he_mode:
            res=self.add1(x,0)
            res= self.relu(x)
            return res
        x = x * self.prescale
        x = self.relu(x)
        res= x * self.postscale
        return res

class MYBatchNormNd(Module):    
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.fused = False
        if self.affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)
            
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))
        

    def fit(self):
        self.set_depth(3)
    
    def _check_input_dim(self, x):
        raise NotImplementedError("Subclasses must implement _check_input_dim")
        
    def init_orion_params(self):
        self.on_running_mean = self.running_mean.data.clone()
        self.on_running_var = self.running_var.data.clone()
        
        if self.affine:
            self.on_weight = self.weight.data.clone()
            self.on_bias = self.bias.data.clone()
        else:
            self.on_weight = torch.ones_like(self.on_running_mean)
            self.on_bias = torch.zeros_like(self.on_running_mean)

    def extra_repr(self):
        return super().extra_repr() + f", level={self.level}, fused={self.fused}"
                
    def compile(self, a, b, c, d):
        level = self.level
        encoder = self.scheme.encoder

        q1 = encoder.get_moduli_chain()[level]
        q2 = encoder.get_moduli_chain()[level - 1]

        self.on_running_mean_ptxt = encoder.encode(a, level=level, scale=q1)
        self.on_inv_running_std_ptxt = encoder.encode(b, level=level, scale=q1)

        if self.affine:
            self.on_weight_ptxt = encoder.encode(c, level=level-1, scale=q2)
            self.on_bias_ptxt = encoder.encode(d, level=level-1, scale=q2)

    @timer
    def forward(self, x,val):
        if not self.he_mode:
            self._check_input_dim(x)
                
        if self.training:
            exponential_average_factor = 0.0
            if self.momentum is not None:
                exponential_average_factor = self.momentum
            if self.num_batches_tracked is not None:
                self.num_batches_tracked += 1
                if self.momentum is None: 
                    exponential_average_factor = 1.0 / self.num_batches_tracked
        else:
            exponential_average_factor = 0.0

        if not self.he_mode:            
            a= torch.nn.functional.batch_norm(
                x,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                self.training,
                exponential_average_factor,
                self.eps
            )
            res=torch.mul(a,val)
            return res

        if not self.fused:
            x = x-self.on_running_mean_ptxt 
            x = x*self.on_inv_running_std_ptxt

            if self.affine:
                x = x*self.on_weight_ptxt
                x = x+self.on_bias_ptxt
        res=x*val
        return res

class MYBatchNorm2d(MYBatchNormNd):
    def _check_input_dim(self, x):
        if x.dim() != 4:
            raise ValueError(f'expected 4D input (got {x.dim()}D input)')
                
    def compile(self):
        a, b, c, d = packing.pack_bn2d(self) 
        super().compile(a, b, c, d)

class MYBatchNormNd1(Module):    
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.fused = False
        if self.affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)
            
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))
        

    def fit(self):
        self.set_depth(0)
    
    def _check_input_dim(self, x):
        raise NotImplementedError("Subclasses must implement _check_input_dim")
        
    def init_orion_params(self):
        self.on_running_mean = self.running_mean.data.clone()
        self.on_running_var = self.running_var.data.clone()
        
        if self.affine:
            self.on_weight = self.weight.data.clone()
            self.on_bias = self.bias.data.clone()
        else:
            self.on_weight = torch.ones_like(self.on_running_mean)
            self.on_bias = torch.zeros_like(self.on_running_mean)

    def extra_repr(self):
        return super().extra_repr() + f", level={self.level}, fused={self.fused}"
                
    def compile(self, a, b, c, d):
        level = self.level
        encoder = self.scheme.encoder

        q1 = encoder.get_moduli_chain()[level]
        q2 = encoder.get_moduli_chain()[level - 1]

        self.on_running_mean_ptxt = encoder.encode(a, level=level, scale=q1)
        self.on_inv_running_std_ptxt = encoder.encode(b, level=level, scale=q1)

        if self.affine:
            self.on_weight_ptxt = encoder.encode(c, level=level-1, scale=q2)
            self.on_bias_ptxt = encoder.encode(d, level=level-1, scale=q2)

    @timer
    def forward(self, x,val):
        if not self.he_mode:
            self._check_input_dim(x)
                
        if self.training:
            exponential_average_factor = 0.0
            if self.momentum is not None:
                exponential_average_factor = self.momentum
            if self.num_batches_tracked is not None:
                self.num_batches_tracked += 1
                if self.momentum is None: 
                    exponential_average_factor = 1.0 / self.num_batches_tracked
        else:
            exponential_average_factor = 0.0

        if not self.he_mode:            
            a= torch.nn.functional.batch_norm(
                x,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                self.training,
                exponential_average_factor,
                self.eps
            )
            res=torch.mul(a,val)
            return res

        if not self.fused:
            x = x-self.on_running_mean_ptxt 
            x = x*self.on_inv_running_std_ptxt

            if self.affine:
                x = x*self.on_weight_ptxt
                x = x+self.on_bias_ptxt
        res=x*val
        return res

class MYBatchNorm2d1(MYBatchNormNd1):
    def _check_input_dim(self, x):
        if x.dim() != 4:
            raise ValueError(f'expected 4D input (got {x.dim()}D input)')
                
    def compile(self):
        a, b, c, d = packing.pack_bn2d(self) 
        super().compile(a, b, c, d)
class HerPN2d(Module):

    def __init__(self, num_features, H, W):
        super().__init__()
        self.H=H
        self.W=W
        self.num_features = num_features
        self.bn0 = MYBatchNorm2d1(num_features)
        self.bn1 = MYBatchNorm2d(num_features)
        self.bn2 = MYBatchNorm2d(num_features)
        self.zeros= torch.zeros(1, num_features, H, W)
        self.ones= torch.ones(1, num_features, H, W)
        self.mult1 = Mult()
        self.mult2 = Mult()
        self.add1 = Add()
        self.add2 = Add()

    def forward(self, x):
        f = (1 / math.sqrt(2 * math.pi), 1 / 2, 1 / math.sqrt(4 * math.pi))
        if not self.he_mode:
            temp0 = self.bn0(self.ones,f[0])
            temp1 = self.bn1(x,f[1])
            temp2 = self.bn2(self.mult2((self.add1(self.mult1(x,x),-1)) , 0.7071),f[2])
            return self.add2(temp2, self.add1(temp1, temp0))
        else:
            ctx_one=self.scheme.crypto_context.openfhe_context.encrypt(self.ones.flatten().tolist(),self.scheme.crypto_context.device, 1,0, (1 << 15))
            ctx_ones=CipherTensor(self.scheme, [ctx_one], x.shape, x.shape)
            temp0 = self.bn0(ctx_ones,f[0])
            temp1 = self.bn1(x,f[1])
            temp2 = self.bn2(self.mult2((self.mult1(x,x)- ctx_ones) , 0.7071),f[2])
            return self.add2(temp2, self.add1(temp1, temp0))