import warnings
warnings.filterwarnings("ignore")
import sys, os


class _FilteredStream:
    def __init__(self, stream, suppress_substrings):
        self._stream = stream
        self._suppress = suppress_substrings

    def write(self, data):
        if any(s in data for s in self._suppress):
            for s in self._suppress:
                data = data.replace(s, "")
            if data == "":
                return 0
        return self._stream.write(data)

    def flush(self):
        return self._stream.flush()

    def isatty(self):
        return self._stream.isatty()

    def __getattr__(self, name):
        return getattr(self._stream, name)


_SUPPRESS_LOGS = ["AVX512 not enabled!\n", "AVX512 not enabled!"]
sys.stdout = _FilteredStream(sys.stdout, _SUPPRESS_LOGS)
sys.stderr = _FilteredStream(sys.stderr, _SUPPRESS_LOGS)
sys.path.insert(0, os.path.expanduser("~/PRNG_COMPARE/PNP/GPU-FHE"))
sys.path.append("/".join(os.getcwd().split("/")[:-1]))
sys.path.append("/".join(os.getcwd().split("/")[:-2]))
sys.path.append("/".join(os.getcwd().split("/")[:-3]))
import torch.fhe as fhe 
import orion
import time
import orion.models as models
import torch
from orion.core.utils import (get_cifar_datasets)
from orion.backend.python.tensors import  CipherTensor
maxLevelsRemaining = 15
logBsSlots_list = [15]
logN = 16
dnum = 1
dcrtBits = 59
firstMod = 60
levelBudget_list = [[5,5]]
no_bs = os.getenv("NO_BS", "0") == "1"
if no_bs:
    logBsSlots_list = [0]
    levelBudget_list = [[0, 0]]
rescaleTech = "FLEXIBLEAUTO"  # "FLEXIBLEAUTO"  "FIXEDMANUAL"  "FIXEDAUTO"
path = os.environ["DATA_DIR"]
secretKeyDist = "SPARSE_TERNARY"  # "SPARSE_TERNARY"  "UNIFORM_TERNARY"
device = "cpu"  # "cuda"  "cpu"
config = torch.fhe.config.Config(AUTO_LOAD_KEYS=False,ENCODE_BS_FFT=True)
rot_list = [i for i in range(1,67)]+ [ 94, 95, 96, 97, 126, 127,128, 160,192,224, 256,  288, 320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800, 832, 864, 896, 928, 960, 991, 992, 993, 1008,  1012, 1016, 1020,1023, 1024, 1088, 1152, 1216, 1792, 1856, 1920, 1984, 2048, 2112, 2176, 2240, 2816, 2880, 2944, 3008, 3072, 3136, 3200, 3264, 3840, 3904, 3968, 4032, 4096, 4160, 4992, 5056, 5120, 5184, 6016, 6080, 6144, 6208, 7040, 7104, 7168, 7232, 8064, 8128, 8192, 9216, 10240, 11264, 12288, 13312, 14336, 15360, 32752, 32760,32756, 32760, 32764]
cryptoContext,openfhe_context = fhe.utils.try_load_context(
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
cryptoContext.levelBudget_list=levelBudget_list
cryptoContext.openfhe_context=openfhe_context
torch.manual_seed(42)
start=time.time()
scheme = orion.init_scheme(os.path.expanduser("~/PRNG_COMPARE/PNP/Orion-GPUFHE/configs/easyres.yml"), cryptoContext)
trainloader, testloader = get_cifar_datasets(data_dir=os.path.expanduser("~/Orion-GPUFHE/data"), batch_size=1)
data_iter = iter(testloader)
WEIGHTS_PATH = os.path.expanduser("~/PRNG_COMPARE/PNP/Orion-GPUFHE/examples/resnet20_cifar10_weights.pth")
net = models.myResNet20()
print(f"Loading trained weights from: {WEIGHTS_PATH}")
state_dict = torch.load(WEIGHTS_PATH, map_location=torch.device('cpu'))
net.load_state_dict(state_dict)
print("Weights loaded successfully onto CPU.")
num_samples = 50
cifar10_classes = ('plane', 'car', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck')
correct_fhe = 0
correct_plain = 0
correct_match = 0
first_img, true_label = next(data_iter)
inp = first_img 

flat_img = first_img.flatten()
padded_inp = torch.zeros(1 << 15, dtype=flat_img.dtype)
padded_inp[:flat_img.numel()] = flat_img
ctx = openfhe_context.encrypt(padded_inp.tolist(),cryptoContext.device, 1,0, (1 << 15))
vec_ctxt=CipherTensor(scheme, [ctx], inp.shape, inp.shape)

orion.fit(net, inp)
net.eval()
conv_out_link1 = net(inp)
conv_outlink1_flat = conv_out_link1.flatten()

orion.compile(net)

net.he()
output=net(vec_ctxt)
out_fhe_conv_dec=output.decrypt()[0]
end=time.time()
print(f"Time taken for FHE inference: {end - start} seconds")
out_fhe_conv_dec_flat = out_fhe_conv_dec.flatten()

print("Label Prediction:")

predicted_label_fhe = torch.argmax(out_fhe_conv_dec_flat).item()

predicted_label_clear = torch.argmax(conv_outlink1_flat).item()

true_label_val = true_label.item()

print(f"True Label:      {true_label_val} ({cifar10_classes[true_label_val]})")
print(f"Plaintext Pred:  {predicted_label_clear} ({cifar10_classes[predicted_label_clear]})")
print(f"FHE Pred:        {predicted_label_fhe} ({cifar10_classes[predicted_label_fhe]})")

if predicted_label_fhe == predicted_label_clear:
    print("FHE Prediction is CORRECT!")
else:
    print("FHE Prediction is INCORRECT.")
print("-" * 50)

for i in range(num_samples):
    first_img, true_label = next(data_iter)
    inp = first_img 
    flat_img = first_img.flatten()
    padded_inp = torch.zeros(1 << 15, dtype=flat_img.dtype)
    padded_inp[:flat_img.numel()] = flat_img
    ctx = openfhe_context.encrypt(padded_inp.tolist(),cryptoContext.device, 1,0, (1 << 15))
    vec_ctxt=CipherTensor(scheme, [ctx], inp.shape, inp.shape)
    net.eval()
    conv_out_link1 = net(inp)
    conv_outlink1_flat = conv_out_link1.flatten()
    net.he()
    output=net(vec_ctxt)
    out_fhe_conv_dec=output.decrypt()[0]
    out_fhe_conv_dec_flat = out_fhe_conv_dec.flatten()

    print("Label Prediction:")

    predicted_label_fhe = torch.argmax(out_fhe_conv_dec_flat).item()

    predicted_label_clear = torch.argmax(conv_outlink1_flat).item()

    true_label_val = true_label.item()

    print(f"True Label:      {true_label_val} ({cifar10_classes[true_label_val]})")
    print(f"Plaintext Pred:  {predicted_label_clear} ({cifar10_classes[predicted_label_clear]})")
    print(f"FHE Pred:        {predicted_label_fhe} ({cifar10_classes[predicted_label_fhe]})")

    if predicted_label_fhe == true_label_val:
        correct_fhe += 1
        print("FHE Prediction is CORRECT!")
    else:
        print("FHE Prediction is INCORRECT.")
    if predicted_label_clear== true_label_val:
        correct_plain += 1
    if predicted_label_clear== predicted_label_fhe:
        correct_match += 1
    print("-" * 50)
print(f"FHE Accuracy on {num_samples} samples:    {correct_fhe}/{num_samples}")
print(f"Plaintext Accuracy on {num_samples} samples:    {correct_plain}/{num_samples}")
print(f"FHE and Plaintext Prediction Match on {num_samples} samples:    {correct_match}/{num_samples}")