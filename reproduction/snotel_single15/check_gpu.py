from verify_package import verify
verify()
from neural_gpu import configure,runtime_signature,torch
from common import dump,ROOT
configure();report=runtime_signature()
# A real convolution catches unsupported GPU kernels, not just driver detection.
with torch.inference_mode():
    layer=torch.nn.Conv2d(4,8,3,padding=1).to('cuda:0')
    result=layer(torch.ones(1,4,64,64,device='cuda:0'))
    torch.cuda.synchronize();assert torch.isfinite(result).all()
report['cuda_convolution_probe']='PASS'
dump(ROOT/'GPU_ENVIRONMENT.json',report)
import json
print(json.dumps(report,ensure_ascii=False,indent=2))
print('GPU check passed. This does not replace the numerical pilot.')
