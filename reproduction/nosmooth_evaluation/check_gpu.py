from eval_common import *
import platform
configure('cuda:0',4)
x=torch.ones((1,1,64,64),device='cuda');m=torch.nn.Conv2d(1,4,3,padding=1).cuda()
with torch.inference_mode():y=m(x)
assert torch.isfinite(y).all();torch.cuda.synchronize()
runtime=dict(device=torch.cuda.get_device_name(0),compute_capability=list(torch.cuda.get_device_capability(0)),torch=torch.__version__,cuda=torch.version.cuda,python=platform.python_version(),VRAM_bytes=torch.cuda.get_device_properties(0).total_memory,FP32=True,AMP=False,TF32=False,compile=False)
dump(ROOT/'GPU_ENVIRONMENT.json',runtime);print(json.dumps(runtime,ensure_ascii=False,indent=2))
