"""Device adapter only. Original frozen model, tensor preparation and FP32 math."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from common import *
import torch,platform,importlib.metadata as metadata

def configure(threads=4):
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    # Use explicit FP32 attention math, avoiding device-specific fused kernels.
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

def runtime_signature():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. This runner never silently falls back to CPU. Install a Blackwell-compatible CUDA 12.8 PyTorch build and check the NVIDIA driver.')
    major,minor=torch.cuda.get_device_capability(0)
    return dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),GPU=torch.cuda.get_device_name(0),compute_capability=[major,minor],
                VRAM_bytes=torch.cuda.get_device_properties(0).total_memory,
                packages={k:metadata.version(k) for k in ['numpy','scipy','pandas','netCDF4','matplotlib']},
                device='cuda:0',precision='float32',TF32=False,AMP=False,compile=False,batch_size=1,
                attention='math',deterministic=True,CUBLAS_WORKSPACE_CONFIG=os.environ['CUBLAS_WORKSPACE_CONFIG'])

class Neural:
    def __init__(self,a,threads=4):
        self.a=a;configure(threads);self.runtime=runtime_signature()
        self.contexts=[a.rt.Context(x,device='cuda:0') for x in a.items]
        self.geocache=[None]*3;self.metcache=[None]*3;self.mettime=[None]*3
        for c in self.contexts:
            assert c.experiment=='S' and c.obs_indices==[0,1,2,4] and c.terrain_n==8
            assert jhash(c.stats)==a.contract['normalization_sha256']
            assert not c.model.training and all(p.device.type=='cuda' for p in c.model.parameters())
        self.stats_hash=jhash(self.contexts[0].stats)

    def predict(self,k,sample,row,cached=True):
        c=self.contexts[k];m=c.modules
        tensors=m['data'].tensor_sample(sample,row,c.static,c.stats,c.cfg,c.experiment,c.obs_indices,c.terrain_n)
        batch=m['train'].move(m['data'].collate([tensors]),c.device)
        with torch.inference_mode():
            if not cached:y=m['train'].forward(c.model,batch)
            else:
                model=c.model
                if self.mettime[k]!=row['valid_time']:
                    self.metcache[k]=model.meteor(batch['meteor']);self.mettime[k]=row['valid_time']
                if self.geocache[k] is None:
                    self.geocache[k]=model.geography(torch.cat((batch['terrain'],batch['latlon']),1))
                b=model.observation(batch['observations'])
                features=[f(x,z,g) for f,x,z,g in zip(model.fusions,self.metcache[k],b,self.geocache[k])]
                y=model.head(model.backbone(features,batch['time']))
            delta=m['train'].physical(y,c.stats)[0,0].cpu().numpy()
        field=np.asarray(sample['background'][0]+delta,np.float32)
        assert field.shape==self.a.shape and np.isfinite(field).all()
        return field
