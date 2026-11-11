"""Record the B_inSample network profile on its physical validation sample."""
import argparse
import torch
from .common import load_config, write_json
from .data import AnalysisDataset, collate
from .model import AnalysisModel, experiment_spec
from .train import forward, move


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('config','cache','output'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--device',default='cpu');args=parser.parse_args()
    data=AnalysisDataset(args.cache,'val',load_config(args.config),'B_inSample')
    spec,_=experiment_spec('B_inSample');device=torch.device(args.device)
    model=AnalysisModel(**spec).to(device).eval();batch=move(collate([data[0]]),device)
    activities=[torch.profiler.ProfilerActivity.CPU]
    if device.type=='cuda':
        activities.append(torch.profiler.ProfilerActivity.CUDA);torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(),torch.profiler.profile(activities=activities,with_flops=True) as profile:
        output=forward(model,batch)
    result={'experiment':'B_inSample','parameters':sum(p.numel() for p in model.parameters()),
            'model_spec':spec,'profiled_supported_operator_FLOPs':sum(item.flops for item in profile.key_averages()),
            'grid_shape':list(output.shape[-2:]),'FLOPs_scope':'one eager FP32 forward, batch=1, supported operators only',
            'forward_peak_cuda_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else None}
    write_json(args.output,result);print(result)


if __name__=='__main__':main()
