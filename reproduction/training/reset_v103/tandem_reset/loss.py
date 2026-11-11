import torch
import torch.nn.functional as F

TERMS=('grid','query','input','dx','dy','background')


def sample_stations(field,b):
    i,y0,y1,x0,x1,wy,wx=(b[k] for k in ('qi','y0','y1','x0','x1','wy','wx'))
    return (field[i,0,y0,x0]*(1-wy)*(1-wx)+field[i,0,y1,x0]*wy*(1-wx)
            +field[i,0,y0,x1]*(1-wy)*wx+field[i,0,y1,x1]*wy*wx)


def masks(b):
    valid=torch.isfinite(b['target']) & b['active'][:,None,None,None]
    return {'grid':valid,'query':torch.isfinite(b['query_target']) & b['active'][b['qi']],
            'input':b['input_mask'] & b['active'][:,None,None,None] & torch.isfinite(b['input_target']),
            'dx':valid[:,:,:,1:] & valid[:,:,:,:-1], 'dy':valid[:,:,1:,:] & valid[:,:,:-1,:],
            'background':b['low'] & b['active'][:,None,None,None]}


def counts(b):
    m=masks(b)
    return torch.stack([m[k].sum() for k in TERMS]).to(torch.float64)


def physical_loss(pred_delta_k,b,denominators=None,world=1,background_weight=.05):
    """All six numerators are in physical K, including first grid differences.

    For accumulation/DDP, denominators cover the entire optimizer window on ALL ranks.
    DDP's gradient average cancels the explicit world multiplier.
    """
    p=pred_delta_k.float();t=b['target'].float();m=masks(b)
    if not bool(torch.isfinite(p).all()):
        raise FloatingPointError('Model produced a non-finite physical increment')
    station=sample_stations(p,b)
    pairs={'grid':(p,t),'query':(station,b['query_target']),
           'input':(p,b['input_target']), 'dx':(p[:,:,:,1:]-p[:,:,:,:-1],t[:,:,:,1:]-t[:,:,:,:-1]),
           'dy':(p[:,:,1:,:]-p[:,:,:-1,:],t[:,:,1:,:]-t[:,:,:-1,:]),'background':(p,torch.zeros_like(p))}
    denominators=counts(b).to(p.device) if denominators is None else denominators
    values={};numerators=[]
    for i,key in enumerate(TERMS):
        pred,target=pairs[key]
        safe_p=torch.where(m[key],pred,0);safe_t=torch.where(m[key],target,0)
        summed=F.smooth_l1_loss(safe_p,safe_t,beta=1.,reduction='sum')
        numerators.append(summed.detach())
        values[key]=summed*world/denominators[i].clamp_min(1).to(summed.dtype)
    gradient=.5*(values['dx']+values['dy'])
    total=(.5*values['grid']+.25*values['query']+.1*values['input']+.1*gradient
           +background_weight*values['background'])/(.95+background_weight)
    return total,torch.stack(numerators),station
