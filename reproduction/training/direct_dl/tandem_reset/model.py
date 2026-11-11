import torch
from torch import nn
from .vendor.models.tandem import PyramidEncoder, SharedBackbone, Stage1Model
from .vendor.models.blocks_source import CrossGatedFusion, ConvGNAct


class AnalysisModel(nn.Module):
    def __init__(self, meteor_channels=1, obs_channels=8, terrain_channels=8,
                 channels=(64,128,256,512), branch_channels=(32,64,128,256),
                 attention_heads=8, attention_window=8):
        super().__init__()
        self.meteor=PyramidEncoder(meteor_channels,branch_channels,0.)
        self.observation=PyramidEncoder(obs_channels,branch_channels,0.)
        self.geography=PyramidEncoder(terrain_channels+2,branch_channels,0.)
        self.fusions=nn.ModuleList(CrossGatedFusion(b,c) for b,c in zip(branch_channels,channels))
        self.backbone=SharedBackbone(channels,6,attention_heads,attention_window,0.)
        self.head=nn.Sequential(ConvGNAct(channels[0],channels[0]),nn.Conv2d(channels[0],1,1))

    def forward(self, meteor, observations, terrain, latlon, time):
        a=self.meteor(meteor);b=self.observation(observations);c=self.geography(torch.cat((terrain,latlon),1))
        features=[fusion(x,y,z) for fusion,x,y,z in zip(self.fusions,a,b,c)]
        return self.head(self.backbone(features,time))


def parameter_count(spec):
    with torch.device('meta'):
        model=AnalysisModel(**spec)
    return sum(p.numel() for p in model.parameters())


def capacity_specs(smoke=False):
    if smoke:
        base={'meteor_channels':1,'obs_channels':8,'terrain_channels':8,
              'channels':[8,16],'branch_channels':[4,8],'attention_heads':2,'attention_window':2}
        return base,{**base,'meteor_channels':25},{'synthetic_only':True}
    base={'meteor_channels':1,'obs_channels':8,'terrain_channels':8,
          'channels':[64,128,256,512],'branch_channels':[32,64,128,256],
          'attention_heads':8,'attention_window':8}
    with torch.device('meta'):
        upstream=Stage1Model()
    stage1=sum(p.numel() for p in upstream.parameters());stage2=parameter_count(base)
    reference=stage1+stage2; trials=[]
    for factor in (1.,1.125,1.25,1.375,1.5):
        spec={**base,'meteor_channels':25,
              'channels':[8*round(c*factor/8) for c in base['channels']],
              'branch_channels':[8*round(c*factor/8) for c in base['branch_channels']]}
        n=parameter_count(spec)
        trials.append({'factor':factor,'parameters':n,'relative_difference':abs(n-reference)/reference,'spec':spec})
    best=min(trials,key=lambda t:(t['relative_difference'],t['factor']))
    if best['relative_difference']>.10:
        raise ValueError('Frozen A_eq capacity candidates exceed the 10% tolerance; revise protocol before training')
    return base,best['spec'],{'stage1_parameters':stage1,'stage2_parameters':stage2,
        'B_pipeline_parameters':reference,'candidates':trials,'selected_factor':best['factor'],
        'A_eq_parameters':best['parameters'],'relative_difference':best['relative_difference']}


def experiment_spec(name, single_scale=None, smoke=False):
    if name not in ('A_std','A_eq','B','D','S','F'):
        raise ValueError(name)
    base,a,capacity=capacity_specs(smoke)
    spec=dict(a if name=='A_eq' else base)
    if name=='A_std':
        spec['meteor_channels']=25
        capacity={**capacity,'A_std_parameters':parameter_count(spec),
                  'capacity_control':'same backbone and branch widths as B Stage 2',
                  'reference_stage':'B_Stage2',
                  'A_std_relative_difference_to_stage2':abs(parameter_count(spec)-parameter_count(base))/parameter_count(base)}
    if name in ('D','F'):
        spec['terrain_channels']=0
    if name in ('S','F'):
        if single_scale not in (5,15,30,50,100):
            raise ValueError('S/F require a preselected allowed single scale')
        spec['obs_channels']=4
    return spec,capacity
