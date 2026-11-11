from pathlib import Path
import json
import numpy as np
import pandas as pd
P=Path('H:/TandemDA_ThreeBranch_4Fold')
G=P/'workbench/paper_figures_20261015_v16/fig07_single_source'
M=P/'reset_runs/full_domain_propagation_validation_20261013_v1'
for p in [G/'inference_request.npz',G/'figure07_plot_data.npz',M/'geometry/USW00000452.npz']:
 with np.load(p,allow_pickle=True) as z:
  print(str(p));print(json.dumps({k:{'shape':list(z[k].shape),'dtype':str(z[k].dtype),'first':z[k].reshape(-1)[:6].tolist()} for k in z.files},ensure_ascii=False))
d=pd.read_csv(M/'source_time_design.csv',dtype=str)
for p in [M/'base_cache'/f'{d.iloc[0].valid_time}.npz']:
 with np.load(p,allow_pickle=True) as z:print(str(p));print(json.dumps({k:{'shape':list(z[k].shape),'dtype':str(z[k].dtype),'first':z[k].reshape(-1)[:3].tolist()} for k in z.files},ensure_ascii=False))
df=pd.read_csv(M/'paired_responses_all_seeds.csv',dtype={'source_id':str,'pair_anchor_date':str});print(df.columns.tolist());print(df.iloc[0].to_dict())
print('fig7_request_rest',json.loads((G/'REQUEST_FROZEN.json').read_text(encoding='utf8')))
