from pathlib import Path
import shutil,json,sys,hashlib,importlib.util
import numpy as np
W=Path(__file__).resolve().parent;WS=W.parents[1]
F=W/'figures';F.mkdir(exist_ok=True)
OLD=WS/'.review_tmp/naming_shortnames_20261016/figures'
H=Path('H:/TandemDA_ThreeBranch_4Fold/workbench/paper_figures_20261015_v16')
def copyfiles(src,dst,names):
    dst.mkdir(parents=True,exist_ok=True)
    for n in names:shutil.copy2(src/n,dst/n)
def tree(src,dst):
    for p in src.rglob('*'):
        if p.is_file() and p.suffix in ['.py','.json','.npz','.csv'] and '__pycache__' not in p.parts:
            q=dst/p.relative_to(src);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
tree(OLD/'_support_fig456',F/'_support_fig456')
p=F/'_support_fig456/display_names.json';d=json.loads(p.read_text(encoding='utf-8'));d['mapping']['B']='FiveScale';p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
for n in [4,5,6,8,9]:
    name={4:'fig04_accuracy',5:'fig05_observation',6:'fig06_network_distance',8:'fig08_cold_warm_cases',9:'fig09_input_coverage'}[n]
    tree(OLD/name,F/f'fig{n:02d}')
tree(WS/'.review_tmp/oi_unified_figure4_20261021/fig07',F/'fig07')
p=F/'fig07/plot_figure07.py';p.write_text(p.read_text(encoding='utf-8').replace('TandemDA','FiveScale'),encoding='utf-8')
tree(WS/'.review_tmp/figure10_joint_inputs_20261020/figure',F/'fig10')
tree(WS/'.review_tmp/chapter3_section31_20261016/figure2_arrow_revision/fig02_two_stage_framework',F/'fig02')
copyfiles(H/'fig03_background_bias',F/'fig03',['plot_figure03.py','figure03_data.npz','figure_metadata.json'])
copyfiles(H/'fig01_domain_fixed_holdout',F/'fig01_domain_fixed_holdout',['station_plot_data.csv'])
copyfiles(WS/'.review_tmp/chapter3_section31_20261016/figure2_arrow_revision',F,['figure_style.py'])
shutil.copy2(OLD/'_support_fig456/map_helpers.py',F/'map_helpers.py')
shutil.copy2(OLD/'_support_fig456/row_spacing_reference.json',F/'row_spacing_reference.json')
# Figure 2 displays the real Single15 analysis for the exact same example time.
fp=F/'fig02/figure02_inputs.npz'
with np.load(fp) as z:d={k:z[k] for k in z.files}
pred=Path('H:/TandemDA_ThreeBranch_4Fold/reset_runs/grs_reset_parallel_20261007_v103/local_inference/coverage_matrix_20261011_v1/S_scale15_seed2026/real_c100_r00/fields/analysis-2025070100.npy')
d['analysis_k']=np.load(pred);d['delta2_k']=d['analysis_k']-d['background_k'];np.savez_compressed(fp,**d)
p=F/'fig02/plot_figure02.py';s=p.read_text(encoding='utf-8')
s=s.replace('Stage 2 | Observation update','Stage 2 | Observation update (Single15)').replace("'Five-scale fields'","'15 km field'")
s=s.replace('Five-scale weighted innovation inputs','Scale configurations: 15 km main; five scales diagnostic')
s=s.replace("f'{int(scale)} km'","f'{int(scale)} km'+(' (main)' if int(scale)==15 else '')")
p.write_text(s,encoding='utf-8')
# Remaining FiveScale-specific response diagrams keep their numerical evidence.
p=F/'fig08/plot.py';s=p.read_text(encoding='utf-8').replace("'B': 'TandemDA'","'B': 'FiveScale'")
p.write_text(s,encoding='utf-8')
manifest=dict(figure01='unchanged study/observation and HRRR supervision context',figure02=dict(configuration='Single15',seed=2026,time='2025070100',prediction=str(pred),sha256=hashlib.sha256(pred.read_bytes()).hexdigest()),font_sizes='original source point sizes retained',new_training=False)
(W/'asset_preparation.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Prepared figure sources in',F)
