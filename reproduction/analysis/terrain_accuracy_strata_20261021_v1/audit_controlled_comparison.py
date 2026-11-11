"""Verify implemented controls without claiming equal total pipeline capacity/budget."""
from pathlib import Path
import json,hashlib,csv,importlib.util,sys
sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent
ROOT=Path('H:/TandemDA_ThreeBranch_4Fold')
MODEL=ROOT/'reset_runs/grs_reset_parallel_20261007_v103/models'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def code_hash(root):
    h=hashlib.sha256()
    for p in sorted((root/'tandem_reset').rglob('*.py')):
        h.update(p.relative_to(root).as_posix().encode());h.update(p.read_bytes())
    return h.hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
packages={'A_std':ROOT/'reset_training_A_std_v1','B':ROOT/'reset_training_v1'}
hashes={k:code_hash(v) for k,v in packages.items()}
rows=[];sources=[];configs={}
for method in ('A_std','B'):
    for seed in (2026,2027,2028):
        d=MODEL/f'{method}_seed{seed}'
        cfg=json.loads((d/'run_config.json').read_text(encoding='utf-8'))
        done=json.loads((d/'training_complete.json').read_text(encoding='utf-8'))
        epochs=list(csv.DictReader((d/'epochs.csv').open(encoding='utf-8-sig')))
        assert cfg['code_sha256']==hashes[method]
        assert done['status']=='complete' and not cfg['synthetic_fixture']
        assert int(epochs[-1]['global_step'])==done['global_step']
        configs[(method,seed)]=cfg
        cap=cfg['capacity']
        count=cap['A_std_parameters'] if method=='A_std' else cap['stage2_parameters']
        rows.append(dict(method='Direct-DL' if method=='A_std' else 'TandemDA',seed=seed,
                         meteor_channels=cfg['model_spec']['meteor_channels'],analysis_network_parameters=count,
                         full_pipeline_parameters=count if method=='A_std' else cap['B_pipeline_parameters'],
                         completed_epochs=len(epochs),optimizer_steps=done['global_step'],
                         effective_batch=cfg['effective_batch_size'],world_size=cfg['world_size'],precision=cfg['precision']))
        for file in ('run_config.json','training_complete.json','epochs.csv'):
            p=d/file;sources.append(dict(path=str(p),sha256=sha(p)))
a=configs[('A_std',2026)];b=configs[('B',2026)]
for seed in (2026,2027,2028):
    x,y=configs[('A_std',seed)],configs[('B',seed)]
    for key in ('cache_contract_sha256','role_sha256','effective_batch_size','world_size','precision','compile','compile_mode','loader_rng'):
        assert x[key]==y[key],key
    for key in ('obs_channels','terrain_channels','channels','branch_channels','attention_heads','attention_window'):
        assert x['model_spec'][key]==y['model_spec'][key],key
shared={}
for file in ('loss.py','features.py','time_encoding.py'):
    x=packages['A_std']/'tandem_reset'/file;y=packages['B']/'tandem_reset'/file
    shared[file]=dict(A_std_sha256=sha(x),B_sha256=sha(y),identical=x.read_bytes()==y.read_bytes())
    assert shared[file]['identical']
    sources.extend([dict(path=str(x),sha256=sha(x)),dict(path=str(y),sha256=sha(y))])
controls=[
    ['External information','Controlled','Both pipelines use the same 25 GFS predictors, permitted observations, terrain, coordinates and time. Direct-DL receives GFS directly; TandemDA Stage1 transforms GFS into its background.'],
    ['Analysis backbone and branch widths','Matched','Same four resolutions, branch widths, fusion, backbone, attention and output head. Meteorological input channels differ: 25 versus 1.'],
    ['Analysis network parameter count','Nearly matched','18178689 versus 18171009; relative difference 0.042265 percent.'],
    ['Complete pipeline capacity','Not matched','Direct-DL 18178689 versus Stage1 plus Stage2 36347138 parameters.'],
    ['Observation feature construction','Matched form','Eight channels including five scales; physical innovations use the respective GFS or corrected background.'],
    ['Supervision and analysis loss','Matched sources and form','Same HRRR and station supervision; exact loss implementation and weights match. Residual targets and background penalty refer to each method background. Stage1 has its own preceding training loss.'],
    ['Optimization and selection protocol','Matched downstream rules','AdamW, LR 1e-4, decay 1e-5, betas 0.9/0.95, effective batch 12, same scheduler and query-RMSE selection; same early-stop minimum and patience.'],
    ['Realized training budget','Not equal','Direct-DL completes 12/11/10 epochs; Stage2 completes 10/10/10, with additional Stage1 and out-of-fold fits.'],
    ['Data splits and observation pools','Matched','Same frozen station-role and cache-contract SHA256; common train/validation/test boundaries and deterministic observation partitions.'],
    ['Interpretation','Controlled pipeline comparison','Supports the single-stage versus two-stage system comparison under the listed controls; not an isolated attribution to task separation at equal total capacity and compute.']]
with (OUT/'controlled_comparison_audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['Item','Status','Evidence']);w.writerows(controls)
with (OUT/'actual_training_runs.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
result=dict(status='PASS',live_code_matches_trained_run_hashes=hashes,shared_source_files=shared,training_runs=rows,
            source_manifest=sources,analysis_parameter_relative_difference=(18178689-18171009)/18171009,
            appropriate_description='受控的一阶段—两阶段框架比较，分析网络结构与参数规模尽可能一致；完整系统容量及总训练量不相等',
            inappropriate_description='输入表征、完整系统容量、所有监督目标和总训练预算全部严格相同')
dump(OUT/'CONTROLLED_COMPARISON_AUDIT.json',result)
print(json.dumps({k:v for k,v in result.items() if k not in ('source_manifest','shared_source_files')},ensure_ascii=False))
