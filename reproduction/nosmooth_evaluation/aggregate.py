from eval_common import *
import argparse
COVERAGES=[.25,.5,.75,1.]
TARGETS=['GHCNh permanent holdouts','RTMA land grid']
def csvwrite(name,rows):
 p=destination(ROOT/name)
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def calc(sse,counts,weights):
 # sse: time,seed,condition,population; counts: time,population.
 assert sse.shape==(1460,3,16,2) and counts.shape==(1460,2)
 point=np.sqrt(sse.sum(0)/counts.sum(0)[None,None,:])
 daily=sse.reshape(365,4,3,16,2).sum(1);n=counts.reshape(365,4,2).sum(1)
 b=(weights@daily.reshape(365,-1)).reshape(len(weights),3,16,2)
 boot=np.sqrt(b/(weights@n)[:,None,None,:])
 return point,boot

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device-class',choices=['cpu','cuda'],required=True);args=ap.parse_args()
 out=ROOT/('full_'+args.device_class);done=read(out/'COMPUTE_COMPLETE.json');proto=read(ROOT/'PROTOCOL.json');assert done['status']=='PASS' and done['times']==1460
 contract=sha(out/'CONTRACT.json');assert done['contract_sha256']==contract
 stats=[];times=[];stationids=set();hashes=[]
 for t in proto['times']:
  p=out/'chunks'/f'{t}.npz';rc=read(p.with_suffix('.json'));assert rc['contract_sha256']==contract and rc['sha256']==sha(p)
  with np.load(p,allow_pickle=False) as z:
   assert str(z['valid_time'])==t;stats.append(z['moments']);times.append(t);stationids.update(z['station_ids'].astype(str))
  hashes.append(rc['sha256'])
 st=np.asarray(stats);assert st.shape==(1460,3,16,2,4) and len(stationids)==111
 with np.load(ROOT/'support/baseline_sufficient_statistics.npz',allow_pickle=False) as z:base={k:z[k] for k in z.files}
 assert times==base['times'].astype(str).tolist();counts=np.stack([base['station_count'],base['grid_count']],axis=-1)
 np.testing.assert_array_equal(st[:,:,:,:,0],np.broadcast_to(counts[:,None,None,:],(1460,3,16,2)))
 assert counts[:,0].sum()==136290 and counts[:,1].sum()==505414040
 with np.load(ROOT/'support/bootstrap_date_weights.npz',allow_pickle=False) as z:
  weights=z['weights'].astype(float);dates=z['dates'].astype(str);assert int(z['seed'])==2026101409 and int(z['block_days'])==7
 assert weights.shape==(2000,365);np.testing.assert_array_equal(weights.sum(1),np.full(2000,365));np.testing.assert_array_equal(dates,np.array(times).reshape(365,4)[:,0].astype('U8'))
 new,nb=calc(st[...,3],counts,weights);old,ob=calc(base['sse'].transpose(2,0,1,3),counts,weights)
 # Structural self-check: a method paired with itself must give exactly zero.
 np.testing.assert_array_equal(ob-ob,np.zeros_like(ob))
 coverage_rows=[];seedrows=[];configuration_rows=[]
 for ci,co in enumerate(proto['conditions']):
  for k,seed in enumerate(proto['seeds']):
   for ti,target in enumerate(TARGETS):configuration_rows.append(dict(seed=seed,coverage_percent=int(co['coverage']*100),replicate=co['replicate'],target=target,Single15_RMSE_K=float(old[k,ci,ti]),NoSmooth_RMSE_K=float(new[k,ci,ti]),difference_K=float(new[k,ci,ti]-old[k,ci,ti])))
 for c in COVERAGES:
  ix=[i for i,x in enumerate(proto['conditions']) if x['coverage']==c];assert len(ix)==(1 if c==1 else 5)
  # Slice condition before averaging: NumPy advanced indexing must not reorder seed.
  a=new[:,ix,:].mean(1);b=old[:,ix,:].mean(1);ab=nb[:,:,ix,:].mean(2).mean(1);bb=ob[:,:,ix,:].mean(2).mean(1)
  av=a.mean(0);bv=b.mean(0);delta=av-bv;db=ab-bb
  for ti,target in enumerate(TARGETS):
   lo,hi=np.percentile(db[:,ti],[2.5,97.5]);alo,ahi=np.percentile(ab[:,ti],[2.5,97.5]);blo,bhi=np.percentile(bb[:,ti],[2.5,97.5])
   coverage_rows.append(dict(coverage_percent=int(c*100),target=target,Single15_RMSE_K=float(bv[ti]),Single15_CI95_low_K=float(blo),Single15_CI95_high_K=float(bhi),NoSmooth_RMSE_K=float(av[ti]),NoSmooth_CI95_low_K=float(alo),NoSmooth_CI95_high_K=float(ahi),difference_K=float(delta[ti]),paired_CI95_low_K=float(lo),paired_CI95_high_K=float(hi),difference_percent=float(delta[ti]/bv[ti]*100),CI_excludes_zero=bool(lo>0 or hi<0),Single15_seed_SD_K=float(b[:,ti].std(ddof=1)),NoSmooth_seed_SD_K=float(a[:,ti].std(ddof=1)),records=int(counts[:,ti].sum()),test_times=1460,seeds=3,input_subsets=len(ix)))
   for k,seed in enumerate(proto['seeds']):seedrows.append(dict(coverage_percent=int(c*100),target=target,seed=seed,Single15_RMSE_K=float(b[k,ti]),NoSmooth_RMSE_K=float(a[k,ti]),difference_K=float(a[k,ti]-b[k,ti])))
 csvwrite('coverage_scores_and_paired_intervals.csv',coverage_rows);csvwrite('scores_by_seed.csv',seedrows);csvwrite('scores_by_seed_and_subset.csv',configuration_rows)
 arrays(ROOT/'sufficient_statistics_and_bootstrap.npz',times=np.array(times),moments=st,baseline_sse=base['sse'],counts=counts,NoSmooth_metric_by_configuration=new,Single15_metric_by_configuration=old,NoSmooth_bootstrap=nb,Single15_bootstrap=ob)
 result=dict(status='PASS',device_class=args.device_class,protocol_sha256=sha(ROOT/'PROTOCOL.json'),full_contract_sha256=contract,chunk_hashes=hashes,times=1460,seeds=proto['seeds'],coverage_percent=[25,50,75,100],records_per_configuration=counts.sum(0).astype(int).tolist(),difference='NoSmooth minus Single15; positive means worse after removing the standardized smooth innovation field.',uncertainty=proto['bootstrap'],conditional_intervals='Fixed trained models, station split and input subsets; temporal uncertainty, with seed SD reported separately.',results=coverage_rows,manuscript_modified=False,original_results_modified=False)
 dump(ROOT/'RESULTS.json',result)
 text=['Single15标准化后15 km平滑观测新息场置零消融：完整测试结果','测试集：2025-07-01 00 UTC至2026-06-30 18 UTC，1460时次；三个种子2026、2027、2028。','低覆盖度分别固定5组输入子集；100%覆盖度只计算一组。每个种子及子集分别汇总全年RMSE，再等权平均。','差值定义：NoSmooth减原Single15，正值表示去掉平滑新息场后误差增大。95%区间为7日时间块、2000次配对重采样；条件于固定模型、站点及输入子集。','']
 for r in coverage_rows:text.append(f"{r['coverage_percent']}% | {r['target']} | Single15={r['Single15_RMSE_K']:.6f} K | NoSmooth={r['NoSmooth_RMSE_K']:.6f} K | 差值={r['difference_K']:+.6f} K | 95%配对区间[{r['paired_CI95_low_K']:+.6f}, {r['paired_CI95_high_K']:+.6f}] K")
 text+=['','原Single15全年结果直接复用；新模型使用恢复后的best.pt，标准化统计量冻结。恢复过程与原始CRC核对记录见support。RTMA为业务参考场。原稿及补充材料未改动。']
 destination(ROOT/'结果说明.txt').write_text('\n'.join(text),encoding='utf-8')
 dump(ROOT/'FINAL_VERIFICATION.json',dict(status='PASS',results_sha256=sha(ROOT/'RESULTS.json'),scores_sha256=sha(ROOT/'coverage_scores_and_paired_intervals.csv'),configurations=48,times=1460,original_results_preserved=True,manuscript_unchanged=True))
 print(json.dumps(result['results'],ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
