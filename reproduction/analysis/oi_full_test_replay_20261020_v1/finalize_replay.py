"""Finalize independent sample identity and replay source closure without rerunning OI."""
from pathlib import Path
import csv,json,hashlib,math,sys
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent;WS=HERE.parents[1];PROJECT=Path(r'H:\TandemDA_ThreeBranch_4Fold')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(8*1024**2),b''):h.update(c)
 return h.hexdigest()
def rows(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def summary(rr):
 n=sum(int(r['records']) for r in rr);se=math.fsum(float(r['signed_error_sum_K']) for r in rr);ae=math.fsum(float(r['absolute_error_sum_K']) for r in rr);q=math.fsum(float(r['sse_K2']) for r in rr)
 return {'records':n,'signed_error_sum_K':se,'absolute_error_sum_K':ae,'sse_K2':q,'bias_K':se/n,'MAE_K':ae/n,'RMSE_K':math.sqrt(q/n)}
def main():
 formal=PROJECT/'reset_runs/grs_reset_parallel_20261007_v103/local_inference/coverage_matrix_20261011_v1/B_seed2026/real_c100_r00/station_predictions.csv'
 fr=rows(formal);keys=sorted(r['valid_time']+'|'+r['station_id'] for r in fr);assert len(keys)==len(set(keys))==136290
 keysha=hashlib.sha256('\n'.join(keys).encode()).hexdigest();refdir=WS/'.review_tmp/chapter44_20261017/fig9_audit/verified_inputs'
 contract=json.loads((refdir/'10_RUN_CONTRACT.json').read_text(encoding='utf-8'));assert keysha==contract['common_station_key_sha256']
 archived=np.load(refdir/'05_full_test_sufficient_statistics.npz',allow_pickle=False);times=archived['times'].astype(str).tolist()
 count_lookup=Counter(r['valid_time'] for r in fr);formal_counts=np.array([count_lookup[t] for t in times]);np.testing.assert_array_equal(formal_counts,archived['station_count'])
 keycheck={'status':'PASS','common_station_key_sha256':keysha,'expected_Figure09_common_station_key_sha256':contract['common_station_key_sha256'],'common_keys':136290,'unique_valid_stations':len({r['station_id'] for r in fr}),'formal_prediction_source_sha256':sha(formal),'formal_prediction_expected_sha256':'1404ec364297b976b7a43caa642b1d29c45ad895b0d5d5425705d04a46024308','per_time_counts_match_Figure09':True,'formal_count_array_sha256':hashlib.sha256(formal_counts.astype('<i8').tobytes()).hexdigest()}
 assert keycheck['formal_prediction_source_sha256']==keycheck['formal_prediction_expected_sha256']
 dump(HERE/'COMMON_STATION_KEY_CHECK.json',keycheck)
 if '--keys-only' in sys.argv:print(json.dumps(keycheck,ensure_ascii=False));return
 result={'status':'original_complete_adapted_pending','original_summary':None,'tuned_summary':None,'common_station_sample':keycheck,'bias_sign':'analysis minus observation / HRRR reference','source_closure_method':'Reproduce full original OI using byte-identical historical covariance bank, frozen original amplitude, exact production arithmetic, original inputs and common records. Original metrics.json itself remains unavailable.','full_fields_saved':False,'original_outputs_modified':False}
 for cfg in ('original','adapted'):
  folder=HERE/f'{cfg}_full'
  if not (folder/'RESULTS.json').exists():continue
  rr=json.loads((folder/'RESULTS.json').read_text(encoding='utf-8'));assert rr['status']=='complete' and rr['times']==1460
  per=rows(folder/'per_time_sufficient_statistics.csv');assert len(per)==1460*3
  independent={}
  for pop,n in [('GHCNh_holdout',136290),('HRRR_full_grid',546527640),('HRRR_land',505414040)]:
   group=[r for r in per if r['population']==pop];assert [r['time'] for r in group]==times
   if pop=='GHCNh_holdout':np.testing.assert_array_equal(np.array([int(r['records']) for r in group]),archived['station_count'])
   if pop=='HRRR_full_grid':assert all(int(r['records'])==374334 for r in group)
   if pop=='HRRR_land':assert all(int(r['records'])==346174 for r in group)
   m=summary(group);assert m['records']==n
   for k in m:assert abs(m[k]-rr['summary'][pop][k])<1e-9
   assert abs(m['bias_K'])<=m['MAE_K']<=m['RMSE_K']
   independent[pop]=m
  result[f'{"original" if cfg=="original" else "tuned"}_summary']=independent
  result[f'{cfg}_parameters']=rr['parameters'];result[f'{cfg}_per_time_file']=str(folder/'per_time_sufficient_statistics.csv');result[f'{cfg}_per_day_file']=str(folder/'per_day_sufficient_statistics.csv');result[f'{cfg}_results_sha256']=sha(folder/'RESULTS.json')
  result[f'{cfg}_independent_summary_check']='PASS'
  if cfg=='original':
   check=json.loads((folder/'ORIGINAL_ARCHIVE_CHECK.json').read_text(encoding='utf-8'));assert check['status']=='PASS'
   result['original_archive_check']={'status':'PASS','checks':len(check['checks']),'max_abs_RMSE_difference_K':check['max_archived_RMSE_difference_K'],'full_bank_bitwise_matches_original':check['bank_bitwise_original_match']}
   reported={'bias_K':.053,'MAE_K':.852,'RMSE_K':1.168};m=independent['HRRR_full_grid'];result['table3_fullgrid_reproduction']={k:{'reported_3dp':v,'replayed_value':m[k],'replayed_3dp':float(f'{m[k]:.3f}'),'matches_reported_3dp':f'{m[k]:.3f}'==f'{v:.3f}'} for k,v in reported.items()}
 if result['tuned_summary'] is not None:result['status']='original_and_adapted_complete'
 dump(HERE/'RESULTS.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
