from eval_common import *
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--device-class',choices=['cpu','cuda'],required=True);args=ap.parse_args()
r=read(ROOT/'RESULTS.json');final=read(ROOT/'FINAL_VERIFICATION.json');assert r['status']=='PASS' and r['device_class']==args.device_class
assert sha(ROOT/'RESULTS.json')==final['results_sha256'] and sha(ROOT/'coverage_scores_and_paired_intervals.csv')==final['scores_sha256']
assert r['times']==1460 and len(r['results'])==8 and r['coverage_percent']==[25,50,75,100]
assert r['records_per_configuration']==[136290,505414040]
for q in r['results']:
 assert abs(q['NoSmooth_RMSE_K']-q['Single15_RMSE_K']-q['difference_K'])<1e-12
 assert q['paired_CI95_low_K']<=q['paired_CI95_high_K']
 assert q['input_subsets']==(1 if q['coverage_percent']==100 else 5)
Assets().verify_immutable()
print(json.dumps(dict(status='PASS',scope='complete 1460-time, 48-configuration evaluation; 8 paired coverage/population summaries'),ensure_ascii=False))
