"""Independent dense-matrix audit of prepared compact OI operator."""
from pathlib import Path
import importlib.util,hashlib,json,math
import numpy as np
OUT=Path(__file__).resolve().parent
D=OUT.parents[1]/'analysis_outputs/oi_adaptation_20261020_v1'
s=importlib.util.spec_from_file_location('audited_exact_query_operator',D/'exact_query_operator.py');op=importlib.util.module_from_spec(s);s.loader.exec_module(op)
rng=np.random.default_rng(983117)
ny,nx=8,9
lat=np.linspace(35,37,ny);lon=np.linspace(-121,-118,nx)
yy,xx=np.meshgrid(lat,lon,indexing='ij');height=1500+900*np.sin(yy*2)+600*np.cos(xx)
# Nine fixed stations distributed within grid; make independent bilinear H.
fy=rng.uniform(0,ny-1-1e-4,9);fx=rng.uniform(0,nx-1-1e-4,9)
y0=fy.astype(int);x0=fx.astype(int);wy=fy-y0;wx=fx-x0
ii=np.column_stack([y0*nx+x0,y0*nx+x0+1,(y0+1)*nx+x0,(y0+1)*nx+x0+1])
w=np.column_stack([(1-wy)*(1-wx),(1-wy)*wx,wy*(1-wx),wy*wx])
H=np.zeros((9,ny*nx));H[np.arange(9)[:,None],ii]=w
unit=op.unit_embedding(yy.ravel(),xx.ravel(),height.ravel())
checks=[];stats=[]
for Lh,Lz in [(15.,250.),(43.,500.),(100.,2000.)]:
 la=np.deg2rad(yy.ravel());lo=np.deg2rad(xx.ravel());R=6371.0088
 xyz=np.column_stack([R*np.cos(la)*np.cos(lo),R*np.cos(la)*np.sin(lo),R*np.sin(la)])
 chord=np.linalg.norm(xyz[:,None,:]-xyz[None,:,:],axis=2)
 dz=height.ravel()[:,None]-height.ravel()[None,:]
 C=np.exp(-.5*(chord/Lh)**2-.5*(dz/Lz)**2)
 bank,corr,corners,corner_rows=op.projected_corner_bank(unit,ii,w,Lh,Lz)
 expected_bank=(C@H.T)[corners];expected_corr=H@C@H.T
 errbank=float(np.max(abs(bank-expected_bank)));errcorr=float(np.max(abs(corr-expected_corr)))
 assert errbank<1e-12 and errcorr<1e-12
 min_eig=float(np.linalg.eigvalsh(corr).min());assert min_eig>-1e-12
 active=np.array([0,2,3,5,6,8]);query=np.array([1,4,7]);innovation=rng.normal(0,3,len(active))
 variance=3.1;obs_sd=.75
 coef,residual=op.global_coefficients(corr,active,innovation,variance,obs_sd)
 expected_coef=np.linalg.solve(variance*expected_corr[np.ix_(active,active)]+obs_sd**2*np.eye(len(active)),innovation)
 expected_inc=variance*(C@H[active].T)@expected_coef
 actual_inc=bank@coef
 errinc=float(np.max(abs(actual_inc-expected_inc[corners])));assert errinc<1e-11
 bg=(278+rng.normal(0,4,(ny,nx))).astype(np.float32);obs=rng.normal(280,3,len(query)).astype(np.float32)
 network,production=op.query_scores(bank,coef,corner_rows,query,wx[query],wy[query],bg.ravel()[ii[query]],obs)
 # Independent full-field float32 bilinear sampler in original NN term order.
 def sample(field):
  f=field.ravel();a=ii[query];u=wx[query].astype(np.float32);v=wy[query].astype(np.float32)
  return f[a[:,0]]*(1-v)*(1-u)+f[a[:,2]]*v*(1-u)+f[a[:,1]]*(1-v)*u+f[a[:,3]]*v*u
 delta=expected_inc.reshape(ny,nx).astype(np.float32)
 net_ref=(sample(delta)-(obs-sample(bg))).astype(np.float64)
 prod_ref=sample((bg.astype(np.float64)+expected_inc.reshape(ny,nx)).astype(np.float32)).astype(np.float64)-obs.astype(np.float64)
 netdiff=float(abs(network-net_ref).max());proddiff=float(abs(production-prod_ref).max())
 assert netdiff<1e-5 and proddiff<1e-5
 # Formula expectation check with known variance and exact station q.
 n=np.array([12,17,9,31,20,5,19,10,1]);q=np.diag(corr)
 for ro in [.5,1.,1.5]:
  known_b=2.83;m2=(n-1)*(known_b*q+ro**2)
  v=op.calibrated_background_variance(n,m2,q,ro)
  assert abs(v-known_b)<2e-15
 stats.append({'Lh_km':Lh,'Lz_m':Lz,'max_bank_difference':errbank,'max_HCH_difference':errcorr,'min_projected_eigenvalue':min_eig,'max_query_increment_difference_K':errinc,'network_f32_residual_difference_K':netdiff,'production_f32_residual_difference_K':proddiff,'solver_max_residual_K':residual,'network_vs_production_residual_max_K':float(abs(network-production).max())})
# Torch equation equality when installed. Pure synthetic arrays, no model execution.
torch_check={'executed':False}
try:
 import torch
 a=ii[query];u=torch.from_numpy(wx[query].astype(np.float32));v=torch.from_numpy(wy[query].astype(np.float32));t=torch.from_numpy(delta.ravel())
 tv=t[a[:,0]]*(1-v)*(1-u)+t[a[:,2]]*v*(1-u)+t[a[:,1]]*(1-v)*u+t[a[:,3]]*v*u
 numpy_values=sample(delta)
 torch_check={'executed':True,'numpy_reset_sample_vs_torch_cpu_exact':np.array_equal(numpy_values,tv.numpy()),'max_difference_K':float(abs(numpy_values-tv.numpy()).max())}
 assert torch_check['numpy_reset_sample_vs_torch_cpu_exact']
except ModuleNotFoundError as e:torch_check={'executed':False,'reason':str(e)}
result={'status':'PASS_MATHEMATICS_AND_SMALL_SYNTHETIC_OPERATOR_CHECKS','created_local_date':'2026-10-20','read_only_reviewed_files':[{ 'path':str(D/f),'sha256':hashlib.sha256((D/f).read_bytes()).hexdigest()} for f in ['exact_query_operator.py','prepare_calibration_and_validation.py','search_config_DRAFT.json','PROTOCOL_DRAFT.md']],
 'checks':{'kernel':'3D spherical chord at6371.0088km plus grid elevation difference Gaussian retained','observation_operator':'Dense HCH and gridCHt independently reconstructed; all active input observations retained','calibration':'Correct pooled centered M2 minus dof*R divided by dof*q; varying R and length scales requires recalculation','membership':'development role filter before coordinates/values, deterministic reset r00 pool; holdout IDs excluded; train fold heldout membership checked','network_validation':'Float32 predicted increment sampling minus float32(obs minus sampled background), then cast residual double; code matches reset loss.py/sample_stations and train.py validate convention','production':'Separate final float32 BG+float64 increment then station-sampling convention retained; not numerically identical to network residual','sufficient_statistics':'Training n_i and M2_i reusable across spatial scales and R; q recomputed per scale pair'},
 'synthetic_tests':stats,'torch_cpu_sampling_check':torch_check,
 'required_before_search':['Real-data full-grid pilot must quantify absolute/RMS differences and declare numeric tolerances before inspecting search scores','Freeze accepted 100-combination configuration; current files still labelled DRAFT and contain alternatives','Require training reproduction amplitude/count PASS before search; original raw station statistics not recovered','Hash-check geometry and source feature/operator files against frozen expected provenance, then seal those actual hashes in final config'],
 'cautions':['Algebraic global-operator equivalence is established; floating point operation order can differ from original full bank computation','One CPU synthetic test does not establish byte equality on GPU or actual full-domain cases','No new OI search, test metrics or model inference performed'], 'fatal_error_found':False}
(OUT/'OI_OPERATOR_REVIEW.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'status':result['status'],'fatal_error_found':False,'synthetic_tests':stats,'torch_check':torch_check},ensure_ascii=False,indent=2))
