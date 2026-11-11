from common import *
import time
start=time.monotonic()
source=np.load(OLD/'05_full_test_sufficient_statistics.npz');times=source['times'].astype(str).tolist()
assert len(times)==1460 and times[0]=='2025070100' and times[-1]=='2026063018'
names={p.name for p in RTMA.glob('*UTC_T2m.nc')}
assert names=={f'{t[:8]}_{t[8:]}UTC_T2m.nc' for t in times}
cs=configurations();assert len(cs)==160
inventory=[]
for c in cs[:144]:
    directory=path_for(c,times[0]).parent
    found={p.name:p.stat().st_size for p in directory.glob('analysis-*.npy')}
    expected={f'analysis-{t}.npy' for t in times}
    assert set(found)==expected and all(v==1497464 for v in found.values()),(directory,len(found))
    inventory.append(dict(model=c['model'],seed=c['seed'],condition=c['name'],directory=str(directory),files=len(found),bytes=sum(found.values())))
qa=build_stencil()
sources=[OLD/'05_full_test_sufficient_statistics.npz',OLD/'04_ACTUAL_CONFIGURATION_ORDER.json',OLD/'14_statistics.npz',
         OLD/'11_NN_CPU_VERIFIED.json',OIPREV/'selected_parameters.json',OIPREV/'selection_seal.json',BOOT,
         OICOV/'adapted_full/sufficient_statistics.npz',OIPREV/'adapted_full/per_time_sufficient_statistics.csv',
         RUN/'selected_scale.json',GEO]
protocol=dict(status='LOCKED_BEFORE_RTMA_SCORES',approved_coverage=[25,50,75,100],approved_interpolation='RTMA native-projection bilinear',
    conditions=CONDITIONS,configurations=cs,methods=['Single15','FiveScale','Direct-DL','Stage1+OI'],
    neural_seeds=[2026,2027,2028],times=times,land_cells=qa['land_cells'],station_network='GHCNh-only',
    coverage_denominator='frozen original approximately 70% candidate-input pool; same original nested subsets r00-r04',
    normalization_and_weights='all unchanged; reuse original fields',OI_parameters=read(OIPREV/'selected_parameters.json'),
    target='native 0.03-degree 534x701 target grid',mask='original fixed 346174 land cells intersect finite RTMA bilinear support; abort on any time-varying invalid cell',
    interpolation='spherical Lambert conformal coordinates; 4 native cells, bilinear; no extrapolation, no lapse-rate correction',
    metrics=['RMSE_K','MAE_K','Bias_K'],error_sign='analysis minus RTMA',
    point_estimator='pool grid/time errors per seed/subset, then average metrics equally across 3 seeds and 5 input subsets; c100 once per seed; OI once per subset; not ensemble-field metrics',
    pairing='same times, fixed land cells, original input subsets; all methods use identical bootstrap date draws',
    resampling=dict(replicates=2000,circular_calendar_block_days=7,seed=2026101409,weights=str(BOOT),
                    interval='pointwise percentile 95%, no multiple-comparison adjustment',scope='temporal sampling conditional on frozen models and input subsets; seeds not independent observed samples'),
    pilot_dates=PILOT_DATES,pilot_times=[t for t in times if t[:8] in PILOT_DATES],
    pilot_selection='first date, Dec31 and last date fixed before scores; all methods/seeds/coverage/subsets',
    original_results_modified=False,new_neural_inference=False,new_training=False,manuscript_modified=False,
    sources=[dict(path=str(p),sha256=sha(p)) for p in sources])
assert len(protocol['pilot_times'])==12
dump(ROOT/'PROTOCOL_LOCKED.json',protocol)
dump(ROOT/'FIELD_INVENTORY.json',dict(status='PASS',archives=inventory,neural_fields=sum(r['files'] for r in inventory),
    neural_bytes=sum(r['bytes'] for r in inventory),RTMA_files=len(names),seconds=time.monotonic()-start))
print(json.dumps(dict(status='PASS',neural_fields=sum(r['files'] for r in inventory),interpolation=qa,seconds=time.monotonic()-start)),flush=True)
