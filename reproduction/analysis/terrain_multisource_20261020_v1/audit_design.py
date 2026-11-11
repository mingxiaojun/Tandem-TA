"""Read-only CPU audit of frozen geometry, eligibility and matching calipers."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

ROOT = Path('H:/TandemDA_ThreeBranch_4Fold/reset_runs/full_domain_propagation_validation_20261013_v1')
CURRENT = Path('H:/TandemDA_ThreeBranch_4Fold/workbench/paper_figures_20261015_v16')
OUT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def great_circle(la, lo, lb, lp):
    a, b, c, d = map(np.deg2rad, (la, lo, lb, lp))
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.minimum(1, np.sin((c-a)/2)**2 + np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2)))


def main():
    design_lock = read(ROOT/'DESIGN_LOCKED.json')
    geometry_lock = read(ROOT/'GEOMETRY_DESIGN_LOCKED.json')
    assert not design_lock['response_read_before_freeze']
    for field, name in [('matched_pairs_sha256', 'matched_pairs.csv'), ('inference_design_sha256', 'inference_design.csv')]:
        assert sha(ROOT/name) == design_lock[field]
    roster = pd.read_csv(CURRENT/'fig01_domain_fixed_holdout/station_plot_data.csv', dtype={'station_id':str})
    sources = pd.read_csv(ROOT/'selected_sources.csv', dtype={'station_id':str}, float_precision='round_trip')
    jobs = pd.read_csv(ROOT/'source_time_design.csv', dtype={'source_id':str,'valid_time':str})
    jobs['job_id'] = np.arange(len(jobs))
    pairs = pd.read_csv(ROOT/'matched_pairs.csv', dtype={'source_id':str}, float_precision='round_trip')
    assert len(sources)==24 and len(jobs)==2304 and not jobs.duplicated(['source_id','valid_time']).any()
    dev = roster[roster.role=='development']
    assert len(dev)==447 and set(sources.station_id)<=set(dev.station_id)
    assert all(jobs.groupby('source_id').size()==96)
    assert sources.terrain_class.value_counts().to_dict()=={0:8,1:8,2:8}
    assert set(sources.geo_region)=={0,1,2}
    lat, lon, elev = None, None, None
    with np.load(CURRENT/'fig01_domain_fixed_holdout/terrain_plot_data.npz') as z:
        lat=z['latitude'];lon=z['longitude'];elev=z['elevation_m']
    with np.load(CURRENT/'land_display_mask.npz') as z:
        land=z['land'];np.testing.assert_array_equal(lat,z['latitude']);np.testing.assert_array_equal(lon,z['longitude'])
    assert elev.shape==land.shape==(534,701) and int(land.sum())==346174
    frozen_terrain_hash = next(v for k,v in geometry_lock['source_hashes'].items() if k.endswith('terrain_plot_data.npz'))
    frozen_roster_hash = next(v for k,v in geometry_lock['source_hashes'].items() if k.endswith('station_plot_data.csv'))
    assert sha(CURRENT/'fig01_domain_fixed_holdout/terrain_plot_data.npz')==frozen_terrain_hash
    assert sha(CURRENT/'fig01_domain_fixed_holdout/station_plot_data.csv')==frozen_roster_hash
    geo={sid:dict(np.load(ROOT/'geometry'/f'{sid}.npz')) for sid in sources.station_id}
    selected= sources.merge(roster[['station_id','station_name','elev_m','identity_guard_group']], on='station_id', validate='one_to_one')
    assert selected.identity_guard_group.nunique()==24
    selected.to_csv(OUT/'audited_source_roster.csv',index=False)
    screening=pd.read_csv(ROOT/'source_screening.csv',dtype={'station_id':str})
    assert len(screening)==447 and set(screening.station_id)==set(dev.station_id)
    exclusion_summary=dict(total=447, below_96_time_slots=int((screening.n_selected_times<96).sum()),
                           complete_96_time_slots=int((screening.n_selected_times==96).sum()),
                           geometry_eligible=int(screening.geometry_eligible.fillna(False).astype(bool).sum()),
                           selected=24)
    screening.to_csv(OUT/'all_source_candidates_and_exclusions.csv',index=False)
    jobrows={int(r.job_id):r for r in jobs.itertuples(index=False)}
    points={int(j):dict(np.load(ROOT/'point_cache'/f'job_{int(j):04d}.npz')) for j in set(pairs.job_low)|set(pairs.job_high)}
    base_ids={}
    balances=[]
    for row in pairs.itertuples(index=False):
        a,b=points[int(row.job_low)],points[int(row.job_high)]
        ia,ib=int(row.receiver_low),int(row.receiver_high)
        geometry=geo[row.source_id]
        for job in (int(row.job_low),int(row.job_high)):
            t=jobrows[job].valid_time
            assert jobrows[job].source_id==row.source_id
            if t not in base_ids:
                with np.load(ROOT/'base_cache'/f'{t}.npz',allow_pickle=False) as z:
                    base_ids[t]=set(z['input_ids'].astype(str))
            assert row.source_id in base_ids[t]
            assert not (base_ids[t] & set(roster[roster.role=='permanent_holdout'].station_id))
        assert land[geometry['y'][ia],geometry['x'][ia]] and land[geometry['y'][ib],geometry['x'][ib]]
        relative_J=float(np.max(np.abs(a['J'][ia]-b['J'][ib])/np.maximum(np.maximum(np.abs(a['J'][ia]),np.abs(b['J'][ib])),.001)))
        distance_gap=float(abs(geometry['distance_km'][ia]-geometry['distance_km'][ib]))
        ridge_gap=float(abs(geometry['ridge_m'][ia]-geometry['ridge_m'][ib]))
        dz_gap=float(abs(geometry['dz_m'][ia]-geometry['dz_m'][ib]))
        background_gap=float(abs(a['dt'][ia]-b['dt'][ib]))
        nearest_gap=float(abs(a['nearest'][ia]-b['nearest'][ib]))
        context_gap=float(np.max(abs(a['other_phi'][ia]-b['other_phi'][ib])))
        source_innov_gap=float(abs(a['source_innovation']-b['source_innovation']))
        assert relative_J<=.100002 and nearest_gap<=5.00001 and context_gap<=.50001
        assert int(a['source_cell_count'])==int(b['source_cell_count'])==1
        if row.factor!='background':
            assert int(row.job_low)==int(row.job_high) and distance_gap<=2.00001 and background_gap<=.50001
        if row.factor=='ridge':
            assert geometry['ridge_m'][ia]<=100.0001 and geometry['ridge_m'][ib]>=499.9999 and dz_gap<=100.0001
        elif row.factor=='elevation':
            assert ridge_gap<=100.0001 and abs(geometry['dz_m'][ia])<=100.0001 and abs(geometry['dz_m'][ib])>=499.9999
        else:
            assert ia==ib and source_innov_gap<=.50001
        balances.append(dict(factor=row.factor,source_id=row.source_id,job_low=int(row.job_low),job_high=int(row.job_high),receiver_low=ia,receiver_high=ib,
                             distance_gap_km=distance_gap,ridge_gap_m=ridge_gap,dz_gap_m=dz_gap,background_gap_K=background_gap,
                             nearest_gap_km=nearest_gap,J_relative_max=relative_J,other_phi_gap_K=context_gap,
                             source_innovation_gap_K=source_innov_gap))
    pd.DataFrame(balances).to_csv(OUT/'independent_matching_balance.csv',index=False)
    # A response-independent optional normalization extension reuses the exact prior source list.
    rotating=[]
    months=sorted(jobs.valid_time.str[:6].unique())
    for sid,group in jobs.groupby('source_id',sort=True):
        for n,month in enumerate(months):
            hour=('00','06','12','18')[n%4]
            q=group[(group.valid_time.str[:6]==month)&(group.valid_time.str[-2:]==hour)]
            assert len(q)==2
            rotating.extend(q.to_dict('records'))
    pd.DataFrame(rotating).to_csv(OUT/'optional_normalized_D_candidate_jobs.csv',index=False)
    report=dict(status='pass', new_inference=False, new_training=False, matching_rules_all_verified=True,
                current_grid_roster_and_terrain_hashes_equal_original=True, source_ids_24_distinct=True,
                source_temperatures_or_response_used_for_selection=False,
                source_selection='Reuse the existing before-response 24-source frozen design; 8 in each relief class, geographic spread, availability and geometric support. No selection based on new contrast values.',
                selected_sources=24,candidate_source_times=2304,matched_source_times=len(points),unique_cached_times_checked=len(base_ids),
                source_candidate_flow=exclusion_summary,
                factor_support=[dict(factor=f, pairs=len(q),sources=int(q.source_id.nunique()),source_times=len(set(q.job_low)|set(q.job_high))) for f,q in pairs.groupby('factor')],
                normalized_D_extension=dict(status='prepared_not_run',source_times=len(rotating),full_domain_forwards=24*len(rotating),
                    source_threshold='.05 K/K in all four configurations and all three seeds, common support; disclose every rejected source-time',
                    definition='For each source-time and seed: mean(g_low-g_high) / g_source_native, then mean three seeds, then source-equal summary. Raw g and D both retained.',
                    selection='The prior 24-source x 24 month/UTC-rotating two-date sensitivity design, already fixed before its original responses; never choose sources using observed response differences.',
                    caveat='Not a replacement for original Figure7 D; new support and endpoint pairs differ. Existing raw-g results are complete and directly reusable.'),
                source_node_normalizer_missing_from_existing_chunks=True,
                crop_equivalence='Not assumed: spatial GroupNorm and padding mean cropped inference generally differs from full-domain inference.',
                historical_resources=dict(full_domain_forwards=51960,seconds=1520.218,cuda_peak_GiB=5785529856/2**30,
                                          current_machine_eta='Unavailable; historical NVIDIA timing is not a local CPU timing estimate.'))
    (OUT/'DESIGN_AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['status','selected_sources','candidate_source_times','matched_source_times','factor_support','source_candidate_flow']},ensure_ascii=False))


if __name__=='__main__':
    main()
