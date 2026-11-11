"""Independently verify and reuse frozen, outcome-blind multi-source responses.

The original archive is read-only. This does not load models or run inference.
Run with the configured Python runtime that contains numpy and pandas.
"""
from pathlib import Path
import hashlib
import json
import argparse
import numpy as np
import pandas as pd

SOURCE = Path('H:/TandemDA_ThreeBranch_4Fold/reset_runs/full_domain_propagation_validation_20261013_v1')
FIG7 = Path('H:/TandemDA_ThreeBranch_4Fold/workbench/paper_figures_20261015_v16/fig06_network_distance/RUN_CONTRACT.json')
OUT = Path(__file__).resolve().parent
MODELS = ('B', 'D', 'S', 'F')
SEEDS = (2026, 2027, 2028)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(name, data):
    path = OUT / name
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-checkpoints', action='store_true')
    args = parser.parse_args()
    contract = read(SOURCE / 'RUN_CONTRACT.json')
    fig7 = read(FIG7)
    assert contract['protocol_stats_sha256'] == fig7['normalization_sha256'][1]
    assert [m['experiment'] for m in contract['models']] == [m for m in MODELS for _ in SEEDS]
    assert [m['seed'] for m in contract['models']] == list(SEEDS) * 4
    latest = {m['name']: m for m in fig7['models'][3:]}
    model_checks = []
    for m in contract['models']:
        same = latest[m['name']]
        assert m['checkpoint_sha256'] == same['checkpoint_sha256']
        if args.verify_checkpoints:
            assert sha(m['checkpoint']) == m['checkpoint_sha256']
        model_checks.append(dict(name=m['name'], checkpoint_sha256=m['checkpoint_sha256'],
                                 same_as_current_figure7=True, checkpoint_bytes_checked=args.verify_checkpoints))

    original_receipts = read(SOURCE / 'RESPONSE_FILES.json')
    responses = {}
    files = []
    count = 0
    for r in original_receipts:
        # The archive moved between computers; recover by basename, then verify bytes.
        path = SOURCE / 'response_chunks' / Path(r['path'].replace('\\', '/')).name
        assert sha(path) == r['sha256']
        local = read(path.with_suffix('.json'))
        assert local['contract_sha256'] == sha(SOURCE / 'RUN_CONTRACT.json')
        assert local['sha256'] == r['sha256']
        with np.load(path, allow_pickle=False) as z:
            assert z['models'].tolist() == [m for m in MODELS for _ in SEEDS]
            assert z['seeds'].tolist() == list(SEEDS) * 4
            amp = int(z['amplitude_k'])
            recalculated = (z['positive_analysis_K'].astype(np.float64) - z['negative_analysis_K'].astype(np.float64)) / (2 * amp)
            np.testing.assert_array_equal(z['G'], recalculated.astype(np.float32))
            for n, job in enumerate(z['job_ids']):
                key = (amp, int(job))
                assert key not in responses
                responses[key] = z['G'][:, n, :int(z['receiver_counts'][n])].astype(np.float64)
        count += r['forwards']
        files.append(dict(path=str(path), sha256=r['sha256']))
    assert count == contract['total_model_forwards'] == 51960

    pairs = pd.read_csv(SOURCE / 'paired_responses_all_seeds.csv', dtype={'source_id': str, 'pair_anchor_date': str}, float_precision='round_trip')
    for row in pairs.itertuples(index=False):
        lo = responses[(1, int(row.job_low))][:, int(row.receiver_low)]
        hi = responses[(1, int(row.job_high))][:, int(row.receiver_high)]
        for im, m in enumerate(MODELS):
            for iseed, seed in enumerate(SEEDS):
                k = im * 3 + iseed
                assert lo[k] == getattr(row, f'G_low_{m}_{seed}')
                assert hi[k] == getattr(row, f'G_high_{m}_{seed}')
                assert hi[k] - lo[k] == getattr(row, f'delta_G_{m}_{seed}')

    sources = pd.read_csv(SOURCE / 'selected_sources.csv', dtype={'station_id': str})
    source_ids = sources.station_id.tolist()
    assert len(source_ids) == len(set(source_ids)) == 24
    stat = read(SOURCE / 'STATISTICS_CONTRACT.json')
    nboot = int(stat['bootstrap_replicates'])
    rng = np.random.default_rng(stat['bootstrap_seed'])
    starts = rng.integers(0, 365, size=(nboot, 53))
    days = ((starts[:, :, None] + np.arange(7)) % 365).reshape(nboot, -1)[:, :365]
    weights = np.zeros((nboot, 365), np.float64)
    np.add.at(weights, (np.repeat(np.arange(nboot), 365), days.ravel()), 1)
    source_weights = rng.multinomial(24, np.full(24, 1 / 24), size=nboot).astype(np.float64)
    contrast = {'B-D': np.array([1, -1, 0, 0]), 'S-F': np.array([0, 0, 1, -1]),
                'B-S': np.array([1, 0, -1, 0]), 'D-F': np.array([0, 1, 0, -1]),
                'terrain_by_scale_interaction': np.array([1, -1, -1, 1])}
    outputs = []
    source_outputs = []
    source_index = {sid: i for i, sid in enumerate(source_ids)}
    for factor, direction_weights in stat['direction_weights'].items():
        theta = np.zeros((4, 3))
        temporal = np.zeros((nboot, 4))
        spatial = np.zeros((nboot, 4))
        for direction, direction_weight in direction_weights.items():
            q = pairs[(pairs.factor == factor) & (pairs.direction == int(direction))]
            value = q[[f'delta_G_{m}_{seed}' for m in MODELS for seed in SEEDS]].to_numpy()
            count_sd = np.zeros((24, 365))
            sum_sd = np.zeros((24, 365, 12))
            si = np.array([source_index[x] for x in q.source_id])
            di = q.calendar_index.to_numpy(int)
            np.add.at(count_sd, (si, di), 1)
            np.add.at(sum_sd, (si, di), value)
            totals = count_sd.sum(1)
            present = totals > 0
            source_value = sum_sd.sum(1)[present] / totals[present, None]
            theta += float(direction_weight) * source_value.mean(0).reshape(4, 3)
            denominator = weights @ count_sd.T
            boot_sum = (weights @ sum_sd.transpose(1, 0, 2).reshape(365, -1)).reshape(nboot, 24, 12)
            boot_value = np.divide(boot_sum, denominator[:, :, None],
                                   out=np.full_like(boot_sum, np.nan), where=denominator[:, :, None] > 0)
            temporal += float(direction_weight) * np.nanmean(boot_value, axis=1).reshape(nboot, 4, 3).mean(2)
            source_model = source_value.reshape(present.sum(), 4, 3).mean(2)
            source_denominator = source_weights[:, present].sum(1)[:, None]
            source_numerator = np.einsum('bs,sm->bm', source_weights[:, present], source_model)
            spatial += float(direction_weight) * np.divide(source_numerator, source_denominator,
                out=np.full_like(source_numerator, np.nan), where=source_denominator>0)
            for sid, vals, n in zip(np.array(source_ids)[present], source_model, totals[present]):
                source_outputs.append(dict(factor=factor, direction=int(direction), source_id=sid, pairs=int(n),
                                           **dict(zip(MODELS, vals))))
        for name, coef in contrast.items():
            seed_values = coef @ theta
            bt = temporal @ coef
            bs = spatial @ coef
            outputs.append(dict(factor=factor, comparison=name, theta=float(seed_values.mean()),
                                time95_lower=float(np.quantile(bt, .025)), time95_upper=float(np.quantile(bt, .975)),
                                source95_lower=float(np.nanquantile(bs, .025)), source95_upper=float(np.nanquantile(bs, .975)),
                                **{f'seed{s}': float(v) for s, v in zip(SEEDS, seed_values)}))
    results = pd.DataFrame(outputs)
    reported = pd.read_csv(SOURCE / 'all_prespecified_model_contrasts.csv')
    for col in ['theta', 'time95_lower', 'time95_upper', 'source95_lower', 'source95_upper', 'seed2026', 'seed2027', 'seed2028']:
        np.testing.assert_allclose(results[col], reported[col], atol=1e-12, rtol=0)
    results.to_csv(OUT / 'independently_recomputed_raw_g_contrasts.csv', index=False)
    pd.DataFrame(source_outputs).to_csv(OUT / 'independently_recomputed_source_effects.csv', index=False)
    pairs_per_source = pairs.groupby(['factor', 'source_id']).size().rename('pairs').reset_index()
    pairs_per_source.to_csv(OUT / 'matched_source_support.csv', index=False)
    save('REUSE_AUDIT.json', dict(status='pass', new_inference=False, new_training=False,
          source_directory=str(SOURCE), current_figure7_models_match=True,
          current_figure7_normalization_sha256=fig7['normalization_sha256'][1],
          normalization_same_as_current_figure7=True, model_checks=model_checks,
          response_chunks=len(files), forward_count_verified=count, all_centered_differences_exact=True,
          all_csv_receiver_values_exact=True, aggregate_and_interval_max_abs_difference_below=1e-12,
          selected_sources=24, source_times_candidates=2304, matched_pairs=len(pairs),
          missing_for_figure7_normalized_D='Most chunks contain receivers only, not source-node response; source denominator cannot be reconstructed except two preselected full-map cases.',
          scope='Raw receiver response and matched high-minus-low effect; source-equal aggregation; temporal and source-identity intervals are separate. This is not accuracy evidence or a universal terrain effect.',
          inference_mode='Original full-domain 534x701 FP32, no translated source grid, no crop replacement',
          response_files=files, input_hashes={str(p): sha(p) for p in [SOURCE/'DESIGN_LOCKED.json', SOURCE/'RUN_CONTRACT.json', SOURCE/'STATISTICS_CONTRACT.json', SOURCE/'selected_sources.csv', SOURCE/'matched_pairs.csv', Path(__file__)]}))
    print(json.dumps(dict(status='pass', sources=24, chunks=len(files), forwards=count, pairs=len(pairs), output=str(OUT)), ensure_ascii=False))


if __name__ == '__main__':
    main()
