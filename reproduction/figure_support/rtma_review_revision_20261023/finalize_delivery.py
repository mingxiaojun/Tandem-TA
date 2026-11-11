from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
PAPER = Path(r'C:\Users\mingx\Desktop\AI资料同化\论文初稿')
FIGURES = PAPER / '论文配图_RTMA_Single15_20261022'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

qa = json.loads((ROOT / 'QA.json').read_text(encoding='utf-8'))
build = json.loads((ROOT / 'build_receipt.json').read_text(encoding='utf-8'))
assert qa['documents']['main']['pages'] == 29
assert qa['documents']['supp']['pages'] == 6
for key in ('main', 'supp'):
    assert sha(build[key]['output']) == qa['documents'][key]['sha256']
    assert sha(build[key]['source']) == build[key]['source_sha256']
qa['status'] = 'PASS'
qa['visual_review'] = {
    'main_pages_inspected': list(range(1, 30)),
    'supp_pages_inspected': list(range(1, 7)),
    'main_focused_full_page_checks': [15, 17, 24],
    'supp_final_pagination_full_page_checks': [4, 5, 6],
    'supp_table_note_orphan_resolved': True,
    'figure4_colorbar_delta_and_original_fonts_verified': True,
    'no_observed_clipping_or_overlap': True,
}
qa['scientific_review'] = {
    'framework_main_support_roles': 'TandemDA framework; Single15 main configuration; FiveScale terrain and SNOTEL supporting tests',
    'five_scale_direct_comparison': 'Existing paired station and RTMA intervals; no new experiment',
    'reference_limits': 'HRRR training supervision and RTMA operational-analysis agreement distinguished; RTMA not fully independent truth',
    'zero_innovation_limits': 'Conditional contrast under fixed input geometry, not complete causal separation',
    'retained_limits': 'Stage1+OI tuning boundary; holdout comparison interval crossing zero at full coverage; SNOTEL tradeoffs; terrain response versus accuracy',
    'reproduction_details': 'RTMA archive/object identifiers and Gaussian support normalization clarified',
}
save(ROOT / 'QA.json', qa)

manifest_path = FIGURES / 'figure_manifest.json'
manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
entry = next(x for x in manifest['figures'] if x['number'] == 4)
delivery = []
for key in ('main', 'supp'):
    b = build[key]
    delivery.append({'kind': key, 'source': b['output'], 'target': b['source'],
                     'before_sha256': b['source_sha256'], 'after_sha256': b['output_sha256']})
for item in entry['files']:
    name = item['delivery_name']
    old = FIGURES / name
    new = ROOT / 'figures' / 'fig04' / name
    assert sha(old) == item['sha256'], f'Figure source changed: {name}'
    delivery.append({'kind': 'figure4', 'source': str(new), 'target': str(old),
                     'before_sha256': sha(old), 'after_sha256': sha(new)})
    item['source'] = str(new)
    item['sha256'] = sha(new)
    item['bytes'] = new.stat().st_size
entry['changes'] += ' 2026-10-23：地图共用色标修正为ΔRMSE (K)，仅改变标注，数据、字号、图形和尺寸不变。'
entry['label_only_revision'] = qa['figure4']
new_manifest = ROOT / 'figure_manifest.json'
save(new_manifest, manifest)
delivery.append({'kind': 'figure_manifest', 'source': str(new_manifest), 'target': str(manifest_path),
                 'before_sha256': sha(manifest_path), 'after_sha256': sha(new_manifest)})
save(ROOT / 'delivery_plan.json', {'status': 'READY', 'files': delivery})
print(json.dumps({'qa': qa['status'], 'files': len(delivery), 'pages': [29, 6]}, ensure_ascii=False))
