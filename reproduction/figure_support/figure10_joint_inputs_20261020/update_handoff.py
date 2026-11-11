from pathlib import Path
import json,hashlib,copy
from datetime import datetime

ROOT=Path(__file__).resolve().parent
path=ROOT.parent.parent/'TandemDA_后续章节写作衔接记录.json'
receipt=json.loads((ROOT/'delivery_receipt.json').read_text(encoding='utf-8-sig'))
assert receipt['status']=='pass'
source=path.read_bytes();data=json.loads(source.decode('utf-8-sig'))
assert data['current_section']['sha256']==receipt['backup_sha256']
rid='ED45_FIGURE10_COMPLETE_CONTROLS_AND_JOINT_INPUT'
assert not any(record['id']==rid for record in data['records'])
assert len(data['records'])==44
backup=ROOT/'TandemDA_后续章节写作衔接记录_更新前.json'
assert not backup.exists();backup.write_bytes(source)
old_records=copy.deepcopy(data['records'])
record={
 'id':rid,'topic':'图10保留背景与同几何零新息对照，并加入三种输入在三类评价对象上的结果',
 'status':'四面板图与简洁图注已替换到正文第25页，原稿已备份；数值、字号和保存哈希核查通过。',
 'main':receipt['main'],'main_sha256':receipt['main_sha256'],
 'backup':receipt['backup'],'backup_sha256':receipt['backup_sha256'],
 'figure_directory':receipt['figure_directory'],'figure_png_sha256':receipt['figure_hashes']['Figure10.png'],
 'layout':'2 rows x 2 columns','pages':33,'figure10_page':25,
 'panels':{'a':'原SNOTEL输入站与留出站分布','b':'SNOTEL留出站RMSE','c':'GHCNh永久留出站RMSE','d':'HRRR陆地格点RMSE'},
 'states':['Background','SNOTEL-only (zero)','GHCNh-only','SNOTEL-only','Joint'],
 'statistics':'分析柱高为三个种子分别评分后的RMSE均值，误差棒为样本标准差；订正背景固定，不添加种子间误差棒。',
 'same_geometry_control':'零新息仅对应SNOTEL-only位置几何；不能把它当作GHCNh-only或Joint的同几何对照。',
 'figure_contract':{
     'original_question':'冻结模型利用SNOTEL新息的附加作用，以真实新息、同几何零新息和背景比较支撑。',
     'additional_question':'保留原GHCNh输入并加入SNOTEL，对两类留出站与HRRR陆地格点分别有何影响。',
     'future_revision_rule':'增加结果时先保留原科学问题的必要对照，再核对统计口径、全部评价对象和正文面板引用；不得用输入方案比较替代同几何新息对照。'},
 'source_width_cm':16.2,'source_height_cm':14.8,'word_width_cm':16.199555555555555,
 'map_data_extent_symbols_and_physical_size_preserved':True,'original_font_sizes_preserved':True,
 'font_sizes_pt':{'tick_and_value_labels':7.2,'rmse_axis':7.85,'panels':9,'elevation_ticks':6.5},
 'main_changes':['图10图片与图注','4.5与5.3补充图10（b—d）引用'],
 'figures_1_to_9_unchanged':True,'native_math_tables_and_supplement_unchanged':True,
 'original_standalone_images_preserved':True,'new_training_or_inference':False,
 'qa':str(ROOT/'final_qa.json'),'delivery_receipt':str(ROOT/'delivery_receipt.json'),
 'revision_note':receipt['revision_note']}
data['records'].append(record)
data['last_updated']=datetime.now().astimezone().isoformat()
data['latest_revision_record']=rid
data['current_section'].update({'sha256':receipt['main_sha256'],'source_sha256':receipt['backup_sha256'],
                                'latest_caption_record':rid,'latest_figure_record':rid,'latest_figure_callout_record':rid})
data['status']='现行正文33页，图10第25页为两行两列完整对照图，保留SNOTEL站点分布、订正背景及同几何零新息，并展示三种真实输入在三类评价对象上的RMSE。原字号及地图实际尺寸保留；极简补充材料4页未变。ED44的科学解释和新增试验待办继续有效。'
data['figure10_complete_controls_delivery_20261020']=copy.deepcopy(record)
assert data['records'][:-1]==old_records
assert path.read_bytes()==source
temp=ROOT/'handoff_updated.tmp'
temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
temp.replace(path)
result={'status':'pass','records':45,'record':rid,'path':str(path),
        'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'backup':str(backup),
        'historical_records_preserved':True}
(ROOT/'handoff_update_receipt.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'status':'pass','record':rid,'records':45},ensure_ascii=False))
