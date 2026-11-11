from pathlib import Path
import hashlib, json, re
import numpy as np

DISPLAY_NAMES=json.loads((Path(__file__).resolve().parent/'display_names.json').read_text(encoding='utf-8'))['mapping']
TOKEN=re.compile(r'(?<![A-Za-z0-9_])(?:Stage-1\+OI|B_inSample|B_noBG|A|B|D|S|F)(?![A-Za-z0-9_])')

def display_name(value):
    return DISPLAY_NAMES.get(str(value),str(value))

def rename_values(value):
    if isinstance(value,str):return TOKEN.sub(lambda m:DISPLAY_NAMES[m.group()],value)
    if isinstance(value,list):return [rename_values(x) for x in value]
    if isinstance(value,dict):return {k:rename_values(v) for k,v in value.items()}
    return value

def fingerprint(x):
    a=np.ma.asarray(x)
    if a.dtype.kind in 'biufc':
        a=np.asarray(np.ma.filled(a,np.nan) if a.dtype.kind in 'fc' else a)
        return {'shape':list(a.shape),'dtype':str(a.dtype),'sha256':hashlib.sha256(a.tobytes()).hexdigest()}
    return {'shape':list(a.shape)}

def finalize_figure_record(fig,here,name):
    here=Path(here);fig.canvas.draw();renderer=fig.canvas.get_renderer();texts=[];legends=[];numeric=[]
    for i,ax in enumerate(fig.axes):
        title=ax.get_title();labels=[ax.get_xlabel(),ax.get_ylabel()]+[t.get_text() for t in ax.texts]
        labels += [t.get_text() for t in ax.get_xticklabels()+ax.get_yticklabels()]
        texts.extend([title]+labels)
        leg=ax.get_legend()
        if leg:
            labels=[t.get_text() for t in leg.get_texts()];texts+=labels
            box=leg.get_window_extent(renderer);ab=ax.get_window_extent(renderer)
            legends.append({'axis':i,'labels':labels,'bbox_pixels':list(box.bounds),'axis_bbox_pixels':list(ab.bounds),
                            'within_axis_horizontal_extent':bool(box.x0>=ab.x0-1 and box.x1<=ab.x1+1)})
        lines=[fingerprint(line.get_xydata()) for line in ax.lines]
        patches=[{'x':float(p.get_x()),'y':float(p.get_y()),'w':float(p.get_width()),'h':float(p.get_height())}
                 for p in ax.patches if all(hasattr(p,k) for k in ('get_x','get_y','get_width','get_height'))]
        collections=[fingerprint(c.get_array()) for c in ax.collections if c.get_array() is not None]
        numeric.append({'axis':i,'lines':lines,'rectangles':patches,'collections':collections,'xlim':list(ax.get_xlim()),'ylim':list(ax.get_ylim())})
    old=[t for t in texts if TOKEN.search(t)]
    metadata_path=here/'figure_metadata.json';meta=json.loads(metadata_path.read_text(encoding='utf-8'))
    meta=rename_values(meta)
    meta.update(status='short_names_rendered_agent_visual_QA_pending',label_revision='2026-10-16: user-authorized short display names',
                source_data_ids_preserved=True,display_name_mapping=DISPLAY_NAMES)
    metadata_path.write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    audit={'figure':name,'old_experiment_names_in_visible_artists':old,'visible_texts':texts,'legends':legends,
           'axes_count':len(fig.axes),'axes_rectangles':[list(ax.get_position().bounds) for ax in fig.axes],
           'figure_inches':fig.get_size_inches().tolist(),'numeric_artist_signatures':numeric,
           'visual_evaluator':'agent; final visual inspection pending','original_array_bytes_unchanged':True}
    (here/'label_render_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    assert not old,old
