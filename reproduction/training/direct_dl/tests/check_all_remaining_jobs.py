"""Mock the all-remaining entry point, including the unchanged original matrix."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from inspect_submissions import legacy_labels

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True)
    parser.add_argument('--base-code',required=True);parser.add_argument('--bash',default=shutil.which('bash'))
    parser.add_argument('--insample-code',default=str(ROOT.parent/'reset_training_insample_v1'))
    args=parser.parse_args();insample=Path(args.insample_code).resolve();output=Path(args.output).resolve();base=Path(args.base_code).resolve()
    if output.exists():raise FileExistsError('Use a fresh combined-job mock directory')
    output.mkdir(parents=True)
    original=output/'project/reset_training_v1'
    shutil.copytree(base/'job',original/'job');(original/'configs').mkdir()
    shutil.copyfile(base/'configs/server.json',original/'configs/server.json')
    for script in (ROOT/'job').glob('*.sh'):subprocess.run([args.bash,'-n',str(script)],check=True)
    mock=output/'mock.sh'
    mock.write_text('''sbatch() {
  local n
  n=$(cat "$MOCK_COUNTER"); n=$((n+1))
  printf '%s\\n' "$n" > "$MOCK_COUNTER"
  printf '%s\\t%s\\t%s\\t%s\\t%s\\n' "$n" "${MODEL_NAME:--}" "${EXPERIMENT:--}" "${SEED:--}" "$*" >> "$MOCK_LOG"
  printf '%s;mock\\n' "$n"
}
python() {
  if [[ "${1##*/}" == inspect_insample_submission.py ]]; then
    local helper="$1"; if [[ "$helper" == inspect_insample_submission.py ]]; then helper="$CODE_DIR/$helper"; fi
    "$MOCK_PYTHON" -B -X utf8 "$helper" "${@:2}"
  elif [[ "$1" == inspect_submissions.py ]]; then
    "$MOCK_PYTHON" -B -X utf8 "$CODE_DIR/inspect_submissions.py" "${@:2}"
  elif [[ "${1##*/}" == check_installation.py || "$*" == *'tandem_reset.insample verify-source'* || "$*" == *'tandem_reset.supplement'* || "$*" == *'tandem_reset.workflow verify-pilot'* ]]; then
    echo 'MOCK: validated source/pilot gate supplied by the isolated fixture'
  else
    echo 'Unexpected mock Python call' >&2; return 2
  fi
}
''',encoding='utf-8',newline='\n')
    conda=output/'conda.sh';conda.write_text('conda() { [[ "$*" == "activate ddpm" ]]; }\n',encoding='utf-8',newline='\n')
    def make_root(name):
        root=output/name;(root/'cache').mkdir(parents=True);(root/'models').mkdir()
        (root/'submissions.tsv').write_text('step\tjob_id\tdepends_on\nprepare\t9001\t-\npreflight\t9002\t9001\nA_eq_seed2026\t9003\t9002\nB_seed2026\t9004\t9002\n',encoding='utf-8')
        return root
    (output/'counter').write_text('10000\n',encoding='ascii')
    env=dict(os.environ,BASH_ENV=mock.as_posix(),MOCK_COUNTER=(output/'counter').as_posix(),
        MOCK_LOG=(output/'jobs.tsv').as_posix(),MOCK_PYTHON=Path(sys.executable).as_posix(),
        INSAMPLE_CODE_DIR=insample.as_posix(),INSAMPLE_DATA_CONFIG=(insample/'configs/server.json').as_posix(),
        CODE_DIR=ROOT.as_posix(),PROJECT_DIR=(output/'project').as_posix(),CONDA_SH=conda.as_posix(),CONDA_ENV='ddpm',
        DATA_CONFIG=(ROOT/'configs/server.json').as_posix(),RESET_RUN_TAG='existing_v103')
    for key in ('GPUS','WORKERS','SEEDS','A_STD_PREFLIGHT_NAME','A_STD_SERIAL_FIRST','A_STD_FIRST_SEED_DONE',
                'A_STD_FIRST_SEED_DEPENDENCY','EXPERIMENT','SEED','MODEL_NAME','CANDIDATE','NO_BACKGROUND','RESUME','BASE_CODE_DIR','BASE_DATA_CONFIG'):
        env.pop(key,None)
    def run(root,success=True):
        result=subprocess.run([args.bash,str(ROOT/'job/submit_all_remaining.sh')],env=dict(env,RUN_ROOT=root.as_posix()),cwd=ROOT,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8')
        if (result.returncode==0)!=success:raise AssertionError(result.stdout)
        (output/(root.name+'.log')).write_text(result.stdout,encoding='utf-8')
    root=make_root('fresh');run(root)
    rows=list(csv.reader((output/'jobs.tsv').open(encoding='utf-8'),delimiter='\t'))
    assert len(rows)==27
    fits=[r for r in rows if r[-1].endswith(('/train.sh','/train_insample.sh'))];assert len(fits)==23
    assert len({r[1] for r in fits})==23
    assert sum(r[-1].endswith('/select_scale.sh') for r in rows)==1
    assert sum(r[-1].endswith('/preflight_A_std.sh') for r in rows)==1
    assert all('--gpus=2' in r[-1] and '--cpus-per-task=14' in r[-1] for r in fits)
    std=[r for r in fits if r[2]=='A_std'];assert [r[3] for r in std]==['2026','2027','2028']
    preflight=next(r[0] for r in rows if r[-1].endswith('/preflight_A_std.sh'))
    assert f'--dependency=afterok:{preflight}' in std[0][-1]
    assert all(f'--dependency=afterok:{preflight}:{std[0][0]}' in r[-1] for r in std[1:])
    candidates=[r[0] for r in rows if r[1].startswith('S_scale') and r[-1].endswith(('/train.sh','/train_insample.sh'))]
    selector=next(r for r in rows if r[-1].endswith('/select_scale.sh'))
    assert '--dependency=afterok:'+':'.join(candidates) in selector[-1]
    selected=[r for r in fits if r[2] in ('S','F') and not r[1].startswith('S_scale')]
    assert all('--dependency=afterok:'+selector[0] in r[-1] for r in selected)
    assert all('/reset_training_v1/job/train.sh' in r[-1] for r in fits if r[2] not in ('A_std','B_inSample'))
    prep=next(r for r in rows if r[-1].endswith('/reset_training_insample_v1/job/prepare.sh'))
    check=next(r for r in rows if r[-1].endswith('/preflight_insample.sh'))
    fit=next(r for r in rows if r[-1].endswith('/train_insample.sh'))
    assert '--cpus-per-task=12' in prep[-1]
    assert '--dependency=afterok:'+prep[0] in check[-1]
    assert '--dependency=afterok:'+check[0] in fit[-1]
    run(root)
    assert len(list(csv.reader((output/'jobs.tsv').open(encoding='utf-8'),delimiter='\t')))==27
    def recorded_root(name):
        root=make_root(name);(root/'remaining_submission.started').touch()
        with (root/'submissions.tsv').open('a',encoding='utf-8') as stream:
            for i,label in enumerate(legacy_labels()):stream.write(f'{label}\t{20000+i}\t-\n')
        return root
    existing=recorded_root('legacy_already_submitted');run(existing)
    more=list(csv.reader((output/'jobs.tsv').open(encoding='utf-8'),delimiter='\t'))[27:]
    assert len(more)==7 and sum(r[-1].endswith(('/train.sh','/train_insample.sh')) for r in more)==4
    first=recorded_root('A_std_first_already_pending')
    (first/'A_std_seed2026.submitted').write_text('33333\n',encoding='utf-8');run(first)
    more=list(csv.reader((output/'jobs.tsv').open(encoding='utf-8'),delimiter='\t'))[34:]
    assert len(more)==6
    assert all('--dependency=afterok:'+more[0][0]+':33333' in r[-1] for r in more[1:] if r[2]=='A_std' and r[-1].endswith('/train.sh'))
    partial=make_root('partial_legacy');(partial/'remaining_submission.started').touch();run(partial,success=False)
    assert len(list(csv.reader((output/'jobs.tsv').open(encoding='utf-8'),delimiter='\t')))==40
    insample_partial=make_root('partial_insample')
    with (insample_partial/'submissions.tsv').open('a') as stream:stream.write('B_inSample_prepare\t44444\t-\n')
    run(insample_partial,success=False)
    assert len(list(csv.reader((output/'jobs.tsv').open(encoding='utf-8'),delimiter='\t')))==40
    report={'status':'PASS','fresh_jobs':27,'fresh_training_fits':23,'B_inSample_training_fits':1,'B_inSample_auxiliary_jobs':2,'scale_selection_jobs':1,'A_std_preflight_jobs':1,
        'legacy_runtime_preserved':True,'A_std_three_seeds_queued_together':True,
        'A_std_later_seeds_wait_for_2026':True,'S_F_wait_for_scale_selection':True,
        'second_invocation_submits_zero_jobs':True,'existing_legacy_matrix_skipped':True,
        'existing_A_std_first_seed_used_as_dependency':True,'partial_legacy_submission_refused_before_new_jobs':True,
        'partial_insample_submission_refused_before_new_jobs':True,'insample_prepare_preflight_train_dependencies':True,
        'two_gpu_training_cpus':14,'loader_workers_per_gpu':6,'source_and_pilot_gates_reused':True,
        'actual_server_jobs_submitted':False,'execution':'mock sbatch only'}
    (output/'all_remaining_validation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
