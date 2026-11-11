"""Exercise Bash submission wiring with an isolated mock sbatch. No Slurm jobs run."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess


ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True);p.add_argument('--bash',default=shutil.which('bash'))
    a=p.parse_args();out=Path(a.output).resolve()
    if out.exists():raise FileExistsError('Choose a fresh job-check directory')
    out.mkdir(parents=True)
    for script in sorted((ROOT/'job').glob('*.sh')):
        subprocess.run([a.bash,'-n',str(script)],check=True,cwd=ROOT)
    mock=out/'mock_env.sh'
    mock.write_text('''sbatch() {
  local n
  n=$(cat "$MOCK_COUNTER")
  n=$((n+1))
  printf '%s\\n' "$n" > "$MOCK_COUNTER"
  printf '%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\n' "$n" "${MODEL_NAME:--}" "${EXPERIMENT:--}" "${SEED:--}" "${CANDIDATE:-0}" "${NO_BACKGROUND:-0}" "${RESUME:-0}" "${SINGLE_SCALE:--}" "$*" >> "$MOCK_LOG"
  printf '%s;mock-cluster\\n' "$n"
}
python() {
  if [[ "$*" == *'tandem_reset.workflow verify-pilot'* ]]; then
    echo 'MOCK: pilot completion gate supplied by test fixture'
  elif [[ "$*" == *'tandem_reset.prepare'* || "$*" == *'tandem_reset.audit'* || "$*" == *'check_installation.py'* ]]; then
    printf '%s\\n' "$*" >> "$MOCK_RUNTIME_LOG"
  else
    echo 'Unexpected mock Python call' >&2; return 2
  fi
}
''',encoding='utf-8',newline='\n')
    conda=out/'conda.sh'
    conda.write_text('conda() { [[ "$*" == "activate ddpm" ]]; }\n',encoding='utf-8',newline='\n')
    counter=out/'counter.txt';counter.write_text('8000\n',encoding='ascii')
    log=out/'mock_submissions.tsv'
    env=dict(os.environ,BASH_ENV=mock.as_posix(),MOCK_COUNTER=counter.as_posix(),MOCK_LOG=log.as_posix(),
             CODE_DIR=ROOT.as_posix(),PROJECT_DIR=out.as_posix(),CONDA_SH=conda.as_posix(),CONDA_ENV='ddpm',
             DATA_CONFIG=(ROOT/'configs/server.json').as_posix(),RESET_RUN_TAG='mock_pilot',GPUS='4',
             RUN_ROOT=(out/'run').as_posix(),GPU_PARTITION='gpu_4090',CPU_PARTITION='intel',
             MOCK_RUNTIME_LOG=(out/'runtime.log').as_posix())
    for name in ('MODEL_NAME','EXPERIMENT','SEED','CANDIDATE','NO_BACKGROUND','RESUME','SINGLE_SCALE'):
        env.pop(name,None)
    for name in ('WORKERS','PREPARE_WORKERS','AUDIT_WORKERS','TRAIN_CPUS','PREPARE_CPUS'):
        env.pop(name,None)
    def run(script,extra=None,success=True):
        result=subprocess.run([a.bash,str(ROOT/'job'/script)],cwd=ROOT,env=dict(env,**(extra or {})),
                              text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf-8')
        if (result.returncode==0)!=success:raise AssertionError(f'{script}: {result.stdout}')
        return result.stdout
    run('submit_pilot.sh');run('submit_pilot.sh',success=False)
    run('submit_remaining.sh');run('submit_remaining.sh',success=False)
    rows=list(csv.reader(log.open(encoding='utf-8'),delimiter='\t'))
    assert len(rows)==24  # 21 fits + prepare + preflight + scale selector.
    fits=[r for r in rows if r[-1].endswith('/train.sh')]
    assert len(fits)==21 and len({r[1] for r in fits})==21
    assert '--partition=intel' in rows[0][-1] and '--gpus=' not in rows[0][-1]
    assert '--cpus-per-task=12' in rows[0][-1]
    assert '--dependency=afterok:8001' in rows[1][-1]
    assert all('--dependency=afterok:8002' in r[-1] for r in rows[2:4])
    assert all('--gpus=4' in r[-1] and '--partition=gpu_4090' in r[-1] for r in fits)
    assert all('--cpus-per-task=28' in r[-1] for r in [rows[1],*fits])
    assert all('infer' not in r[-1] for r in rows)
    candidates=[r for r in fits if r[4]=='1']
    assert [int(r[7]) for r in candidates]==[5,15,30,50,100]
    selector=next(r for r in rows if r[-1].endswith('/select_scale.sh'))
    assert '--dependency=afterok:'+':'.join(r[0] for r in candidates) in selector[-1]
    selected=[r for r in fits if r[2] in ('S','F') and r[4]=='0']
    assert len(selected)==5 and all('--dependency=afterok:'+selector[0] in r[-1] for r in selected)
    assert {r[1] for r in fits if r[5]=='1'}=={'A_eq_noBG_seed2026','B_noBG_seed2026'}
    resume={'EXPERIMENT':'B','SEED':'2026','MODEL_NAME':'B_seed2026'}
    run('submit_resume.sh',resume,success=False)
    last=out/'run/models/B_seed2026/last.pt';last.parent.mkdir(parents=True);last.write_text('mock',encoding='ascii')
    run('submit_resume.sh',resume)
    resumed=list(csv.reader(log.open(encoding='utf-8'),delimiter='\t'))[-1]
    assert resumed[6]=='1' and '--gpus=4' in resumed[-1]
    run('prepare.sh',{'SLURM_CPUS_PER_TASK':'12'})
    commands=(out/'runtime.log').read_text(encoding='utf-8').splitlines()
    assert len(commands)==3 and all('--workers 12' in line for line in commands)
    run('submit_pilot.sh',{'RUN_ROOT':(out/'two_gpu_run').as_posix(),'GPUS':'2'})
    two=list(csv.reader(log.open(encoding='utf-8'),delimiter='\t'))[-4:]
    assert all('--cpus-per-task=14' in r[-1] for r in two[1:])
    run('submit_pilot.sh',{'RUN_ROOT':(out/'override_run').as_posix(),'GPUS':'3',
                          'PREPARE_WORKERS':'6','AUDIT_WORKERS':'8'})
    override=list(csv.reader(log.open(encoding='utf-8'),delimiter='\t'))[-4:]
    assert '--cpus-per-task=8' in override[0][-1]
    assert all('--cpus-per-task=21' in r[-1] for r in override[1:])
    for name,value in (('WORKERS','-1'),('PREPARE_WORKERS','0'),('AUDIT_WORKERS','bad')):
        run('submit_pilot.sh',{name:value,'RUN_ROOT':(out/'invalid_run').as_posix()},success=False)
    shell='source "$CODE_DIR/job/_common.sh"; train_args; printf "%s\\n" "${TRAIN_ARGS[@]}"'
    arguments=subprocess.run([a.bash,'-c',shell],cwd=ROOT,env=env,check=True,
                             stdout=subprocess.PIPE,text=True,encoding='utf-8').stdout.splitlines()
    assert arguments[arguments.index('--workers')+1]=='6'
    result={'status':'PASS','bash_scripts':len(list((ROOT/'job').glob('*.sh'))),
            'pilot_jobs':4,'total_training_fits':21,'total_jobs_before_resume':24,
            'four_gpu_override':True,'afterok_dependencies':True,'duplicate_submission_refused':True,
            'default_workers_per_gpu':6,'prepare_and_audit_workers':12,
            'cpu_allocation_two_gpu':14,'cpu_allocation_four_gpu':28,
            'prepare_cpu_allocation_tracks_max_worker_count':True,'worker_arguments_reach_prepare_audit_train':True,
            'missing_resume_refused':True,'resume_submission':True,'automatic_test_inference':False,
            'execution':'mock sbatch only; production GPU and Slurm execution not tested'}
    (out/'job_validation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
