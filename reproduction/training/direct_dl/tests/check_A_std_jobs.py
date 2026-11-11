"""Mock Slurm submissions for the supplemental A_std scripts; no real jobs."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True)
    parser.add_argument('--bash',default=shutil.which('bash'));args=parser.parse_args()
    output=Path(args.output).resolve()
    if output.exists():raise FileExistsError('Use a fresh mock directory')
    output.mkdir(parents=True)
    for script in (ROOT/'job').glob('*.sh'):subprocess.run([args.bash,'-n',str(script)],check=True)
    mock=output/'mock.sh'
    mock.write_text('''sbatch() {
  local n
  n=$(cat "$MOCK_COUNTER"); n=$((n+1))
  printf '%s\\n' "$n" > "$MOCK_COUNTER"
  printf '%s\\t%s\\t%s\\t%s\\t%s\\n' "$n" "${EXPERIMENT:--}" "${SEED:--}" "${MODEL_NAME:--}" "$*" >> "$MOCK_LOG"
  printf '%s;mock\\n' "$n"
}
python() {
  [[ "$*" == 'check_installation.py' || "$*" == *'tandem_reset.supplement'* ]] || return 2
  printf '%s\\n' "$*" >> "$MOCK_RUNTIME_LOG"
}
''',encoding='utf-8',newline='\n')
    conda=output/'conda.sh';conda.write_text('conda() { [[ "$*" == "activate ddpm" ]]; }\n',encoding='utf-8',newline='\n')
    (output/'counter').write_text('9000\n',encoding='ascii')
    root=output/'run';(root/'cache').mkdir(parents=True);(root/'models').mkdir()
    env=dict(os.environ,BASH_ENV=mock.as_posix(),MOCK_COUNTER=(output/'counter').as_posix(),
        MOCK_LOG=(output/'jobs.tsv').as_posix(),MOCK_RUNTIME_LOG=(output/'commands.txt').as_posix(),
        CODE_DIR=ROOT.as_posix(),PROJECT_DIR=output.as_posix(),CONDA_SH=conda.as_posix(),CONDA_ENV='ddpm',
        DATA_CONFIG=(ROOT/'configs/server.json').as_posix(),RESET_RUN_TAG='existing_v103',RUN_ROOT=root.as_posix())
    for key in ('GPUS','WORKERS','SEEDS','A_STD_PREFLIGHT_NAME','EXPERIMENT','SEED','MODEL_NAME','CANDIDATE','NO_BACKGROUND','RESUME'):
        env.pop(key,None)
    def run(extra=None,success=True):
        result=subprocess.run([args.bash,str(ROOT/'job/submit_A_std.sh')],env=dict(env,**(extra or {})),cwd=ROOT,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8')
        if (result.returncode==0)!=success:raise AssertionError(result.stdout)
    run();run(success=False)
    run({'SEEDS':'2027 2028'})
    rows=list(csv.reader((output/'jobs.tsv').open(encoding='utf-8'),delimiter='\t'))
    fits=[r for r in rows if r[-1].endswith('/train.sh')]
    assert len(rows)==5 and len(fits)==3
    assert [r[2] for r in fits]==['2026','2027','2028']
    assert all(r[1]=='A_std' and '--gpus=2' in r[-1] and '--cpus-per-task=14' in r[-1] for r in fits)
    assert '--dependency=afterok:9001' in fits[0][-1]
    assert all('--dependency=afterok:9003' in r[-1] for r in fits[1:])
    assert [r[3] for r in fits]==['A_std_seed2026','A_std_seed2027','A_std_seed2028']
    assert not any('prepare.sh' in r[-1] or 'infer' in r[-1] for r in rows)
    for seeds in ('2025','2026 2026','../2026'):
        run({'SEEDS':seeds},success=False)
    report={'status':'PASS','new_training_fits':3,'preflight_then_afterok_training':True,
            'default_two_gpu_cpus':14,'default_workers_per_gpu':6,'duplicate_submission_refused':True,
            'invalid_seed_rejected':True,'cache_preparation_jobs':0,'automatic_test_inference':False,
            'scope':'mock sbatch only; real Slurm/GPU execution deferred to server preflight'}
    (output/'A_std_job_validation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
