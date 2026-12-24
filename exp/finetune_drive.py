# Runs train/finetune_distill.sh on the Colab VM from the Mac (after the distillation run, on the same VM) and copies
# its scores, logs and sample audio to the Mac as it goes. Checkpoint pieces (pre_*, v1_*) must already be in /content.
#   python3 exp/finetune_drive.py --local ~/Desktop/yz50-tts-v2-runs/finetune_distill
import os, sys, time, argparse, subprocess, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drive import C, sh, say, alive

R = '/content/yz50'
CELL = r'''%%bash
set -e
cd /content
mkdir -p yz50/tokens yz50/ckpt
[ -e yz50/ckpt/pretrain_last.pt ] || { cat pre_* > yz50/ckpt/pretrain_last.pt && rm pre_*; }
[ -e yz50/ckpt/finetune_c_step01500.pt ] || { cat v1_* > yz50/ckpt/finetune_c_step01500.pt && rm v1_*; }
md5sum yz50/ckpt/pretrain_last.pt yz50/ckpt/finetune_c_step01500.pt
for d in alania me_read; do [ -e yz50/tokens/$d ] || ln -s /content/data/$d yz50/tokens/$d; done
[ -e yz50/tokens/me_distill ] || ln -s /content/me_distill yz50/tokens/me_distill
cd /content/repo
export LD_LIBRARY_PATH=$(python -c "import nvidia.cublas.lib as a, nvidia.cudnn.lib as b; print(a.__path__[0] + ':' + b.__path__[0])"):$LD_LIBRARY_PATH
bash train/finetune_distill.sh /content/yz50 2>&1 | grep --line-buffered -vE "^adım .*(loss|lr)" | tee -a /content/yz50/finetune_distill.log
'''

def pull(s, local):
    os.makedirs(f'{local}/wav', exist_ok=True)
    for f in ['finetune_distill.log', 'eval/v2/blend.json', 'v2_clean_log.json', 'v2_distill_log.json']:
        sh([C, 'download', '-s', s, f'{R}/{f}', f'{local}/{os.path.basename(f)}'], timeout=300, inp='')
    _, o = sh([C, 'ls', '-s', s, f'{R}/eval/v2'], timeout=120, inp='')
    for w in [l.strip() for l in o.splitlines() if l.strip().endswith('.wav')]:
        if not os.path.exists(f'{local}/wav/{w}'): sh([C, 'download', '-s', s, f'{R}/eval/v2/{w}', f'{local}/wav/{w}'], timeout=300, inp='')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--local', required=True); ap.add_argument('--session', default='lab'); ap.add_argument('--sync', type=int, default=300)
    a = ap.parse_args(); s = a.session
    assert alive(s), 'no VM'
    run = subprocess.Popen([C, 'exec', '-s', s, '--timeout', '0'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
    run.stdin.write(CELL + '\n'); run.stdin.close()
    th = threading.Thread(target=lambda: [say('vm: ' + l.rstrip()) for l in run.stdout], daemon=True); th.start()
    while run.poll() is None:
        time.sleep(a.sync)
        if alive(s): pull(s, a.local)
    th.join(timeout=10)
    if alive(s): pull(s, a.local)
    say(f'finetune exec ended with {run.returncode}')
