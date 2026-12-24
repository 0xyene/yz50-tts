# Runs pipeline.distill on Colab from the Mac; the clips it keeps are copied off the VM as it goes and put back on a new VM.
#   python3 exp/distill_drive.py --bundle DIR --local ~/Desktop/yz50-tts-v2-runs/me_distill --n 8000
import os, sys, time, argparse, subprocess, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drive import C, HERE, sh, say, alive, acquire

REMOTE = '/content/me_distill'

def remote_files(s):
    _, o = sh([C, 'ls', '-s', s, REMOTE], timeout=120, inp='')
    return [l.strip() for l in o.splitlines() if l.strip() and not l.startswith('[') and not l.strip().endswith('/')]

def pull(s, local):
    os.makedirs(local, exist_ok=True)
    for f in remote_files(s):
        # shards are written once (skip if we have them); logs and reports change, so always refresh
        if f.startswith('train_') and f.endswith('.npz') and os.path.exists(f'{local}/{f}'): continue
        sh([C, 'download', '-s', s, f'{REMOTE}/{f}', f'{local}/{f}.new'], timeout=600, inp='')
        if os.path.exists(f'{local}/{f}.new'): os.replace(f'{local}/{f}.new', f'{local}/{f}')
    sh(['rclone', 'copy', local, 'gdrive:yz50-demo-day/tokens/me_distill'], timeout=900)

def push(s, local):
    if not os.path.isdir(local) or not os.listdir(local): return
    sh(f"printf '%s\\n' '!mkdir -p {REMOTE}' | {C} exec -s {s} --timeout 120", timeout=300)
    for f in sorted(os.listdir(local)):
        if f.endswith('.new'): continue
        sh([f'{HERE}/colab_put.sh', s, f'{local}/{f}', f'{REMOTE}/{f}'], timeout=1800)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', required=True); ap.add_argument('--local', required=True)
    ap.add_argument('--gpu', nargs='+', default=['A100']); ap.add_argument('--session', default='lab')
    ap.add_argument('--n', type=int, default=8000); ap.add_argument('--shards', default='101 107')
    ap.add_argument('--wait', type=int, default=180); ap.add_argument('--sync', type=int, default=300)
    a = ap.parse_args(); s = a.session
    while True:
        if not alive(s):
            acquire(s, a.gpu, a.wait)
            _, o = sh([f'{HERE}/setup_vm.sh', s, a.bundle], timeout=3600); say('setup done')
            push(s, a.local)
        cell = ('%%bash\ncd /content/repo && pip -q install voxcpm faster-whisper 2>&1 | tail -1\n'
                # faster-whisper needs CUDA 12 cuBLAS/cuDNN; Colab's image has other versions, the pip wheels are found this way
                'export LD_LIBRARY_PATH=$(python -c "import os, nvidia.cublas.lib as a, nvidia.cudnn.lib as b; '
                'print(a.__path__[0] + \':\' + b.__path__[0])"):$LD_LIBRARY_PATH\n'
                f'python -m pipeline.distill --me /content/me_raw --out {REMOTE} --n {a.n} --text_shards {a.shards} 2>&1')
        say('distill running')
        run = subprocess.Popen([C, 'exec', '-s', s, '--timeout', '0'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
        run.stdin.write(cell + '\n'); run.stdin.close()
        th = threading.Thread(target=lambda: [say('vm: ' + l.rstrip()) for l in run.stdout], daemon=True); th.start()
        while run.poll() is None:
            time.sleep(a.sync)
            if alive(s): pull(s, a.local)
        th.join(timeout=10)
        if alive(s): pull(s, a.local)
        say(f'exec ended with {run.returncode}')
        if os.path.exists(f'{a.local}/report.json') and run.returncode == 0: say('distill finished'); break
        time.sleep(30)
