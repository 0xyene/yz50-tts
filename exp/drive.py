# Runs the lab queue on Colab from the Mac and keeps the results safe.
#   python3 exp/drive.py --bundle DIR --local ~/Desktop/yz50-tts-v2-runs/lab --gpu A100 --variants base modern ...
# - waits for the GPU (retries every few minutes), sets up the VM (exp/setup_vm.sh)
# - runs lab.py on the remaining variants; lab.py skips finished ones and resumes from its last eval
# - every few minutes copies results.json, logs and sample wavs to the Mac and to Drive (rclone remote gdrive:)
# - if the VM is lost, gets a new one and continues
import os, sys, json, time, argparse, subprocess, threading

C = os.path.expanduser('~/.local/bin/colab')
HERE = os.path.dirname(os.path.abspath(__file__))

def sh(cmd, timeout=None, inp=None):
    try:
        r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout, input=inp)
    except subprocess.TimeoutExpired:
        return 124, 'timeout'                         # a Colab request can hang for good; give up on it and try again
    return r.returncode, r.stdout + r.stderr

def say(m): print(time.strftime('%H:%M:%S'), m, flush=True)

def alive(s):
    _, o = sh([C, 'sessions'], timeout=120, inp='')
    return f'[{s}]' in o

def acquire(s, gpus, wait):
    while True:
        for g in gpus:
            g0, *extra = g.split('+')                    # e.g. 'A100+highmem' asks for the high-RAM machine shape
            _, o = sh([C, 'new', '-s', s, '--gpu', g0] + (['--high-mem'] if 'highmem' in extra else []), timeout=600, inp='')
            if alive(s): say(f'got {g}'); return g
        say(f'no {"/".join(gpus)} free, retrying in {wait}s'); time.sleep(wait)

def pull(s, remote, local, names):
    os.makedirs(f'{local}/wav', exist_ok=True)
    sh([C, 'download', '-s', s, f'{remote}/results.json', f'{local}/results.json.new'], timeout=300, inp='')
    if os.path.exists(f'{local}/results.json.new'):
        try:
            json.load(open(f'{local}/results.json.new')); os.replace(f'{local}/results.json.new', f'{local}/results.json')
        except Exception: pass
    done = set(json.load(open(f'{local}/results.json'))) if os.path.exists(f'{local}/results.json') else set()
    for v in names:
        sh([C, 'download', '-s', s, f'{remote}/{v}.log', f'{local}/{v}.log'], timeout=300, inp='')
        if v in done:
            for suf in ['_0', '_1', '_2', '_demo'] + [f'_cfg{x}_{i}' for x in (1.5, 2.0, 3.0) for i in ('0', 'demo')]:
                f = f'{local}/wav/{v}{suf}.wav'
                if not os.path.exists(f): sh([C, 'download', '-s', s, f'{remote}/wav/{v}{suf}.wav', f], timeout=300, inp='')
    # (no Drive copy from the Mac: its rclone has read-only Drive access; browser sessions write to Drive directly)
    return done

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', required=True); ap.add_argument('--local', required=True)
    ap.add_argument('--gpu', nargs='+', default=['A100']); ap.add_argument('--session', default='lab')
    ap.add_argument('--variants', nargs='+', required=True); ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--wait', type=int, default=180); ap.add_argument('--sync', type=int, default=300)
    a = ap.parse_args()
    s, remote = a.session, '/content/runs/lab'
    os.makedirs(a.local, exist_ok=True)
    while True:
        done = set(json.load(open(f'{a.local}/results.json'))) if os.path.exists(f'{a.local}/results.json') else set()
        todo = [v for v in a.variants if v not in done]
        if not todo: say('all variants done'); break
        if not alive(s):
            acquire(s, a.gpu, a.wait)
            rc, o = sh([f'{HERE}/setup_vm.sh', s, a.bundle], timeout=3600)
            say('setup: ' + o.strip().splitlines()[-1] if o.strip() else 'setup: no output')
            if os.path.exists(f'{a.local}/results.json'):        # carry finished results onto the new VM so they are skipped
                sh(f"printf '%s\\n' '!mkdir -p {remote}' | {C} exec -s {s} --timeout 120", timeout=300)
                sh([C, 'upload', '-s', s, f'{a.local}/results.json', f'{remote}/results.json'], timeout=300, inp='')
        cell = (f"!cd /content/repo && python exp/lab.py --variant {' '.join(todo)} --data /content/data/alania --out {remote} "
                f"--steps {a.steps} 2>&1 | grep --line-buffered -E 'params|eval|score|cfg |resumed|Error|Traceback'")
        say('running: ' + ' '.join(todo))
        run = subprocess.Popen([C, 'exec', '-s', s, '--timeout', '0'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
        run.stdin.write(cell + '\n'); run.stdin.close()
        def echo():
            for line in run.stdout: say('vm: ' + line.rstrip())
        th = threading.Thread(target=echo, daemon=True); th.start()
        while run.poll() is None:
            time.sleep(a.sync)
            if alive(s): pull(s, remote, a.local, a.variants)
        th.join(timeout=10)
        if alive(s): pull(s, remote, a.local, a.variants)
        say(f'exec ended with {run.returncode}')
        time.sleep(30)
