# Run a train/ notebook as a plain script (Colab from the command line, where Drive does not mount), with settings changed from outside.
#   python train/run.py v2_1_finetune_clean --root /content/yz50 RUN="'v2_distill'" EXTRA="[(f'{ROOT}/tokens/me_read', 20)]"
# --root replaces the Drive folder. KEY=VALUE pairs are Python and are applied right after the notebook's settings cell.
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build import cells

DRIVE = '/content/drive/MyDrive/yz50-demo-day'

def run(name, root, changes):
    ns, used = {'__name__': '__main__'}, False
    for tag, src in cells(name + '.py'):
        if tag == 'colab':                     # keep the CUDA library loading, drop shell lines and the Drive mount
            src = '\n'.join(l for l in src.splitlines() if not l.startswith(('!', 'from google.colab', 'drive.mount')))
        exec(compile(src.replace(DRIVE, root), f'{name} [{tag}]', 'exec'), ns)
        if tag == 'config':
            for c in changes:
                k, v = c.split('=', 1)
                assert k in ns, f'{name} has no setting called {k}'
                ns[k] = eval(v, ns); print(f'{k} = {ns[k]!r}')
            used = True
    assert used, 'no settings cell'
    return ns

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('name'); ap.add_argument('--root', required=True); ap.add_argument('changes', nargs='*')
    a = ap.parse_args(); run(a.name, os.path.abspath(a.root), a.changes)
