# src/*.py ("# %%" = yeni hücre) -> Colab notebook'ları. Model ve sözlük uygulamayla ortak: ../src/common.py, model.py, numbers.py
#   python train/build.py
import json, os, re
HERE = os.path.dirname(os.path.abspath(__file__))
DIRS = [os.path.join(HERE, 'src'), os.path.join(os.path.dirname(HERE), 'src')]
NOTEBOOKS = ['v2_1_finetune_clean', 'v2_2_blend_eval']

def cells(name):
    path = next(p for p in (os.path.join(d, name) for d in DIRS) if os.path.exists(p))
    out, buf, tag = [], [], 'code'
    def flush():
        src = ''.join(buf).strip('\n')
        if src: out.append((tag, src))
    for line in open(path, encoding='utf-8'):
        m = re.match(r'# %%\s*(?:\[(.+?)\])?\s*$', line)
        if not m: buf.append(line); continue
        flush(); buf, tag = [], (m.group(1) or 'code')
        if tag.startswith('include '): out.extend(cells(tag.split()[1])); tag = 'code'
    flush()
    return out

def write(name):
    nb = {'cells': [{'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': src.splitlines(keepends=True)}
                    for _, src in cells(name + '.py')],
          'metadata': {'accelerator': 'GPU', 'colab': {'gpuType': 'A100', 'machine_shape': 'hm', 'provenance': []},
                       'kernelspec': {'display_name': 'Python 3', 'name': 'python3'}, 'language_info': {'name': 'python'}},
          'nbformat': 4, 'nbformat_minor': 0}
    with open(os.path.join(HERE, name + '.ipynb'), 'w', encoding='utf-8') as f: json.dump(nb, f, ensure_ascii=False, indent=1)
    print(name + '.ipynb', len(nb['cells']), 'hücre')

if __name__ == '__main__':
    for n in NOTEBOOKS: write(n)
