# Small-scale version of the lab sweep for a laptop GPU (Apple MPS): every variant at half width, short run, no audio scoring.
# Ranks variants by validation bits per audio second while the big GPU is busy. Same data and code as lab.py.
#   python3 exp/mini.py --data ~/yz50-tts-runs/data/alania --out ~/Desktop/yz50-tts-v2-runs/mini --variants base swiglu ...
import os, sys, json, argparse, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab

def mini_cfg(name, steps, data_files):
    c = lab.get_cfg(name, steps=steps)
    if name not in ('data_1', 'data_5', 'data_100'): c['data_files'] = data_files
    c['n_embd'] //= 2; c['n_head'] = max(1, c['n_embd'] // 32); c['depth_dim'] //= 2
    if c['layout'] == 'flat': c.update(block=1024, batch=4)
    else: c.update(block=256, batch=3)
    c['warmup'] = 100
    return c

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--variants', nargs='+', required=True); ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--data_files', type=int, default=10); ap.add_argument('--device', default='mps')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    res_path = f'{a.out}/results.json'
    for v in a.variants:
        res = json.load(open(res_path)) if os.path.exists(res_path) else {}
        if v in res: continue
        c = mini_cfg(v, a.steps, a.data_files)
        logf = open(f'{a.out}/{v}.log', 'a')
        def log(m): print(m, flush=True); logf.write(m + '\n'); logf.flush()
        try:
            model, info = lab.train(c, a.data, a.out, a.device, log)
        except Exception as e:
            log(f'[{v}] failed: {e!r}'); res[v] = dict(cfg=c, error=repr(e))
        else:
            res = json.load(open(res_path)) if os.path.exists(res_path) else {}
            res[v] = dict(cfg=c, **info)
            last = info['hist'][-1]
            log(f"[{v}] final val {last['val_bits_per_s']:.1f} bits/s | {info['params'] / 1e6:.1f}M params | {info['train_minutes']:.1f} min")
            del model
        json.dump(res, open(res_path + '.part', 'w'), indent=1); os.replace(res_path + '.part', res_path)
        if a.device == 'mps': torch.mps.empty_cache()
