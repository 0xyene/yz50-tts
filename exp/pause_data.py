"""Give the distilled clones the pauses a person makes. The clones (and so v3) read straight through commas and
full stops: 0.25 pauses per sentence against Alperen's 1.0. For each clone whose text has a comma or a sentence
end inside it, find the word boundary with Whisper word timestamps, open a pause there (comma ~0.22 s, sentence end
~0.4 s, a little random), and re-encode the clip with Mimi. Clips whose Whisper words don't line up with the text,
or that already pause long enough everywhere, are skipped. Mac CPU; writes shards in the usual format.

python -m exp.pause_data --src me_distill/train_*.npz --out me_paused [--max 3000]
"""
import os, sys, re, json, glob, argparse, time, random
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.core import sequence, read_shard
SR = 24000

def words(s):
    return re.findall(r"[\wçğıöşüâîû']+", s.lower())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--max', type=int, default=3000); ap.add_argument('--whisper', default='large-v3-turbo')
    ap.add_argument('--shard', type=int, default=256)
    ap.add_argument('--keep_all', action='store_true', help='also write clips that need no change (no inner punctuation, or pauses already long)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(os.cpu_count()); random.seed(0)
    from transformers import MimiModel
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lab; lab.preload_cuda_libs()
    from faster_whisper import WhisperModel
    import librosa
    buf, meta, n_out, shard, stats = [], [], 0, len(glob.glob(f'{a.out}/train_*.npz')), dict(seen=0, no_punct=0, misaligned=0, already=0, kept=0, pauses=0)
    dev = a.device
    mimi = MimiModel.from_pretrained('kyutai/mimi').to(dev).eval()
    asr = WhisperModel(a.whisper, device=dev, compute_type='float16' if dev == 'cuda' else 'int8')
    def keep(tag, text, codes, why):
        nonlocal n_out
        if a.keep_all:
            buf.append(sequence(text, tag, codes)); meta.append(dict(text=text, src=os.path.basename(p), pauses=0, unchanged=why)); n_out += 1
            if len(buf) >= a.shard: flush()
    def flush():
        nonlocal buf, meta, shard
        if not buf: return
        np.savez(f'{a.out}/train_{shard:05d}.npz', tokens=np.concatenate(buf), lens=np.array([len(b) for b in buf]))
        with open(f'{a.out}/train_{shard:05d}.jsonl', 'w') as f: f.writelines(json.dumps(m, ensure_ascii=False) + '\n' for m in meta)
        buf, meta, shard = [], [], shard + 1
    t0 = time.time()
    for p in a.src:
        for tag, text, codes in read_shard(p):
            if n_out >= a.max: break
            stats['seen'] += 1
            tw = text.split()
            # word index after which the text has an inner pause mark
            marks = [(i, w[-1]) for i, w in enumerate(tw[:-1]) if w[-1] in ',.;:!?']
            if not marks: stats['no_punct'] += 1; keep(tag, text, codes, 'no_punct'); continue
            with torch.no_grad():
                w = mimi.decode(torch.tensor(codes.T[None].astype(np.int64), device=dev)).audio_values[0, 0].float().cpu().numpy()
            segs, _ = asr.transcribe(librosa.resample(w, orig_sr=SR, target_sr=16000), language='tr', beam_size=1, word_timestamps=True)
            ws = [x for s in segs for x in (s.words or [])]
            if len(ws) != len(tw):                                   # word times must map one to one onto the text
                stats['misaligned'] += 1; continue
            cuts = []
            for i, m in marks:
                end, nxt = ws[i].end, ws[i + 1].start
                want = (random.uniform(0.18, 0.28) if m in ',;:' else random.uniform(0.32, 0.48))
                gap = max(0.0, nxt - end)
                if gap >= want: continue
                cuts.append(((end + nxt) / 2, want - gap))
            if not cuts: stats['already'] += 1; keep(tag, text, codes, 'already'); continue
            # splice low-level noise (not digital zero) at the gap midpoints, latest first
            for t, d in sorted(cuts, reverse=True):
                k = int(t * SR); sil = (np.random.randn(int(d * SR)) * 1e-4).astype(np.float32)
                w = np.concatenate([w[:k], sil, w[k:]])
            with torch.no_grad():
                new = mimi.encode(torch.tensor(w, device=dev)[None, None], num_quantizers=8).audio_codes[0].T.cpu().numpy()
            buf.append(sequence(text, tag, new)); meta.append(dict(text=text, src=os.path.basename(p), pauses=len(cuts),
                                                                   added_s=round(sum(d for _, d in cuts), 2)))
            stats['kept'] += 1; stats['pauses'] += len(cuts); n_out += 1
            if len(buf) >= a.shard: flush()
            if stats['seen'] % 50 == 0:
                print(json.dumps(stats), f'{time.time() - t0:.0f}s', flush=True)
    flush()
    json.dump(stats, open(f'{a.out}/report.json', 'w'))
    print('done', json.dumps(stats), f'{time.time() - t0:.0f}s')

if __name__ == '__main__':
    main()
