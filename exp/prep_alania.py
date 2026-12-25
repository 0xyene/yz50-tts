# Alania (CC BY 4.0) -> Mimi tokens, the same way as demo-day/01_prep (same files, same format), for a VM without Drive.
#   python exp/prep_alania.py --out /content/data/alania --shards 1 21      (shard 0's first 600 clips become val.npz)
import os, io, math, time, argparse, unicodedata
import multiprocessing as mp
import numpy as np, torch, soundfile as sf, pyarrow.parquet as pq
from scipy.signal import resample_poly
from huggingface_hub import hf_hub_download
from transformers import MimiModel

PAD, BOS, SEP, EOS, MALE, FEMALE = 0, 1, 2, 3, 4, 5
CHARS = " abcçdefgğhıijklmnoöpqrsştuüvwxyzâîû0123456789.,?!'-:"
stoi = {c: 16 + i for i, c in enumerate(CHARS)}
SR, N_CB, CB_SIZE, AUDIO_BASE, SPF = 24000, 8, 2048, 128, 1920
_MAP = str.maketrans({"’": "'", "‘": "'", "“": "", "”": "", '"': "", "–": "-", "—": "-", "…": "."})
def norm_text(s):
    s = unicodedata.normalize("NFC", s).replace("I", "ı").replace("İ", "i").lower().translate(_MAP)
    return " ".join("".join(c for c in s if c in stoi).split())
REPO, SUBDIR = 'cloud0day3/alania-synthetic-speech-tr', 'data/cc-by'

def decode_one(b):
    x, sr = sf.read(io.BytesIO(b), dtype='float32', always_2d=True)
    x = x.mean(axis=1)
    if sr != SR: x = resample_poly(x, SR, sr)
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)

@torch.no_grad()
def encode_batch(mimi, wavs, dev):
    L = max(len(w) for w in wavs)
    x = torch.zeros(len(wavs), 1, L)
    for i, w in enumerate(wavs): x[i, 0, :len(w)] = torch.from_numpy(w.astype(np.float32) / 32767)
    codes = mimi.encode(x.to(dev), num_quantizers=N_CB).audio_codes.cpu().numpy()
    offs = AUDIO_BASE + np.arange(N_CB)[:, None] * CB_SIZE
    return [(codes[i, :, :math.ceil(len(w) / SPF)] + offs).T.reshape(-1).astype(np.uint16) for i, w in enumerate(wavs)]

def shard(idx, out_path, limit, pool, mimi, dev, tmp):
    f = hf_hub_download(REPO, f'{SUBDIR}/train-{idx:05d}.parquet', repo_type='dataset', local_dir=tmp)
    rows = pq.read_table(f, columns=['audio', 'text_spoken', 'duration', 'gender']).to_pylist()
    rows = [r for r in rows if r['duration'] <= 16.0 and 0 < len(norm_text(r['text_spoken'] or '')) <= 300]
    if limit: rows = rows[:limit]
    seqs = []
    for c in range(0, len(rows), 1024):
        part = rows[c:c + 1024]
        wavs = pool.map(decode_one, [r['audio']['bytes'] for r in part], chunksize=16)
        order = np.argsort([len(w) for w in wavs]); audio = [None] * len(wavs)
        for i in range(0, len(order), 64):
            ids = order[i:i + 64]
            for j, a in zip(ids, encode_batch(mimi, [wavs[k] for k in ids], dev)): audio[j] = a
        for r, a in zip(part, audio):
            head = np.array([BOS, MALE if r['gender'] == 'male' else FEMALE] + [stoi[ch] for ch in norm_text(r['text_spoken'])] + [SEP], np.uint16)
            seqs.append(np.concatenate([head, a, np.array([EOS], np.uint16)]))
    np.savez(out_path[:-4] + '.part.npz', tokens=np.concatenate(seqs), lens=np.array([len(s) for s in seqs], np.int32))
    os.replace(out_path[:-4] + '.part.npz', out_path); os.remove(f)
    return len(rows)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--shards', type=int, nargs=2, default=[1, 21])
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dev = 'cuda'
    pool = mp.Pool(os.cpu_count()); mimi = MimiModel.from_pretrained('kyutai/mimi').to(dev).eval()
    jobs = [(0, f'{a.out}/val.npz', 600)] + [(i, f'{a.out}/train_{i:05d}.npz', None) for i in range(*a.shards)]
    t0 = time.time()
    for idx, path, limit in jobs:
        if os.path.exists(path): continue
        n = shard(idx, path, limit, pool, mimi, dev, '/content/tmp_shards')
        print(f'{os.path.basename(path)}: {n} clips | {(time.time() - t0) / 60:.1f} min', flush=True)
