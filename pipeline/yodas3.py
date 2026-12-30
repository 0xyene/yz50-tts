# Real Turkish speech with natural pauses: the segments of YODAS v3 Turkish that PatientDesk measured and transcribed
# for Alania-2 (cloud0day3/alania-speech-captions-tr, 2,398 h). Their table says where each segment sits in which
# recording, how clean it is and how it is spoken. Only the recordings we need are fetched from the 478 GB of audio,
# by byte ranges inside the tar files, never the whole tar.
#
#   python -m pipeline.scrape --source yodas3 --out .../tokens/real_yodas3            # clean tier, about 600 h
#   python -m pipeline.yodas3 --plan                                                  # hours per tier, nothing downloaded
#
# Licences: YODAS audio and the transcripts CC BY 3.0/4.0 (uploaders' marking); captions and measurements CC BY 4.0,
# PatientDesk AI. Not for cloning any of these speakers: they are pretraining voices only.
import os, io, json, time, subprocess, tarfile, tempfile, argparse, itertools, collections, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from pipeline.core import SR, TAGS

CAPS = 'cloud0day3/alania-speech-captions-tr'
AUDIO = 'https://huggingface.co/datasets/espnet/yodas3.1/resolve/main/data/tr/audio/{}.tar'
TIERS = {   # each tier: DNSMOS overall, SNR, top of the band, no reverb, transcript agrees with YouTube's
    'clean': dict(dnsmos=3.2, snr=25, band=15000),
    'wide': dict(dnsmos=3.0, snr=20, band=11000),
}

def captions(cache=None):
    import pandas as pd
    from huggingface_hub import snapshot_download
    p = snapshot_download(CAPS, repo_type='dataset', allow_patterns=['data/*.parquet'], local_dir=cache)
    return pd.concat([pd.read_parquet(f) for f in sorted(__import__('glob').glob(f'{p}/data/*.parquet'))], ignore_index=True)

def select(t, tier='clean', max_seconds=16.0):
    q = TIERS[tier]
    keep = ((t.dnsmos_ovrl >= q['dnsmos']) & (t.snr_estimate_db >= q['snr']) & (t.bandwidth_hz >= q['band'])
            & ~t.asr_disagrees_with_youtube & (t.reverb_label == 'none') & (t.duration <= max_seconds) & (t.turkish_lid_p >= 0.9))
    return t[keep]

# ---------------------------------------------------------------- byte ranges inside a remote tar
def get_range(url, a, b, tries=5):
    for k in range(tries):
        try:
            r = urllib.request.Request(url, headers={'Range': f'bytes={a}-{b}', 'User-Agent': 'tr-speech-data/1.0',
                                                     **({'Authorization': f"Bearer {os.environ['HF_TOKEN']}"} if os.environ.get('HF_TOKEN') else {})})
            with urllib.request.urlopen(r, timeout=120) as f: return f.read()
        except OSError:
            if k == tries - 1: raise
            time.sleep(2 ** (k + 1))

def tar_index(url, chunk=128 << 10):
    # {member name: (data offset, size)}, by walking the 512-byte headers. One request reads up to `chunk` bytes, so the
    # small .json and PAX members that sit between two recordings cost no extra request
    out, off, buf, start = {}, 0, b'', 0
    while True:
        if off + 512 > start + len(buf): start, buf = off, get_range(url, off, off + chunk - 1)
        h = buf[off - start:off - start + 512]
        if len(h) < 512 or h == b'\0' * 512: return out
        ti = tarfile.TarInfo.frombuf(h, 'utf-8', 'surrogateescape')
        data = off + 512
        if ti.type in (tarfile.XHDTYPE, tarfile.XGLTYPE, b'L'):          # a long name: the real header follows
            if data + ti.size > start + len(buf): start, buf = off, get_range(url, off, off + max(chunk, 512 + ti.size + 512) - 1)
            raw = buf[data - start:data - start + ti.size].decode('utf-8', 'replace').rstrip('\0')
            if ti.type == b'L': name = raw
            else:                                                       # PAX records: "<length> key=value" lines
                kv = dict(l.split(' ', 1)[1].split('=', 1) for l in raw.splitlines() if ' ' in l and '=' in l)
                name = kv.get('path')
            off = data + (ti.size + 511) // 512 * 512
            if off + 512 > start + len(buf): start, buf = off, get_range(url, off, off + chunk - 1)
            ti = tarfile.TarInfo.frombuf(buf[off - start:off - start + 512], 'utf-8', 'surrogateescape')
            if ti.type == tarfile.REGTYPE or ti.type == tarfile.AREGTYPE: ti.name = name or ti.name
            data = off + 512
        if ti.isfile(): out[ti.name] = (data, ti.size)
        off = data + (ti.size + 511) // 512 * 512

SHIPPED = os.path.join(os.path.dirname(__file__), 'data', 'yodas3_tr_index.json.gz')    # all 51 tars, made once with tar_index
_shipped = None

def shard_index(shard, folder):
    global _shipped
    if _shipped is None:
        import gzip
        _shipped = json.load(gzip.open(SHIPPED, 'rt')) if os.path.exists(SHIPPED) else {}
    if shard in _shipped: return _shipped[shard]
    p = f'{folder}/index_{shard}.json'
    if os.path.exists(p): return json.load(open(p))
    ix = tar_index(AUDIO.format(shard))
    json.dump(ix, open(p + '.tmp', 'w')); os.replace(p + '.tmp', p)
    return ix

def cut(path, a, b):
    # one span of a recording, decoded with a seek: a 2-hour video holding 3 chosen segments costs 0.3 s, not 36
    r = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-ss', f'{a:.3f}', '-t', f'{b - a:.3f}', '-i', path, '-vn', '-ac', '1',
                        '-ar', str(SR), '-f', 's16le', '-'], capture_output=True)
    return np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768

def segments(shard, yid, index, spans):
    # [audio of each (start, end) span] of one recording, or None if the tar holds no such recording
    name = next((n for n in index if os.path.basename(n).split('.')[0] == yid and not n.endswith('.json')), None)
    if name is None: return None
    a, n = index[name]
    with tempfile.NamedTemporaryFile(suffix=os.path.splitext(name)[1]) as f:
        f.write(get_range(AUDIO.format(shard), a, a + n - 1)); f.flush()
        return [cut(f.name, s, e) for s, e in spans]

# ---------------------------------------------------------------- pairs for scrape.from_pairs
def pairs(sel, folder, done=frozenset(), ahead=4, log=print):
    # (key, audio, text, tag, extra) for every selected segment not in `done`. The next recordings download and decode
    # in threads while the current one is checked and encoded
    os.makedirs(folder, exist_ok=True)
    sel = sel[~sel.segment_id.map(lambda s: f'yodas3:{s}' in done)]
    jobs = [(sh, yid, g) for sh, a in sel.groupby('yodas_shard', sort=True) for yid, g in a.groupby('yodas_id', sort=False)]
    log(f'{len(sel)} segments, {sel.duration.sum() / 3600:.1f} h, in {len(jobs)} recordings from {sel.yodas_shard.nunique()} tar files')
    shards = sorted({sh for sh, _, _ in jobs})
    with ThreadPoolExecutor(16) as ex: indexes = dict(zip(shards, ex.map(lambda sh: shard_index(sh, folder), shards)))   # ~4 min per tar if not shipped
    index = indexes.__getitem__
    def fetch(job):
        sh, yid, g = job
        try: return job, segments(sh, yid, index(sh), list(zip(g.start, g.end)))
        except Exception as e: log(f'skipped {sh}/{yid}: {str(e)[:120]}'); return job, None
    with ThreadPoolExecutor(ahead) as ex:
        q, todo = collections.deque(), iter(jobs)
        for job in itertools.islice(todo, ahead): q.append(ex.submit(fetch, job))
        while q:
            (sh, yid, g), x = q.popleft().result()
            nxt = next(todo, None)
            if nxt is not None: q.append(ex.submit(fetch, nxt))       # at most `ahead` recordings in memory
            if x is None: continue
            for r, seg in zip(g.itertuples(), x):
                if len(seg) < SR: continue
                yield (f'yodas3:{r.segment_id}', seg, r.transcript, TAGS.get(r.gender),
                       dict(licence='CC BY (YODAS uploader), captions CC BY 4.0 PatientDesk AI', speaker=r.speaker, dnsmos=round(float(r.dnsmos_ovrl), 2),
                            pauses=int(r.pause_count), pace=r.pace_label, caption=r.caption_tr))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--plan', action='store_true'); ap.add_argument('--cache')
    a = ap.parse_args()
    t = captions(a.cache)
    for k in TIERS:
        s = select(t, k)
        print(f'{k}: {s.duration.sum() / 3600:.0f} h, {len(s)} segments, {s.speaker.nunique()} speakers, {s.yodas_id.nunique()} recordings, '
              f'female {s[s.gender == "female"].duration.sum() / 3600:.0f} h, pauses per segment {s.pause_count.median():.0f}')
