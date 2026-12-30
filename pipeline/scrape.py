# Real Turkish speech from the web -> filtered training tokens.
#
#   python -m pipeline.scrape --source archive --out .../tokens/real_archive --hours 5     # archive.org, open licences only
#   python -m pipeline.scrape --source rss --feeds https://.../feed.xml --out ...           # podcasts whose feed states an open licence
#   python -m pipeline.scrape --source yodas --shards 0 2 --out ...                         # YODAS2: Creative Commons YouTube speech
#   python -m pipeline.scrape --source yodas3 --out ...                                     # real YouTube speech with pauses, chosen by PatientDesk's measurements (pipeline/yodas3.py)
#   python -m pipeline.scrape --source hf --repo atasoglu/turkish-emotional-speech-100h --text_col text_spoken --gender_col gender --out ...
#   python -m pipeline.scrape --source issai --out ...                                      # ISSAI Turkish Speech Corpus (MIT, 218 h)
#   python -m pipeline.scrape --source alania --shards 101 655 --out ...                    # the rest of the pretraining corpus
#   python -m pipeline.scrape --source folder --path my_audio/ --tag me --out ...           # your own recordings
#
# Long recordings (archive, rss, yodas, folder): cut at pauses -> Whisper writes the text -> gates -> Mimi tokens.
# Corpora with checked text (issai, alania): gates -> Mimi tokens.
# YouTube itself is not scraped: YODAS2 already holds its Creative Commons speech, with captions.
import os, io, re, json, time, glob, argparse, tarfile, tempfile, zlib, itertools, collections, urllib.request, urllib.parse
import xml.etree.ElementTree as ET
import numpy as np, soundfile as sf
from pipeline.core import *

AUDIO_EXT = ('.wav', '.flac', '.mp3', '.m4a', '.ogg', '.opus', '.aac')

# ---------------------------------------------------------------- web
def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'tr-speech-data/1.0'}), timeout=60) as r: return r.read()
        except OSError as e:
            if k == tries - 1 or getattr(e, 'code', 0) in (401, 403, 404): raise
            time.sleep(2 ** (k + 1))

def download(url, folder):
    ext = os.path.splitext(urllib.parse.urlparse(url).path)[1].lower()
    p = f'{folder}/audio{ext if ext in AUDIO_EXT else ".bin"}'
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'tr-speech-data/1.0'}), timeout=120) as r, open(p, 'wb') as f:
        while b := r.read(1 << 20): f.write(b)
    return p

def open_licence(u):
    # Creative Commons or public domain, and changes allowed (no ND)
    m = re.search(r'creativecommons\.org/(licenses|publicdomain)/([a-z0-9+-]+)', (u or '').lower())
    return bool(m) and 'nd' not in m.group(2).split('-')

# Each source yields dict(source=unique name, licence=..., load=function(folder) -> audio path, captions=None or [(start, end, text)])
def archive_items(query, per_page=100):
    q = f'({query}) AND mediatype:audio AND language:(tur OR Turkish) AND licenseurl:*creativecommons*'
    page = 1
    while True:
        u = 'https://archive.org/advancedsearch.php?' + urllib.parse.urlencode(
            [('q', q), ('fl[]', 'identifier'), ('fl[]', 'licenseurl'), ('sort[]', 'identifier asc'), ('rows', per_page), ('page', page), ('output', 'json')])
        docs = json.loads(get(u))['response']['docs']
        if not docs: return
        for d in docs:
            if not open_licence(d.get('licenseurl')): continue
            i = d['identifier']; time.sleep(1)
            files = [f for f in json.loads(get(f'https://archive.org/metadata/{urllib.parse.quote(i)}')).get('files', []) if f['name'].lower().endswith(AUDIO_EXT)]
            best = {}                                            # the same recording is often there as wav, mp3 and ogg: keep one
            for f in sorted(files, key=lambda f: (f.get('source') != 'original', f['name'])): best.setdefault(f.get('original') if f.get('source') != 'original' else f['name'], f)
            for f in best.values():
                url = f'https://archive.org/download/{urllib.parse.quote(i)}/{urllib.parse.quote(f["name"])}'
                yield dict(source=f'archive:{i}/{f["name"]}', licence=d['licenseurl'], url=url, load=lambda folder, url=url: download(url, folder), captions=None)
        page += 1

LICENCE_TAGS = ('{http://backend.userland.com/creativeCommonsRssModule}license', '{http://web.resource.org/cc/}license',
                '{http://creativecommons.org/ns#}license', '{https://podcastindex.org/namespace/1.0}license')
def feed_licence(node):
    for t in LICENCE_TAGS:
        e = node.find(t)
        if e is not None:
            v = ' '.join([e.text or '', *e.attrib.values()])
            if open_licence(v): return v.strip()
            m = re.fullmatch(r'cc-(by|by-sa|by-nc|by-nc-sa)-\d\.\d|cc0-1\.0', v.strip().lower())
            if m: return v.strip()
    return None
def rss_items(feeds, own=False):
    for feed in feeds:
        raw = get(feed)
        if b'<!ENTITY' in raw: print('skipped, feed defines entities:', feed); continue
        ch = ET.fromstring(raw).find('channel')
        for it in ch.iter('item'):
            e = it.find('enclosure'); lic = 'own recording' if own else feed_licence(it) or feed_licence(ch)
            if e is None: continue
            if not lic: print('skipped, no open licence in the feed:', feed); break
            url = e.attrib['url']
            yield dict(source=f'rss:{url}', licence=lic, url=url, load=lambda folder, url=url: download(url, folder), captions=None)

def hf_open(repo, path):
    # read a dataset file while it downloads, so a 21 GB archive needs no disk space
    from huggingface_hub import HfFileSystem
    return HfFileSystem().open(f'datasets/{repo}/{path}', 'rb', block_size=32 << 20)

def yodas_items(shards, lang='tr000'):
    # tr000: captions written by people, tr100: automatic captions. Either way Whisper must agree with them
    for i in shards:
        with hf_open('espnet/yodas2', f'data/{lang}/text/{i:08d}.json') as f: caps = {o['audio_id']: parse_captions(o['text']) for o in json.load(f)}
        with hf_open('espnet/yodas2', f'data/{lang}/audio/{i:08d}.tar.gz') as f, tarfile.open(fileobj=f, mode='r|gz') as tar:
            for m in tar:
                vid = os.path.splitext(os.path.basename(m.name))[0]
                if not m.isfile() or not caps.get(vid): continue
                def load(folder, m=m):                           # must be called before the next item is asked for
                    p = f'{folder}/audio.wav'; open(p, 'wb').write(tar.extractfile(m).read()); return p
                yield dict(source=f'yodas:{vid}', licence='CC BY 3.0 (YouTube)', url=f'https://www.youtube.com/watch?v={vid}', load=load, captions=caps[vid])
def parse_captions(d):
    # {"<video>-<number>-<start>-<end>": text}, times in 1/100 s
    out = []
    for k, t in sorted(d.items()):
        a, b = k.split('-')[-2:]; out.append((int(a) / 100, int(b) / 100, t))
    return out

def folder_items(path):
    for p in sorted(glob.glob(f'{path}/**/*', recursive=True)):
        if p.lower().endswith(AUDIO_EXT): yield dict(source=f'file:{os.path.relpath(p, path)}', licence='own recording', url='', load=lambda folder, p=p: p, captions=None)

# Corpora with checked text yield (key, audio, text, tag or None, extra fields)
ALANIA = 'cloud0day3/alania-synthetic-speech-tr'
def alania_file(i, config, folder):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(ALANIA, f'data/{config}/train-{i:05d}.parquet', repo_type='dataset', local_dir=folder)
def alania_files(shards, config='cc-by', ahead=1):
    # (i, path) for each file; the next `ahead` files download while this one is used, so the GPU does not wait. Each file is deleted after use
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    tmp, todo, q = tempfile.mkdtemp(), iter(shards), collections.deque()
    ex = ThreadPoolExecutor(1)
    def start(i): q.append((i, ex.submit(alania_file, i, config, f'{tmp}/{i}')))
    try:
        for i in itertools.islice(todo, ahead + 1): start(i)
        while q:
            i, f = q.popleft()
            nxt = next(todo, None)
            if nxt is not None: start(nxt)
            yield i, f.result()
            shutil.rmtree(f'{tmp}/{i}', ignore_errors=True)
    finally:
        ex.shutdown(wait=True, cancel_futures=True); shutil.rmtree(tmp, ignore_errors=True)
def alania_rows(path):
    import pyarrow.parquet as pq
    for b in pq.ParquetFile(path).iter_batches(256, columns=['id', 'audio', 'text_spoken', 'gender', 'voice_id', 'qc_utmos', 'license']):
        for r in b.to_pylist():
            yield f"alania:{r['id']}", r['audio']['bytes'], r['text_spoken'], TAGS.get(r['gender']), \
                  dict(voice=r['voice_id'], utmos=r['qc_utmos'], licence=r['license'])
def alania_pairs(shards, config='cc-by'):
    for _, p in alania_files(shards, config): yield from alania_rows(p)
def hf_files(repo, pattern, skip=()):
    # (name, local path) of each parquet file of a Hugging Face dataset, the next one downloading while this one is used
    import shutil
    from huggingface_hub import HfFileSystem, hf_hub_download
    from concurrent.futures import ThreadPoolExecutor
    files = [f for f in sorted(f.split('/', 3)[3] for f in HfFileSystem().glob(f'datasets/{repo}/{pattern}')) if f not in skip]
    tmp = tempfile.mkdtemp()
    try:
        with ThreadPoolExecutor(1) as ex:
            get = lambda f: ex.submit(hf_hub_download, repo, f, repo_type='dataset', local_dir=tmp)
            fut = get(files[0]) if files else None
            for k, f in enumerate(files):
                path = fut.result()
                if k + 1 < len(files): fut = get(files[k + 1])
                yield f, path
                os.remove(path)
    finally: shutil.rmtree(tmp, ignore_errors=True)

def hf_rows(path, name, text='text', audio='audio', gender=None, licence='see the dataset card', strip_tags=False):
    import pyarrow.parquet as pq
    n = 0
    for b in pq.ParquetFile(path).iter_batches(64, columns=[c for c in (text, audio, gender) if c]):
        for row in b.to_pylist():
            t = row[text] or ''
            if strip_tags: t = ' '.join(re.sub(r'\[[^\]]*\]', ' ', t).split())          # "[sigh]": the sound stays, the tag goes
            a = row[audio]
            yield f'{name}:{n}', a['bytes'] if isinstance(a, dict) else a, t, TAGS.get(str(row.get(gender) or '').lower()) if gender else None, dict(licence=licence)
            n += 1

def issai_pairs():
    with hf_open('issai/Turkish_Speech_Corpus', 'ISSAI_TSC_218.tar.gz') as f: yield from tar_pairs(f, 'issai', 'MIT')
def tar_pairs(f, prefix, licence):
    # a.wav + a.txt side by side, in any order inside the archive
    with tarfile.open(fileobj=f, mode='r|gz') as tar:
        half = {}
        for m in tar:
            stem, ext = os.path.splitext(m.name)
            if not m.isfile() or os.path.basename(stem).startswith('._') or ext not in AUDIO_EXT + ('.txt',): continue
            other = half.pop(stem, None)
            data = tar.extractfile(m).read()
            if other is None: half[stem] = data; continue
            text, audio = (data, other) if ext == '.txt' else (other, data)
            yield f'{prefix}:{stem}', audio, text.decode('utf-8', 'replace').strip(), None, dict(licence=licence)
def read_bytes(b):
    x, sr = sf.read(io.BytesIO(b), dtype='float32', always_2d=True)
    return resample(x.mean(1), sr)

# ---------------------------------------------------------------- gates
def one_voice(x, speaker, limit=0.87):
    # two people inside one clip: the first and the last half do not match
    # (on YODAS2, halves of one person scored 0.91 or more in 14 of 16 clips, halves of two people 0.38 to 0.86)
    if len(x) < 4 * SR: return True
    h = len(x) // 2
    return float(speaker(x[:h]) @ speaker(x[h:])) >= limit

def caption_text(caps, a, b):
    # captions touching this piece, or None if they cover less than half of it (many videos caption only the title)
    near = [(s, e, t) for s, e, t in caps if e > a and s < b]
    if sum(min(e, b) - max(s, a) for s, e, _ in near) < 0.5 * (b - a): return None
    return ' '.join(t for _, _, t in near)

def cer_inside(caption, text):
    # share of `text` not found in the best matching stretch of the caption, which may start earlier and end later
    c, t = plain(caption), plain(text)
    prev = [0] * (len(c) + 1)
    for i, x in enumerate(t, 1):
        cur = [i]
        for j, y in enumerate(c, 1): cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return min(prev) / max(1, len(t))

def check(x, text, tag, gates):
    # (tag, None) or (None, reason). Cheap checks first
    why = clip_problem(x, text)
    if why: return None, why
    if gates['snr'] and snr_db(x) < gates['snr']: return None, 'noise or music'
    if tag is None:
        tag, _ = gender_tag(x)
        if tag is None: return None, 'unclear pitch'
    if gates['speaker'] and not one_voice(x, gates['speaker']): return None, 'two voices'
    if gates['mos'] and (m := gates['mos'](x)) < gates['min_mos']: return None, 'low quality'
    return tag, None

def from_recordings(items, asr, writer, gates, leak, tag=None, hours=None, max_minutes=180, log=print):
    for it in items:
        if hours and writer.seconds >= hours * 3600: break
        if it['source'] in writer.sources: continue
        try:
            with tempfile.TemporaryDirectory() as tmp: x = load_audio(it['load'](tmp))[:max_minutes * 60 * SR]
        except (OSError, RuntimeError) as e: log(f"skipped {it['source']}: {str(e)[:150]}"); continue
        for a, b in segments(x) if len(x) > SR else []:
            key = f"{it['source']}|{a:.2f}"
            if key in writer.done: continue
            s = level(x[int(a * SR):int(b * SR)])
            if gates['snr'] and snr_db(s) < gates['snr']: writer.reject(key, 'noise or music'); continue
            r = asr(s, None)
            if r['language'] != 'tr' or r['language_prob'] < 0.8: writer.reject(key, 'not Turkish'); continue
            if r['logprob'] < -0.6: writer.reject(key, 'unsure transcript', text=r['text']); continue
            text, why = spoken_text(r['text'])
            if why: writer.reject(key, why, text=r['text']); continue
            if it['captions']:
                c = caption_text(it['captions'], a, b)
                if c is not None and cer_inside(c, text) > 0.2: writer.reject(key, 'caption disagrees', text=text, caption=c); continue
            if leak.hit(text): writer.reject(key, 'benchmark sentence'); continue
            t, why = check(s, text, tag, gates)
            if why: writer.reject(key, why, text=text); continue
            writer.add(key, s, text, t, licence=it['licence'], url=it['url'], logprob=round(r['logprob'], 3))
        writer.source_done(it['source']); log(f"{it['source']}: {writer.summary()}")
    writer.flush()

def prep(job):
    # one clip with its text: (key, audio or None, text, tag, extra, reason). No GPU models, so it can run in other processes
    key, audio, text, tag, extra, gates = job
    text, why = spoken_text(text or '')
    x = None
    if not why:
        x = trim(read_bytes(audio) if isinstance(audio, bytes) else audio if isinstance(audio, np.ndarray) else audio())
        if x is None: why = 'silence'
        else: x = level(x); tag, why = check(x, text, tag, gates)
    return key, x, text, tag, extra, why

def from_pairs(pairs, writer, gates, leak, hours=None, log=print, workers=1):
    # pairs: (key, audio bytes or a function that loads it, text, tag or None, extra). With workers > 1 the checks run in parallel
    # (only for gates without models: speaker and quality models stay in this process)
    cpu = dict(gates, speaker=None, mos=None)
    def jobs():
        for key, audio, text, tag, extra in pairs:
            if key in writer.done: continue
            if leak.hit(text or ''): writer.reject(key, 'benchmark sentence'); continue
            yield key, audio, text, tag, extra, cpu
    pool = None
    if workers > 1:
        import multiprocessing as mp
        pool = mp.get_context('fork').Pool(workers)
    try:
        def results():
            # Pool.imap would pull every job into memory at once: feed it a bounded batch at a time
            it = jobs()
            while batch := list(itertools.islice(it, 64 * workers)): yield from pool.imap(prep, batch, chunksize=8)
        for n, (key, x, text, tag, extra, why) in enumerate(results() if pool else map(prep, jobs())):
            if hours and writer.seconds >= hours * 3600: break
            if not why and (gates['speaker'] or gates['mos']): tag, why = check(x, text, tag, gates)
            if why: writer.reject(key, why)
            else: writer.add(key, x, text, tag, **extra)
            if (n + 1) % 2000 == 0: log(writer.summary())
    finally:
        if pool: pool.terminate()
    writer.flush()

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True, choices=['archive', 'rss', 'yodas', 'yodas3', 'issai', 'alania', 'hf', 'folder']); ap.add_argument('--out', required=True)
    ap.add_argument('--hours', type=float, help='stop after this many kept hours')
    ap.add_argument('--query', default='librivox OR audiobook OR podcast OR lecture', help='archive.org search words')
    ap.add_argument('--feeds', nargs='*', default=[]); ap.add_argument('--own', action='store_true', help='the feeds are yours')
    ap.add_argument('--shards', type=int, nargs=2, default=[0, 1], help='first and one past the last shard'); ap.add_argument('--lang', default='tr000')
    ap.add_argument('--path'); ap.add_argument('--tag', choices=list(TAGS))
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1), help='processes that decode and check clips')
    ap.add_argument('--repo', help='hf: dataset id'); ap.add_argument('--files', default='data/*.parquet', help='hf: parquet files, a glob')
    ap.add_argument('--text_col', default='text'); ap.add_argument('--audio_col', default='audio'); ap.add_argument('--gender_col')
    ap.add_argument('--licence', default='see the dataset card'); ap.add_argument('--strip_tags', action='store_true', help='hf: drop [tags] from the text')
    ap.add_argument('--tier', default='clean', help='yodas3: clean (about 600 h) or wide')
    ap.add_argument('--config', default='cc-by', choices=['cc-by', 'cc-by-sa'], help='Alania licence folder')
    ap.add_argument('--min_snr', type=float, default=20.0); ap.add_argument('--min_mos', type=float, default=2.5); ap.add_argument('--no_mos', action='store_true')
    a = ap.parse_args()
    clean = a.source in ('alania', 'yodas3', 'hf')                   # already checked by their makers (yodas3: noise, music, language, quality)
    per_shard = 5000 if clean else 500
    writer = Writer(a.out, Mimi(), per_shard)
    leak = LeakCheck(freya_sentences())
    gates = dict(snr=0 if clean else a.min_snr, speaker=None if clean or a.source == 'issai' or a.tag == 'me' else Speaker(), mos=None if clean or a.no_mos else Utmos(), min_mos=a.min_mos)
    if a.source == 'alania':
        todo = [i for i in range(*a.shards) if f'alania:{a.config}:{i}' not in writer.sources]     # finished files are skipped on a rerun
        for i, p in alania_files(todo, a.config):                # one parquet file (about 3.6 h) at a time
            from_pairs(alania_rows(p), writer, gates, leak, a.hours, workers=a.workers)
            if a.hours and writer.seconds >= a.hours * 3600: break
            writer.source_done(f'alania:{a.config}:{i}'); writer.flush(); print(f'file {i} done |', writer.summary(), flush=True)
    elif a.source == 'hf':
        for f, p in hf_files(a.repo, a.files, skip={s.split(':', 2)[2] for s in writer.sources if s.startswith(f'hf:{a.repo}:')}):
            from_pairs(hf_rows(p, f'{a.repo}:{f}', a.text_col, a.audio_col, a.gender_col, a.licence, a.strip_tags), writer, gates, leak, a.hours, workers=a.workers)
            if a.hours and writer.seconds >= a.hours * 3600: break
            writer.source_done(f'hf:{a.repo}:{f}'); writer.flush(); print(f'{f} done |', writer.summary(), flush=True)
    elif a.source == 'yodas3':
        from pipeline import yodas3 as Y
        sel = Y.select(Y.captions(f'{a.out}/captions'), a.tier)
        from_pairs(Y.pairs(sel, f'{a.out}/index', writer.done), writer, gates, leak, a.hours, workers=a.workers)
    elif a.source == 'issai':
        from_pairs(issai_pairs(), writer, gates, leak, a.hours, workers=a.workers)
    else:
        items = {'archive': lambda: archive_items(a.query), 'rss': lambda: rss_items(a.feeds, a.own),
                 'yodas': lambda: yodas_items(range(*a.shards), a.lang), 'folder': lambda: folder_items(a.path)}[a.source]()
        from_recordings(items, Whisper(), writer, gates, leak, TAGS.get(a.tag), a.hours)
    print(writer.summary())
