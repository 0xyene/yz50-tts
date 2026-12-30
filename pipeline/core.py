# Shared parts of the data pipeline: audio in, quality gates, Mimi tokens, shard files.
# Output format is the one train/ and exp/lab.py read: train_*.npz with `tokens` (uint16) and `lens` (int32),
# each clip = [BOS, voice tag, text characters, SEP, 8 Mimi codes per frame, EOS].
import os, re, json, math, glob, subprocess, collections
import numpy as np
from scipy.signal import resample_poly
from src.common import (BOS, SEP, EOS, MALE, FEMALE, ME, SR, FRAME_RATE, N_CB, CB_SIZE, AUDIO_BASE,
                        norm_text, encode_text)
from src.numbers import digits_to_words

SPF = int(SR / FRAME_RATE)                    # samples per Mimi frame
MIN_SECONDS, MAX_SECONDS, MAX_CHARS = 1.0, 16.0, 300      # same limits as demo-day/01_prep
CPS_MIN, CPS_MAX = 5, 25                      # characters per second
TARGET_DBFS = -20.0                           # same level as the me_read recordings
TAGS = {'male': MALE, 'female': FEMALE, 'me': ME}

# ---------------------------------------------------------------- text
def spoken_text(t):
    # (text, None) if the characters match what is said aloud, else (None, reason). "%20" -> "yüzde yirmi"
    if not t or not t.strip(): return None, 'empty text'
    if re.search(r'\d[.,:/]\d', t): return None, 'decimal, date or time'
    t = re.sub(r'%\s*(\d+)', r'yüzde \1', t)
    t = re.sub(r'\d+', lambda m: digits_to_words(int(m.group())) if len(m.group()) <= 12 and (m.group()[0] != '0' or m.group() == '0')
               else m.group(), t)
    if re.search(r'\d', t): return None, 'number with no clear reading'
    if re.search(r'[₺$€£%&@#=+*/\\<>\[\]{}|~^_°²]|https?:|www\.', t): return None, 'symbol'
    if re.search(r'[^\W\d_a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]', t): return None, 'other alphabet'
    n = norm_text(t)
    if not re.search(r'[a-zçğıöşü]', n): return None, 'empty text'
    if len(n) > MAX_CHARS: return None, 'text too long'
    w = n.split()
    if len(w) > 4 and collections.Counter(w).most_common(1)[0][1] > 0.4 * len(w): return None, 'repeated words'
    return ' '.join(t.split()), None

_ORD = dict(bir='birinci', iki='ikinci', üç='üçüncü', dört='dördüncü', beş='beşinci', altı='altıncı', yedi='yedinci', sekiz='sekizinci',
            dokuz='dokuzuncu', on='onuncu', yirmi='yirminci', otuz='otuzuncu', kırk='kırkıncı', elli='ellinci', altmış='altmışıncı',
            yetmiş='yetmişinci', seksen='sekseninci', doksan='doksanıncı', yüz='yüzüncü', bin='bininci', milyon='milyonuncu',
            milyar='milyarıncı', sıfır='sıfırıncı')
def ordinal(n):
    w = digits_to_words(n).split()
    return ' '.join(w[:-1] + [_ORD[w[-1]]])

def plain(t):
    # for comparing texts: lower case, digits as words ("3. kat" -> "üçüncü kat"), no punctuation
    t = re.sub(r'%\s*(?=\d)', 'yüzde ', t); t = re.sub(r'\d{1,3}(\.\d{3})+\b', lambda m: m.group().replace('.', ''), t)
    t = re.sub(r'\b(\d{1,9})\.(?= [a-zçğıöşü])', lambda m: ordinal(int(m.group(1))), t)
    t = t.replace('I', 'ı').replace('İ', 'i').lower().replace('â', 'a').replace('î', 'i').replace('û', 'u')
    t = re.sub(r'\d+', lambda m: digits_to_words(int(m.group())) if len(m.group()) <= 12 else m.group(), t)
    t = re.sub(r"['’]", '', t)
    return ' '.join(re.sub(r'[^\w ]', ' ', t).split())

def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]

_LETTER = dict(zip('abcçdefgğhıijklmnoöprsştuüvyzwxq', 'a be ce çe de e fe ge ğe he ı i je ke le me ne o ö pe re se şe te u ü ve ye ze ve iks kû'.split()))
_UNIT = dict(mg='miligram', kg='kilogram', gr='gram', km='kilometre', cm='santimetre', mm='milimetre', ml='mililitre', gb='gigabayt', mb='megabayt', tb='terabayt',
             tl='lira')
_MONTH = 'Ocak Şubat Mart Nisan Mayıs Haziran Temmuz Ağustos Eylül Ekim Kasım Aralık'.split()
def number_words(d):
    # "02" -> "sıfır iki", "00" -> "sıfır sıfır"
    z = len(d) - len(d.lstrip('0')) if d.strip('0') else len(d) - 1
    return ' '.join(['sıfır'] * z + [digits_to_words(int(d))])

def spoken_forms(t):
    # ways to read aloud what a recogniser wrote: it writes "9,2 mg", "02.09.2024" and "CHP" where the speaker said the words.
    # K is read "ke" or "ka" in abbreviations, so there are up to two forms
    t = re.sub(r'\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b', lambda m: f'{m[1]} {_MONTH[int(m[2]) - 1]} {m[3]}' if 1 <= int(m[2]) <= 12 else m[0], t)
    t = re.sub(r'%\s*(?=\d)', 'yüzde ', t); t = re.sub(r'\d{1,3}(\.\d{3})+\b', lambda m: m[0].replace('.', ''), t)
    t = re.sub(r'(\d+),(\d+)', lambda m: f'{number_words(m[1])} virgül {number_words(m[2])}', t)
    t = re.sub(r'(?<=\d):(?=\d)', ' ', t)
    t = re.sub(r'\b0\d*', lambda m: number_words(m[0]), t)
    t = re.sub(r'\b(' + '|'.join(_UNIT) + r')\b', lambda m: _UNIT[m[0].lower()], t, flags=re.I)
    def letters(t, k): return re.sub(r'\b[A-ZÇĞİÖŞÜ]{2,5}\b', lambda m: ''.join(k if c == 'K' else _LETTER['i' if c == 'İ' else 'ı' if c == 'I' else c.lower()] for c in m[0]), t)
    return {letters(t, 'ke'), letters(t, 'ka')}

def cer(ref, hyp):
    # spaces do not count: "lig tv" and "LigTV" sound the same. The recogniser's text is compared as written and as read aloud
    r = plain(ref).replace(' ', '')
    return min(edit_distance(r, plain(h).replace(' ', '')) for h in {hyp} | spoken_forms(hyp)) / max(1, len(r))

class LeakCheck:
    # keeps benchmark and validation sentences out of the training text: same sentence, or a shared run of 5 words
    def __init__(s, sentences):
        s.full, s.grams = set(), set()
        for t in sentences:
            w = plain(t).split(); s.full.add(' '.join(w))
            s.grams.update(tuple(w[i:i + 5]) for i in range(len(w) - 4))
    def hit(s, t):
        w = plain(t).split()
        return ' '.join(w) in s.full or any(tuple(w[i:i + 5]) in s.grams for i in range(len(w) - 4))

def freya_sentences():
    from huggingface_hub import hf_hub_download
    p = hf_hub_download('freyavoice/freya-tr-eval', 'freya_tr_eval.jsonl', repo_type='dataset')
    return [json.loads(l)['text'] for l in open(p, encoding='utf-8')]

# ---------------------------------------------------------------- audio
def load_audio(path):
    # any file ffmpeg reads -> mono float32 at 24 kHz
    r = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', path, '-vn', '-ac', '1', '-ar', str(SR), '-f', 's16le', '-'],
                       capture_output=True)
    if r.returncode and not r.stdout: raise RuntimeError(f'ffmpeg: {r.stderr.decode(errors="replace")[:200]}')
    return np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768

def resample(x, sr, to=SR):
    if sr == to: return np.asarray(x, np.float32)
    g = math.gcd(int(sr), int(to))
    return resample_poly(np.asarray(x, np.float32), to // g, sr // g).astype(np.float32)

def _runs(mask):
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))

def _speech_db(x, hop=SR // 100, block=6000):
    # level per 10 ms and a speech mask. The noise floor is measured per minute, so long files with changing noise work
    n = len(x) // hop
    db = 10 * np.log10((x[:n * hop].reshape(n, hop).astype(np.float64) ** 2).mean(1) + 1e-10)
    floor = np.concatenate([np.full(len(db[i:i + block]), np.percentile(db[i:i + block], 10)) for i in range(0, n, block)]) if n else db
    sp = (db > floor + 12) & (db > -60)
    for s, e in _runs(~sp):
        if 0 < s and e < n and e - s < 25: sp[s:e] = True        # pause under 0.25 s is still speech
    for s, e in _runs(sp):
        if e - s < 15: sp[s:e] = False                           # burst under 0.15 s is a click
    return db, floor, sp

def trim(x, pad=0.10):
    r = _runs(_speech_db(x)[2])
    if not r: return None
    hop = SR // 100
    return x[max(0, r[0][0] * hop - int(pad * SR)):min(len(x), r[-1][1] * hop + int(pad * SR))]

def level(x):
    rms = np.sqrt((x.astype(np.float64) ** 2).mean()) + 1e-9
    return (x * min(10 ** (TARGET_DBFS / 20) / rms, 0.99 / (np.abs(x).max() + 1e-9))).astype(np.float32)

def segments(x, min_s=1.5, max_s=12.0, join=0.5, edge=0.12):
    # cut a long recording at pauses into pieces of min_s to max_s seconds. Returns [(start, end)] in seconds
    db, _, sp = _speech_db(x)
    cap = int((max_s - 2 * edge) * 100)
    out, cur = [], None
    for s, e in _runs(sp):
        while e - s > cap:                                       # no pause long enough: cut at the quietest moment
            if cur: out.append(cur); cur = None
            c = s + cap // 2 + int(np.argmin(db[s + cap // 2:s + cap])); out.append((s, c)); s = c
        if cur and s - cur[1] <= join * 100 and e - cur[0] <= cap: cur = (cur[0], e)
        else:
            if cur: out.append(cur)
            cur = (s, e)
    if cur: out.append(cur)
    T = len(x) / SR
    return [(max(0.0, s / 100 - edge), min(T, e / 100 + edge)) for s, e in out if (e - s) / 100 >= min_s]

def snr_db(x):
    # speech level over pause level inside the clip; music or noise under the voice makes it small
    db, _, sp = _speech_db(x)
    if not sp.any(): return 0.0
    return float(np.percentile(db[sp], 60) - np.percentile(db, 5))

def median_f0(x):
    # median pitch by autocorrelation, in Hz; None if there is almost no voiced speech
    y = resample(x, SR, 8000); win, hop = 320, 160
    if len(y) < win * 2: return None
    f = np.stack([y[i:i + win] for i in range(0, len(y) - win, hop)]); f = f - f.mean(1, keepdims=True)
    f = f[(f ** 2).mean(1) > 0.1 * (y ** 2).mean()]
    if len(f) < 10: return None
    ac = np.fft.irfft(np.abs(np.fft.rfft(f, 1024)) ** 2)[:, :win]
    ac = ac / (ac[:, :1] + 1e-12) / (1 - np.arange(win) / win)
    lo, hi = 8000 // 350, 8000 // 70
    seg = ac[:, lo:hi]; best = seg.max(1)
    # first lag close to the best one, so the pitch is not read an octave too low
    k = np.argmax(seg >= 0.9 * best[:, None], 1)
    # that lag can sit on the rising edge of the peak: walk up to its top
    for i in range(len(k)):
        while k[i] + 1 < seg.shape[1] and seg[i, k[i] + 1] > seg[i, k[i]]: k[i] += 1
    ok = best > 0.5
    return float(np.median(8000 / (k[ok] + lo))) if ok.sum() >= 10 else None

def gender_tag(x):
    f = median_f0(x)
    if f is None or 160 <= f <= 175: return None, f              # unclear: the caller drops the clip
    return (MALE if f < 160 else FEMALE), f

def pauses(x):
    # -> (pauses, seconds from first to last loud frame). A pause is a run of >= 150 ms below 10% of the loudest frame,
    # as pace() in exp/naturalness.py counts them
    f = np.lib.stride_tricks.sliding_window_view(np.pad(np.asarray(x, np.float32), 512, mode='reflect'), 1024)[::240]
    rms = np.sqrt((f.astype(np.float64) ** 2).mean(1)); on = np.where(rms > 0.1 * rms.max())[0]
    if len(on) == 0: return 0, 0.0
    d = np.diff(np.concatenate([[0], (rms[on[0]:on[-1] + 1] < 0.1 * rms.max()).astype(np.int8), [0]]))
    return int(((np.where(d == -1)[0] - np.where(d == 1)[0]) >= 15).sum()), (on[-1] - on[0] + 1) * 0.01


def clip_problem(x, text):
    d = len(x) / SR
    if not MIN_SECONDS <= d <= MAX_SECONDS: return 'length'
    c = len(norm_text(text)) / d
    if not CPS_MIN <= c <= CPS_MAX: return 'speaking rate'
    if (np.abs(x) >= 0.999).mean() > 0.001: return 'clipping'
    return None

# ---------------------------------------------------------------- models (loaded on first use, replaced by fakes in tests)
def device():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'

class Mimi:
    def __init__(s, model=None):
        s.dev = device()
        if model is None:
            from transformers import MimiModel
            model = MimiModel.from_pretrained('kyutai/mimi')
        s.m = model.to(s.dev).eval()
    def encode(s, wavs):
        # list of 24 kHz arrays -> list of (frames, 8) codes. Mimi is causal, so padding does not change the codes before it
        import torch
        x = torch.zeros(len(wavs), 1, max(len(w) for w in wavs))
        for i, w in enumerate(wavs): x[i, 0, :len(w)] = torch.from_numpy(np.asarray(w, np.float32))
        with torch.no_grad(): c = s.m.encode(x.to(s.dev), num_quantizers=N_CB).audio_codes.cpu().numpy()
        return [c[i, :, :math.ceil(len(w) / SPF)].T for i, w in enumerate(wavs)]
    def decode(s, codes):
        import torch
        with torch.no_grad():
            return s.m.decode(torch.from_numpy(codes.T[None].astype(np.int64)).to(s.dev)).audio_values[0, 0].float().cpu().numpy()

class Whisper:
    def __init__(s, name='large-v3-turbo'):
        from faster_whisper import WhisperModel
        d = device(); s.m = WhisperModel(name, device=d, compute_type='float16' if d == 'cuda' else 'int8')
    def __call__(s, x, language='tr'):
        segs, info = s.m.transcribe(resample(x, SR, 16000), language=language, beam_size=5, condition_on_previous_text=False)
        segs = list(segs)
        lp = float(np.mean([g.avg_logprob for g in segs])) if segs else -9.0
        return dict(text=' '.join(g.text.strip() for g in segs), logprob=lp, language=info.language, language_prob=info.language_probability)

class Speaker:
    # the same speaker model as the project's voice similarity score (05b)
    def __init__(s, name='microsoft/wavlm-base-plus-sv'):
        from transformers import AutoFeatureExtractor, WavLMForXVector
        s.dev = device(); s.fe = AutoFeatureExtractor.from_pretrained(name); s.m = WavLMForXVector.from_pretrained(name).to(s.dev).eval()
    def __call__(s, x):
        import torch
        i = s.fe(resample(x, SR, 16000), sampling_rate=16000, return_tensors='pt').to(s.dev)
        with torch.no_grad(): e = s.m(**i).embeddings[0].float().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-9)

class Utmos:
    # predicted naturalness, 1 to 5
    def __init__(s):
        import torch
        s.dev = device(); s.m = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True).to(s.dev).eval()
    def __call__(s, x):
        import torch
        with torch.no_grad(): return float(s.m(torch.from_numpy(resample(x, SR, 16000))[None].to(s.dev), 16000)[0])

# ---------------------------------------------------------------- shard files
def sequence(text, tag, codes):
    a = (codes.astype(np.int64) + AUDIO_BASE + np.arange(N_CB) * CB_SIZE).reshape(-1)
    return np.concatenate([[BOS, tag], encode_text(text), [SEP], a, [EOS]]).astype(np.uint16)

def read_shard(path):
    # -> [(tag, text, codes (frames, 8))], the inverse of sequence()
    from src.common import CHARS, CHAR_BASE
    d = np.load(path); ends = np.cumsum(d['lens']); out = []
    for a, b in zip(ends - d['lens'], ends):
        q = d['tokens'][a:b].astype(np.int64); j = int(np.argmax(q == SEP))
        out.append((int(q[1]), ''.join(CHARS[t - CHAR_BASE] for t in q[2:j]), (q[j + 1:-1] - AUDIO_BASE).reshape(-1, N_CB) % CB_SIZE))
    return out

class Writer:
    # Clips collect in memory and land as train_00000.npz + train_00000.jsonl (one line per clip: source, scores).
    # Stop at any time and run again: clips in finished shards and rejected clips are skipped.
    def __init__(s, out, mimi, per_shard=500, batch=32, group=None):
        os.makedirs(out, exist_ok=True)
        s.out, s.mimi, s.per_shard, s.batch = out, mimi, per_shard, batch
        s.group = group or (32 if device() == 'cuda' else 8)          # Mimi on a CPU needs about 10 GB for 32 clips of 16 s
        s.wait, s.buf, s.done, s.sources, s.new_sources = [], [], set(), set(), []
        s.clips, s.seconds, s.reasons = 0, 0.0, collections.Counter()
        shards = sorted(glob.glob(f'{out}/train_*.npz')); s.next = 0
        for p in shards:
            s.next = max(s.next, int(re.search(r'train_(\d+)\.npz$', p).group(1)) + 1)
            for l in open(p[:-4] + '.jsonl', encoding='utf-8'):
                m = json.loads(l); s.done.add(m['key']); s.clips += 1; s.seconds += m['seconds']
        s.rej_path, s.src_path = f'{out}/rejected.jsonl', f'{out}/sources.jsonl'
        for m in s._lines(s.rej_path): s.done.add(m['key']); s.reasons[m['reason']] += 1
        for m in s._lines(s.src_path): s.sources.add(m['source'])
    @staticmethod
    def _lines(p):
        # a run killed in the middle of a write leaves half a line at the end: skip it
        for l in open(p, encoding='utf-8') if os.path.exists(p) else []:
            try: yield json.loads(l)
            except json.JSONDecodeError: pass
    def add(s, key, x, text, tag, **meta):
        meta.setdefault('pauses', pauses(x)[0])                     # lets training pick clips that pause like people do
        s.wait.append((key, np.asarray(x, np.float32), text, tag, meta)); s.done.add(key)
        s.clips += 1; s.seconds += len(x) / SR
        if len(s.wait) >= s.batch: s._encode()
        if len(s.buf) >= s.per_shard: s.flush()
    def reject(s, key, reason, **meta):
        s.done.add(key); s.reasons[reason] += 1
        with open(s.rej_path, 'a', encoding='utf-8') as f: f.write(json.dumps(dict(key=key, reason=reason, **meta), ensure_ascii=False) + '\n')
    def source_done(s, source): s.new_sources.append(source)     # saved with the next shard, so no clip is lost in a crash
    def _encode(s):
        if not s.wait: return
        order = sorted(s.wait, key=lambda w: len(w[1]))
        codes = [c for i in range(0, len(order), s.group) for c in s.mimi.encode([w[1] for w in order[i:i + s.group]])]     # similar lengths together
        for (key, x, text, tag, meta), c in zip(order, codes):
            s.buf.append((sequence(text, tag, c), dict(key=key, tag=int(tag), seconds=round(len(x) / SR, 2), text=text, **meta)))
        s.wait = []
    def flush(s):
        s._encode()
        if s.buf:
            name = f'{s.out}/train_{s.next:05d}'
            with open(name + '.jsonl', 'w', encoding='utf-8') as f:
                for _, m in s.buf: f.write(json.dumps(m, ensure_ascii=False) + '\n')
            tmp = f'{s.out}/.tmp_{s.next:05d}.npz'
            np.savez(tmp, tokens=np.concatenate([q for q, _ in s.buf]), lens=np.array([len(q) for q, _ in s.buf], np.int32))
            os.replace(tmp, name + '.npz')
            s.next += 1; s.buf = []
        if s.new_sources:
            with open(s.src_path, 'a', encoding='utf-8') as f:
                for x in s.new_sources: f.write(json.dumps(dict(source=x), ensure_ascii=False) + '\n')
            s.sources.update(s.new_sources); s.new_sources = []
    def summary(s):
        n = s.clips + sum(s.reasons.values())
        return f'{s.clips} clips, {s.seconds / 3600:.2f} h kept ({s.clips / max(1, n):.0%}) | rejected: {dict(s.reasons.most_common())}'
