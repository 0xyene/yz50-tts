# Runs without a GPU or downloads: synthetic audio and stand-in models.
import io, os, sys, glob, json, tarfile
import numpy as np, pytest, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.core import *
from pipeline import core, distill as D, scrape as S

def voice(sec, f0=120.0, seed=0, noise=0.0005):
    # buzz with syllable-like loudness: enough for the segmenter, the pitch tracker and the level code
    t = np.arange(int(sec * SR)) / SR; r = np.random.default_rng(seed)
    x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 12)) * (0.55 + 0.45 * np.sin(2 * np.pi * 4 * t))
    return (0.1 * x + noise * r.standard_normal(len(t))).astype(np.float32)
def quiet(sec): return (0.0003 * np.random.default_rng(1).standard_normal(int(sec * SR))).astype(np.float32)

class FakeMimi:
    def encode(s, wavs): return [np.random.default_rng(len(w)).integers(0, CB_SIZE, (math.ceil(len(w) / SPF), N_CB)) for w in wavs]
class FakeSpeaker:
    def __call__(s, x): f = median_f0(x) or 400; e = np.array([np.cos(f / 100), np.sin(f / 100)]); return e
GATES = dict(snr=20, speaker=None, mos=None, min_mos=0)
NOLEAK = LeakCheck([])

def test_text():
    assert spoken_text('İşler %20 arttı, 3 kişi geldi.')[0] == 'İşler yüzde yirmi arttı, üç kişi geldi.'
    for bad in ['Saat 12:30 oldu', '3,5 lira', 'a@b.com', 'Привет dünya', '007 geldi', '', '...', 'evet evet evet evet evet']: assert spoken_text(bad)[1], bad
    assert cer('Merhaba, dünya!', 'merhaba dünya') == 0 and cer('IŞIK', 'ışık') == 0 and cer('20 lira', 'yirmi lira') == 0
    assert cer('Üçüncü kata çıkın.', '3. kata çıkın') == 0 and cer('Lig tv izle', 'LigTV izle') == 0 and cer('Yüzde kırk ikisi otuz bin yüz lira', "%42'si 30.100 lira") < 0.06 and cer('Numaram üç. Tamam.', 'Numaram 3. Tamam.') == 0
    said = [("cehepe'de", "CHP'de"), ("segeka'ya göre", "SGK'ya göre"), ('yüzde iki virgül dokuzluk', "%2,9'luk"), ('beş yüz miligram', '500 mg'), ('dokuz virgül sıfır sıfır lira', '9,00 TL'),
            ('sıfır iki Eylül iki bin yirmi dört', '02.09.2024'), ('bir virgül altmış sekiz', '1,68')]
    assert all(cer(r, h) == 0 for r, h in said), [(r, h, cer(r, h)) for r, h in said]
    assert min(cer('cehepe', 'MHP'), cer('yüzde iki virgül dokuz', '%2,8'), cer('on dört ocak', '15 ocak')) > 0.05      # wrong words still fail the 5% limit

def test_leak():
    l = LeakCheck(['Bugün hava çok güzel ve sıcak olacak.', 'Tamam.'])
    assert l.hit('bugün hava çok güzel ve') and l.hit('TAMAM!') and not l.hit('Bugün hava çok kötü ve soğuk.')

def test_segments():
    x = np.concatenate([quiet(1), voice(3), quiet(1), voice(4), quiet(0.3), voice(3), quiet(1), voice(0.5), quiet(1), voice(30), quiet(1)])
    s = segments(x)
    assert abs(s[0][0] - 0.88) < 0.05 and abs(s[0][1] - 4.12) < 0.06
    assert all(1.5 <= b - a <= 12.01 for a, b in s) and abs(s[1][1] - s[1][0] - 7.54) < 0.1
    assert sum(b - a for a, b in s) > 38
    assert abs(len(trim(np.concatenate([quiet(1), voice(3), quiet(1)]))) / SR - 3.2) < 0.06

def test_pitch_and_snr():
    for f in (90, 120, 150, 200, 240): assert abs(median_f0(voice(2, f)) - f) < 4
    assert gender_tag(voice(2, 110))[0] == MALE and gender_tag(voice(2, 220))[0] == FEMALE and gender_tag(voice(2, 168))[0] is None
    x = np.concatenate([quiet(.3), voice(2), quiet(.3)])
    assert snr_db(x) > 30 > 15 > snr_db(x + 0.03 * np.random.default_rng(0).standard_normal(len(x)).astype(np.float32))

def test_shards_roundtrip_and_resume(tmp_path):
    w = Writer(str(tmp_path), FakeMimi(), per_shard=4, batch=3)
    for i in range(10): w.add(f'k{i}', voice(1 + i / 4), f'Cümle sayısı {"a" * (i + 1)}.', ME, cat='x')
    w.reject('bad', 'words')
    n = len(glob.glob(f'{tmp_path}/train_*.npz')); assert n >= 1
    w2 = Writer(str(tmp_path), FakeMimi(), per_shard=4); left = [i for i in range(10) if f'k{i}' not in w2.done]
    assert left and 'bad' in w2.done                       # unsaved clips are not lost: they are simply not marked as done
    for i in left: w2.add(f'k{i}', voice(1 + i / 4), f'Cümle sayısı {"a" * (i + 1)}.', ME, cat='x')
    w2.flush()
    clips = [c for p in sorted(glob.glob(f'{tmp_path}/train_*.npz')) for c in read_shard(p)]
    metas = [json.loads(l) for p in sorted(glob.glob(f'{tmp_path}/train_*.jsonl')) for l in open(p, encoding='utf-8')]
    assert len(clips) == 10 and {m['key'] for m in metas} == {f'k{i}' for i in range(10)}
    for (tag, text, codes), m in zip(clips, metas):
        assert tag == ME and text == norm_text(m['text']) and abs(len(codes) - m['seconds'] * FRAME_RATE) <= 1
        assert (codes == FakeMimi().encode([voice(m['seconds'])])[0]).all()

def test_sentences():
    rows = [dict(id=i, text=t, cat=c) for i, (t, c) in enumerate([('ihtiyacınız olursa beni arayın.', 'a'), ('Ihtiyacınız olursa beni arayın', 'a'), ('Kısa', 'a'),
            ('Bugün hava çok güzel ve sıcak.', 'b'), ('Jüri objektif kararını vagonda açıkladı.', 'b'), ('Bana kitabı uzatır mısın lütfen?', 'b')])]
    out = D.pick_sentences(rows, 3, LeakCheck(['Bugün hava çok güzel ve sıcak.']))
    assert [o['text'] for o in out if o['cat'] == 'a'][0] == 'İhtiyacınız olursa beni arayın.' and all('hava' not in o['text'] for o in out)

def test_distill(tmp_path):
    clips = [(f'r{i}', 'gerçek cümle', level(voice(3 + i % 3, 118 + i % 5, i))) for i in range(20)]
    v = D.Voice(clips, FakeSpeaker()); (tmp_path / 'r').mkdir()
    refs = D.references(clips, v, str(tmp_path / 'r'), n=3); assert len(refs) == 3 and all(15 < sf.info(p).duration < 27 for p in refs)
    said = {}
    class Teacher:
        # sentence 1: always the wrong voice; sentence 2: wrong words on the first try; sentence 3: silence
        def speak(s, text, ref, seed):
            k = said[text] = said.get(text, 0) + 1; i = int(text.split()[-1] == 'bir'), int('iki' in text)
            if 'üç' in text: return np.zeros(48000), 48000
            y = np.concatenate([quiet(.4), voice(2, 230 if i[0] else 120), quiet(.4)])
            Teacher.now = 'yanlış' if i[1] and k == 1 else text
            return np.repeat(y, 2), 48000
    items = [dict(id=i, text=f'Bu denemenin numarası {n}', cat='t') for i, n in enumerate(['sıfır', 'bir', 'iki', 'üç'])]
    w = Writer(str(tmp_path / 'out'), FakeMimi())
    r = D.distill(items, Teacher(), refs, v, lambda x: dict(text=Teacher.now), w)
    assert r['kept'] == 2 and r['rejected'] == {'voice': 1, 'silence': 1} and said[items[2]['text']] == 2 and said[items[1]['text']] == 3
    (tag, text, codes), = [c for c in read_shard(f'{tmp_path}/out/train_00000.npz') if 'iki' in c[1]]
    assert tag == ME and abs(len(codes) / FRAME_RATE - 2.2) < 0.15 and len(glob.glob(f'{tmp_path}/out/listen/*.wav')) == 2
    n = sum(said.values()); D.distill(items, Teacher(), refs, v, None, Writer(str(tmp_path / 'out'), FakeMimi())); assert sum(said.values()) == n
    left = D.untried(items, str(tmp_path / 'out')); assert left == []                                     # every sentence was tried
    w2 = Writer(str(tmp_path / 'slow'), FakeMimi()); D.distill(items[2:3], Teacher(), refs, v, lambda x: dict(text=Teacher.now), w2, speed=0.87)
    (_, _, slow), = read_shard(f'{tmp_path}/slow/train_00000.npz')
    assert abs(len(slow) / len(codes) - 1 / 0.87) < 0.06 and json.loads(open(f'{tmp_path}/slow/train_00000.jsonl').readline())['speed'] == 0.87
    D.prep_lora(clips, str(tmp_path / 'lora'), '/m'); assert len(open(tmp_path / 'lora/train.jsonl').readlines()) == 20

def test_me_recordings(tmp_path):
    rows = [dict(id=f'r{i}', text=f'cümle {i}', src='own' if i < 5 else 'alania') for i in range(40)]
    json.dump(rows, open(tmp_path / 'sentences.json', 'w'))
    with open(tmp_path / 'metadata.jsonl', 'w') as f:
        for r in rows: f.write(json.dumps(dict(id=r['id'])) + '\n'); sf.write(tmp_path / f"{r['id']}.wav", np.concatenate([quiet(.5), voice(1.5), quiet(.5)]), SR)
    clips, val = D.load_me(str(tmp_path))
    assert len(clips) == 38 and val and set(val) == {'cümle 15', 'cümle 35'}

def test_scrape_recordings(tmp_path):
    x = np.concatenate([quiet(1), voice(3, 110), quiet(1), voice(4, 220), quiet(1), voice(3, 110), quiet(1), voice(3, 110), quiet(1)])
    (tmp_path / 'in').mkdir(); sf.write(tmp_path / 'in/a.wav', x, SR); (tmp_path / 'in/broken.mp3').write_bytes(b'nope')
    say = iter([('Bugün hava çok güzel.', 'tr'), ('Yarın pazara birlikte gideriz.', 'tr'), ('Hello there my friend.', 'en'), ('Saat 12:30 oldu artık.', 'tr')])
    def asr(x, language): t, l = next(say); return dict(text=t, logprob=-.1, language=l, language_prob=.99)
    w = Writer(str(tmp_path / 'out'), FakeMimi()); logs = []
    S.from_recordings(S.folder_items(str(tmp_path / 'in')), asr, w, GATES, NOLEAK, log=logs.append)
    assert [(c[0], c[1]) for c in read_shard(f'{tmp_path}/out/train_00000.npz')] and w.reasons == {'not Turkish': 1, 'decimal, date or time': 1}
    assert {c[0] for c in read_shard(f'{tmp_path}/out/train_00000.npz')} == {MALE, FEMALE} and any('broken' in l for l in logs)
    S.from_recordings(S.folder_items(str(tmp_path / 'in')), None, Writer(str(tmp_path / 'out'), FakeMimi()), GATES, NOLEAK, log=logs.append)   # nothing left to do

def test_tar_pairs(tmp_path):
    p = tmp_path / 'c.tar.gz'
    with tarfile.open(p, 'w:gz') as t:
        def put(n, b): i = tarfile.TarInfo(n); i.size = len(b); t.addfile(i, io.BytesIO(b))
        for k in range(3):
            b = io.BytesIO(); sf.write(b, resample(np.concatenate([quiet(.3), voice(2), quiet(.3)]), SR, 16000), 16000, format='WAV')
            a = (f'd/{k}.wav', b.getvalue()), (f'd/{k}.txt', f'bu bir deneme cümlesi {"abc"[k]}'.encode())
            for n, d in (a if k % 2 else a[::-1]): put(n, d)
    w = Writer(str(tmp_path / 'o'), FakeMimi()); S.from_pairs(S.tar_pairs(open(p, 'rb'), 'issai', 'MIT'), w, GATES, NOLEAK)
    assert w.clips == 3 and {c[0] for c in read_shard(f'{tmp_path}/o/train_00000.npz')} == {MALE}
    w2 = Writer(str(tmp_path / 'o2'), FakeMimi()); S.from_pairs(S.tar_pairs(open(p, 'rb'), 'issai', 'MIT'), w2, GATES, NOLEAK, workers=2)     # same in parallel
    assert np.array_equal(np.load(f'{tmp_path}/o2/train_00000.npz')['tokens'], np.load(f'{tmp_path}/o/train_00000.npz')['tokens'])

def test_licences_and_feeds(monkeypatch):
    ok = 'https://creativecommons.org/licenses/by-nc/4.0/'
    assert S.open_licence(ok) and S.open_licence('http://creativecommons.org/publicdomain/mark/1.0/') and not S.open_licence('https://creativecommons.org/licenses/by-nc-nd/4.0/') and not S.open_licence(None)
    feed = '<rss xmlns:cc="http://backend.userland.com/creativeCommonsRssModule"><channel>%s<item><enclosure url="https://x.org/1.mp3"/></item></channel></rss>'
    monkeypatch.setattr(S, 'get', lambda u: (feed % (f'<cc:license>{ok}</cc:license>' if 'open' in u else '')).encode())
    assert [i['url'] for i in S.rss_items(['http://open', 'http://closed'])] == ['https://x.org/1.mp3']
    assert S.parse_captions({'a-b-00001-00000150-00000420': 'merhaba'}) == [(1.5, 4.2, 'merhaba')]

def test_captions():
    caps = [(0, 2, 'Merhaba arkadaşlar.'), (2, 5, 'Bugün hava çok güzel,'), (5, 8, 'dışarı çıkalım.')]
    assert S.caption_text(caps, 2.5, 7) == 'Bugün hava çok güzel, dışarı çıkalım.' and S.caption_text(caps, 7, 15) is None and S.caption_text(caps, 20, 25) is None
    assert S.cer_inside(S.caption_text(caps, 1, 7), 'hava çok güzel dışarı') == 0 < 0.5 < S.cer_inside('Bugün hava çok güzel', 'Yarın pazara gideriz')

def test_archive(monkeypatch):
    pages = {'1': [dict(identifier='book', licenseurl='http://creativecommons.org/publicdomain/mark/1.0/'), dict(identifier='nd', licenseurl='https://creativecommons.org/licenses/by-nd/4.0/')], '2': []}
    def get(u):
        if 'advancedsearch' in u: return json.dumps(dict(response=dict(docs=pages[S.urllib.parse.parse_qs(u.split('?')[1])['page'][0]]))).encode()
        return json.dumps(dict(files=[dict(name='1.mp3', source='derivative', original='1.wav'), dict(name='1.wav', source='original'), dict(name='2.mp3', source='original'), dict(name='x.jpg', source='original')])).encode()
    monkeypatch.setattr(S, 'get', get); monkeypatch.setattr(S.time, 'sleep', lambda s: None)
    assert [i['source'] for i in S.archive_items('x')] == ['archive:book/1.wav', 'archive:book/2.mp3']

def test_real_mimi_shape():
    # the real Mimi network with random weights: same code layout and frame count as the rest of the project expects
    from transformers import MimiModel, MimiConfig
    x = [voice(1.01), voice(2.5)]
    c = core.Mimi(MimiModel(MimiConfig())).encode(x)
    assert [k.shape for k in c] == [(math.ceil(len(w) / SPF), 8) for w in x] and max(k.max() for k in c) < CB_SIZE

def test_alania_files(tmp_path, monkeypatch):
    # files come in order, the next one is fetched ahead, and each is deleted once used
    import pyarrow as pa, pyarrow.parquet as pq
    def fetch(i, config, folder):
        os.makedirs(folder, exist_ok=True); b = io.BytesIO(); sf.write(b, voice(2), SR, format='FLAC')
        t = pa.table(dict(id=[f'{i}-a'], audio=[dict(bytes=b.getvalue(), path=None)], text_spoken=['Bu bir deneme cümlesi.'], gender=['male'],
                          voice_id=['v'], qc_utmos=[3.5], license=['CC-BY-4.0']))
        pq.write_table(t, f'{folder}/x.parquet'); return f'{folder}/x.parquet'
    monkeypatch.setattr(S, 'alania_file', fetch)
    seen = []
    for i, p in S.alania_files([5, 7, 9]):
        seen.append((i, [k for k, *_ in S.alania_rows(p)]))
    assert seen == [(5, ['alania:5-a']), (7, ['alania:7-a']), (9, ['alania:9-a'])] and not os.path.exists(p)
    assert [k for k, *_ in S.alania_pairs([1])] == ['alania:1-a']

def test_yodas3_tar_index(tmp_path, monkeypatch):
    # the remote tar is read by byte ranges: names (also long PAX ones), offsets and sizes must match tarfile's own
    from pipeline import yodas3 as Y
    p = tmp_path / 'a.tar'
    with tarfile.open(p, 'w', format=tarfile.PAX_FORMAT) as t:
        for n, size in [('x' * 120 + '.json', 700), ('abc.webm', 3000), ('d' * 40 + '.webm', 10)]:
            i = tarfile.TarInfo(n); i.size = size; i.mtime = 1.5; t.addfile(i, io.BytesIO(os.urandom(size)))
    raw = p.read_bytes()
    monkeypatch.setattr(Y, 'get_range', lambda url, a, b: raw[a:b + 1])
    want = {m.name: (m.offset_data, m.size) for m in tarfile.open(p)}
    assert Y.tar_index('u', chunk=1024) == want and Y.tar_index('u', chunk=1 << 20) == want

def test_writer_records_pauses(tmp_path):
    x = np.concatenate([voice(1), quiet(.4), voice(1), quiet(.4), voice(1)])
    w = Writer(str(tmp_path / 'o'), FakeMimi()); w.add('k', x, 'bir iki üç', MALE); w.flush()
    assert json.loads(open(f'{tmp_path}/o/train_00000.jsonl').readline())['pauses'] == 2
