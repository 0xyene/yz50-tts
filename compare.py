# v1 ile v3'ü yan yana deneme sayfası. Yalnız bu bilgisayarda çalışır: python3 compare.py
# Üretim kodu tts.py'dedir; burada yalnız iki modeli yükleyip küçük bir web sayfasına bağlarız.
import base64, json, os, sys, threading, time, urllib.request, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

PORT = int(os.environ.get('PORT', 8650))
URL = f'http://127.0.0.1:{PORT}'
CKPT_DIR = os.path.expanduser(os.environ.get('CKPT_DIR', '~/yz50-tts-runs/ckpt'))
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {'v1': os.environ.get('V1_FILE', 'finetune_c_step01500.pt'),
          'v3': os.environ.get('V3_FILE', 'tts_v3_voice_distill_step00900_a0.6_cfg1.5.pt')}

def already_running():
    try: return urllib.request.urlopen(URL + '/api/status', timeout=2).headers.get('X-App') == 'yz50-compare'
    except OSError: return False

state = {k: SimpleNamespace(model=None, error=None, steps=0) for k in MODELS}
mimi, tts = None, None
lock = threading.Lock()                                                # tek işlemci: aynı anda tek üretim

def load_all():
    global mimi, tts
    try:
        import tts as t
    except Exception as e:
        for s in state.values(): s.error = f'tts.py açılamadı: {e}'
        return
    tts = t
    for k, fname in MODELS.items():
        s = state[k]
        try:
            path = os.path.join(CKPT_DIR, fname)                       # bilgisayarda yoksa Hugging Face'ten iner
            os.environ['CKPT_PATH'] = path if os.path.exists(path) else tts.hf_hub_download(tts.MODEL_REPO, fname)
            model, m = tts.load()
            mimi = mimi or m
            head = model.head if getattr(model, 'v3', False) else model.lm_head
            def count(*_, s=s): s.steps += 1                           # ilerleme: her adımda çıkış katmanı çalışır
            head.register_forward_hook(count)
            s.model = model
            print(f'{k} hazır: {fname}', flush=True)
        except Exception as e:
            s.error = f'{fname} yüklenemedi: {e}'
            print(s.error, flush=True)

def speak(key, text, seed, emit):
    s = state[key]
    if s.model is None: return emit({'error': s.error or 'Model henüz yükleniyor.'})
    full = ' '.join(tts.spell_numbers(text).split())
    clean = tts.clean(text)
    if not tts.encode_text(clean): return emit({'error': 'Türkçe bir cümle yaz.'})
    per_token = 2 if getattr(s.model, 'cfg_scale', 1.0) != 1.0 else 1  # yönlendirmeli örnekleme her adımı iki kez hesaplar
    if lock.locked(): emit({'wait': True})
    with lock:
        s.steps, t0, out = 0, time.time(), {}
        def work():
            try: out['a'] = tts.synth(s.model, mimi, clean, seed=seed)
            except Exception as e: out['error'] = str(e)
        th = threading.Thread(target=work); th.start()
        try:
            while th.is_alive():
                th.join(0.3)
                emit({'seconds': round(s.steps / per_token / tts.TOK_PER_S, 1)})
        finally: th.join()                                             # sayfa kapansa da kilidi üretim bitince bırak
        took = time.time() - t0
    if 'error' in out: return emit({'error': out['error']})
    a = out['a']
    emit({'wav': base64.b64encode(tts.to_wav(a)).decode(), 'audio_s': round(len(a) / tts.SR, 1), 'took_s': round(took, 1),
          'read': tts.norm_text(clean), 'cut': len(full) > len(clean), 'hit_limit': len(a) / tts.SR >= tts.MAX_SECONDS - 0.1})

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def head(self, code, ctype):
        self.send_response(code); self.send_header('Content-Type', ctype)
        self.send_header('X-App', 'yz50-compare'); self.send_header('Cache-Control', 'no-store'); self.end_headers()
    def do_GET(self):
        if self.path == '/':
            self.head(200, 'text/html; charset=utf-8')
            self.wfile.write(open(os.path.join(HERE, 'compare.html'), 'rb').read())
        elif self.path == '/api/status':
            self.head(200, 'application/json')
            self.wfile.write(json.dumps({k: {'ready': s.model is not None, 'error': s.error, 'file': MODELS[k]}
                                         for k, s in state.items()}).encode())
        else: self.head(404, 'text/plain')
    def do_POST(self):
        if self.path != '/api/speak' or self.headers.get('Content-Type') != 'application/json': return self.head(404, 'text/plain')
        try:
            q = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
            key, text, seed = q['model'], str(q['text']), int(q.get('seed', 0))
            if key not in state or not 0 <= seed < 2 ** 31: raise ValueError
        except (ValueError, KeyError, TypeError): return self.head(400, 'text/plain')
        self.head(200, 'application/x-ndjson')
        def emit(d): self.wfile.write(json.dumps(d).encode() + b'\n'); self.wfile.flush()
        try: speak(key, text, seed, emit)
        except (BrokenPipeError, ConnectionResetError): pass           # sayfa kapandı

if __name__ == '__main__':
    show = '--no-browser' not in sys.argv
    if already_running():
        print('Zaten açık:', URL)
        if show: webbrowser.open(URL)
        sys.exit()
    server = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)
    server.daemon_threads = True
    threading.Thread(target=load_all, daemon=True).start()
    print(f'Sayfa: {URL}  (kapatmak için Ctrl+C)', flush=True)
    if show: webbrowser.open(URL)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
