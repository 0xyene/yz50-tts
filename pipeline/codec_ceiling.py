# How much clarity and voice does Mimi itself lose, before any model of ours? Real clips -> Mimi with 8, 16 and 32 codebooks -> scores.
# A model trained on 8 codebooks cannot sound clearer than the 8-codebook row.
#   python -m pipeline.codec_ceiling --wavs demo-day/my_read --n 50 --whisper large-v3 --voice
import argparse, glob, json
from pipeline.core import *

def ceiling(clips, mimi, asr, speaker=None, books=(8, 16, 32), log=print):
    # reference text = what Whisper hears in the untouched clip, so only the damage done by the codec counts
    import torch
    refs = [asr(x)['text'] for x in clips]; out = {}
    for q in books:
        e = n = 0; sims = []
        for x, r in zip(clips, refs):
            with torch.no_grad():
                c = mimi.m.encode(torch.from_numpy(x)[None, None].to(mimi.dev), num_quantizers=q).audio_codes
                y = mimi.m.decode(c).audio_values[0, 0].float().cpu().numpy()[:len(x)]
            r, h = plain(r), plain(asr(y)['text']); e += edit_distance(r, h); n += len(r)
            if speaker: sims.append(float(speaker(x) @ speaker(y)))
        out[q] = dict(cer=round(e / max(1, n), 4), clips=len(clips), **(dict(voice=round(float(np.mean(sims)), 4)) if sims else {}))
        log(q, 'codebooks:', out[q])
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--wavs', required=True); ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--whisper', default='large-v3'); ap.add_argument('--voice', action='store_true')
    a = ap.parse_args()
    files = sorted(glob.glob(f'{a.wavs}/*.wav')); files = files[::max(1, len(files) // a.n)][:a.n]
    clips = [level(t) for t in (trim(load_audio(p)) for p in files) if t is not None]
    print(json.dumps(ceiling(clips, Mimi(), Whisper(a.whisper), Speaker() if a.voice else None)))
