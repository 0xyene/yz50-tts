# %%
# Freya'nın normalizasyonu (benchmark.py'den aynen): küçük harf, rakamları yazıya çevir, noktalamayı at
_UNITS = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
_TENS = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]
_SCALES = [(10 ** 9, "milyar"), (10 ** 6, "milyon"), (10 ** 3, "bin")]
def digits_to_words(n):
    if n == 0: return "sıfır"
    parts = []
    for scale, name in _SCALES:
        if n >= scale:
            head = n // scale; n = n % scale
            if not (scale == 1000 and head == 1): parts.append(digits_to_words(head))
            parts.append(name)
    if n >= 100:
        if n // 100 > 1: parts.append(_UNITS[n // 100])
        parts.append("yüz"); n = n % 100
    if n >= 10: parts.append(_TENS[n // 10]); n = n % 10
    if n > 0: parts.append(_UNITS[n])
    return " ".join(parts)
