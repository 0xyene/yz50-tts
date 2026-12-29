"""Deterministic, rule-based Turkish text normalizer (Apache-2.0 clean-room implementation).

Handles Turkish dotted/dotless casing (İ/i, I/ı), cardinal & ordinal numbers, decimals,
clock times, dates, percentages, currency, measurement units, common Turkish acronyms,
and Turkish vowel-harmony / consonant-mutation suffix re-attachment.

Public API:
    normalize_turkish(text: str, preserve_punct: bool = True) -> str
    tr_lower(text: str) -> str
    tr_upper(text: str) -> str
    digits_to_words(n: int) -> str
    ordinal_to_words(n: int) -> str
    attach_turkish_suffix(stem: str, suffix: str, *, apostrophe: bool = False) -> str
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, Optional, Tuple

# ---------------------------------------------------------------------------
# Turkish casing (dotted İ/i vs dotless I/ı)
# ---------------------------------------------------------------------------
_COMBINING_DOT_ABOVE = '\u0307'


def tr_lower(text: str) -> str:
    """Turkish-aware lowercase: İ -> i, I -> ı, never leaving combining U+0307."""
    s = unicodedata.normalize('NFC', text)
    s = s.replace('I' + _COMBINING_DOT_ABOVE, 'i')
    s = s.replace('İ', 'i').replace('I', 'ı')
    return s.lower().replace(_COMBINING_DOT_ABOVE, '')


def tr_upper(text: str) -> str:
    """Turkish-aware uppercase: i -> İ, ı -> I."""
    s = unicodedata.normalize('NFC', text)
    s = s.replace('i', 'İ').replace('ı', 'I')
    return s.upper()


# ---------------------------------------------------------------------------
# Cardinal and ordinal numbers
# ---------------------------------------------------------------------------
_UNITS = ('', 'bir', 'iki', 'üç', 'dört', 'beş', 'altı', 'yedi', 'sekiz', 'dokuz')
_TENS = ('', 'on', 'yirmi', 'otuz', 'kırk', 'elli', 'altmış', 'yetmiş', 'seksen', 'doksan')
_SCALES = (
    (10 ** 15, 'katrilyon'),
    (10 ** 12, 'trilyon'),
    (10 ** 9, 'milyar'),
    (10 ** 6, 'milyon'),
    (10 ** 3, 'bin'),
)
_DIGIT_WORDS = ('sıfır', 'bir', 'iki', 'üç', 'dört', 'beş', 'altı', 'yedi', 'sekiz', 'dokuz')

_ORDINAL_LAST: Dict[str, str] = {
    'sıfır': 'sıfırıncı',
    'bir': 'birinci',
    'iki': 'ikinci',
    'üç': 'üçüncü',
    'dört': 'dördüncü',
    'beş': 'beşinci',
    'altı': 'altıncı',
    'yedi': 'yedinci',
    'sekiz': 'sekizinci',
    'dokuz': 'dokuzuncu',
    'on': 'onuncu',
    'yirmi': 'yirminci',
    'otuz': 'otuzuncu',
    'kırk': 'kırkıncı',
    'elli': 'ellinci',
    'altmış': 'altmışıncı',
    'yetmiş': 'yetmişinci',
    'seksen': 'sekseninci',
    'doksan': 'doksanıncı',
    'yüz': 'yüzüncü',
    'bin': 'bininci',
    'milyon': 'milyonuncu',
    'milyar': 'milyarıncı',
    'trilyon': 'trilyonuncu',
    'katrilyon': 'katrilyonuncu',
}


def digits_to_words(n: int) -> str:
    """Convert a non-negative integer to Turkish cardinal words."""
    if n < 0:
        return 'eksi ' + digits_to_words(-n)
    if n == 0:
        return 'sıfır'
    if n >= 10 ** 18:
        return ' '.join(_DIGIT_WORDS[int(ch)] for ch in str(n))
    parts = []
    for scale, name in _SCALES:
        if n >= scale:
            head, n = divmod(n, scale)
            if not (scale == 1000 and head == 1):
                parts.append(digits_to_words(head))
            parts.append(name)
    if n >= 100:
        hundreds, n = divmod(n, 100)
        if hundreds > 1:
            parts.append(_UNITS[hundreds])
        parts.append('yüz')
    if n >= 10:
        tens, n = divmod(n, 10)
        parts.append(_TENS[tens])
    if n > 0:
        parts.append(_UNITS[n])
    return ' '.join(parts)


def ordinal_to_words(n: int) -> str:
    """Convert a non-negative integer to Turkish ordinal words (e.g. 3 -> 'üçüncü')."""
    words = digits_to_words(n).split()
    words[-1] = _ORDINAL_LAST.get(words[-1], words[-1] + 'ıncı')
    return ' '.join(words)


def _digit_str_to_words(d: str, *, preserve_leading_zeros: bool = False) -> str:
    """Convert a digit string to Turkish words, optionally preserving leading zeros."""
    if not d:
        return ''
    if len(d) > 15:
        return ' '.join(_DIGIT_WORDS[int(ch)] for ch in d)
    if preserve_leading_zeros and len(d) > 1 and d.startswith('0'):
        stripped = d.lstrip('0')
        if not stripped:
            return ' '.join(['sıfır'] * len(d))
        zeros = len(d) - len(stripped)
        return ' '.join(['sıfır'] * zeros + [digits_to_words(int(stripped))])
    return digits_to_words(int(d))


def _decimal_to_words(int_part: str, frac_part: str) -> str:
    """Read a Turkish decimal like 3,14 -> 'üç virgül on dört', 0,05 -> 'sıfır virgül sıfır beş'."""
    left = _digit_str_to_words(int_part)
    if len(frac_part) <= 3:
        right = _digit_str_to_words(frac_part, preserve_leading_zeros=True)
    else:
        right = ' '.join(_DIGIT_WORDS[int(ch)] for ch in frac_part)
    return f'{left} virgül {right}'


# ---------------------------------------------------------------------------
# Turkish phonology, vowel harmony, and suffix re-attachment
# ---------------------------------------------------------------------------
_VOWELS = set('aeıioöuüâîû')
_BACK_VOWELS = set('aıou')
_FRONT_VOWELS = set('eiöüâîû')
_HARD_CONSONANTS = set('fstkçşhp')  # Fıstıkçı Şahap

_FOUR_WAY: Dict[str, str] = {
    'a': 'ı', 'ı': 'ı',
    'e': 'i', 'i': 'i', 'â': 'i', 'î': 'i',
    'o': 'u', 'u': 'u',
    'ö': 'ü', 'ü': 'ü', 'û': 'ü',
}

# Numbers whose final voiceless stop softens before a vowel-initial suffix.
# In Turkish cardinal stems, 'dört' -> 'dörd-' (dörde, dördü, dördün),
# while 'üç', 'kırk', 'beş', 'altmış', 'yetmiş' do NOT soften.
_SOFTEN_STEMS: Dict[str, str] = {
    'dört': 'dörd',
}

# Canonical suffix templates: written lowercase variant -> morphological pattern
# Pattern tokens:
#   A : 2-way vowel harmony (a/e)
#   I : 4-way vowel harmony (ı/i/u/ü)
#   D : consonant hardening (t after fstkçşhp, else d)
#   C : consonant hardening (ç after fstkçşhp, else c)
#   (y), (n), (s), (ş) : buffer consonant inserted only when stem ends in a vowel
#   (I) : 4-way vowel inserted only when stem ends in a consonant (e.g. -(I)ncI)
_SUFFIX_TEMPLATES: Dict[str, str] = {
    # Locative -DA
    'da': 'DA', 'de': 'DA', 'ta': 'DA', 'te': 'DA',
    # Ablative -DAn
    'dan': 'DAn', 'den': 'DAn', 'tan': 'DAn', 'ten': 'DAn',
    # Locative + -ki
    'daki': 'DAki', 'deki': 'DAki', 'taki': 'DAki', 'teki': 'DAki',
    'dakiler': 'DAkilAr', 'dekiler': 'DAkilAr', 'takiler': 'DAkilAr', 'tekiler': 'DAkilAr',
    # Dative -(y)A
    'a': '(y)A', 'e': '(y)A', 'ya': '(y)A', 'ye': '(y)A',
    # Accusative -(y)I
    'ı': '(y)I', 'i': '(y)I', 'u': '(y)I', 'ü': '(y)I',
    'yı': '(y)I', 'yi': '(y)I', 'yu': '(y)I', 'yü': '(y)I',
    # 3sg possessive -(s)I
    'sı': '(s)I', 'si': '(s)I', 'su': '(s)I', 'sü': '(s)I',
    # 3sg possessive + cases
    'sına': '(s)InA', 'sine': '(s)InA', 'suna': '(s)InA', 'süne': '(s)InA',
    'sında': '(s)IndA', 'sinde': '(s)IndA', 'sunda': '(s)IndA', 'sünde': '(s)IndA',
    'sından': '(s)IndAn', 'sinden': '(s)IndAn', 'sundan': '(s)IndAn', 'sünden': '(s)IndAn',
    'sını': '(s)InI', 'sini': '(s)InI', 'sunu': '(s)InI', 'sünü': '(s)InI',
    'sının': '(s)InIn', 'sinin': '(s)InIn', 'sunun': '(s)InIn', 'sünün': '(s)InIn',
    'ına': '(s)InA', 'ine': '(s)InA', 'una': '(s)InA', 'üne': '(s)InA',
    'ında': '(s)IndA', 'inde': '(s)IndA', 'unda': '(s)IndA', 'ünde': '(s)IndA',
    'ından': '(s)IndAn', 'inden': '(s)IndAn', 'undan': '(s)IndAn', 'ünden': '(s)IndAn',
    'ını': '(s)InI', 'ini': '(s)InI', 'unu': '(s)InI', 'ünü': '(s)InI',
    'ının': '(s)InIn', 'inin': '(s)InIn', 'unun': '(s)InIn', 'ünün': '(s)InIn',
    # Genitive -(n)In
    'ın': '(n)In', 'in': '(n)In', 'un': '(n)In', 'ün': '(n)In',
    'nın': '(n)In', 'nin': '(n)In', 'nun': '(n)In', 'nün': '(n)In',
    # Instrumental -(y)lA
    'la': '(y)lA', 'le': '(y)lA', 'yla': '(y)lA', 'yle': '(y)lA',
    # Copula -DIr
    'dır': 'DIr', 'dir': 'DIr', 'dur': 'DIr', 'dür': 'DIr',
    'tır': 'DIr', 'tir': 'DIr', 'tur': 'DIr', 'tür': 'DIr',
    # Derivational -lIk & inflections
    'lık': 'lIk', 'lik': 'lIk', 'luk': 'lIk', 'lük': 'lIk',
    'lığı': 'lIğI', 'liği': 'lIğI', 'luğu': 'lIğI', 'lüğü': 'lIğI',
    'lığa': 'lIğA', 'liğe': 'lIğA', 'luğa': 'lIğA', 'lüğe': 'lIğA',
    'lıkta': 'lIktA', 'likte': 'lIktA', 'lukta': 'lIktA', 'lükte': 'lIktA',
    # Derivational -lI, -sIz
    'lı': 'lI', 'li': 'lI', 'lu': 'lI', 'lü': 'lI',
    'sız': 'sIz', 'siz': 'sIz', 'suz': 'sIz', 'süz': 'sIz',
    # Plural -lAr & inflections
    'lar': 'lAr', 'ler': 'lAr',
    'ları': 'lArI', 'leri': 'lArI',
    'lara': 'lArA', 'lere': 'lArA',
    'larda': 'lArdA', 'lerde': 'lArdA',
    'lardan': 'lArdAn', 'lerden': 'lArdAn',
    'ların': 'lArIn', 'lerin': 'lArIn',
    'larına': 'lArInA', 'lerine': 'lArInA',
    'larında': 'lArIndA', 'lerinde': 'lArIndA',
    'larından': 'lArIndAn', 'lerinden': 'lArIndAn',
    'larını': 'lArInI', 'lerini': 'lArInI',
    # Equative -CA
    'ca': 'CA', 'ce': 'CA', 'ça': 'CA', 'çe': 'CA',
    # Distributive -(ş)Ar
    'ar': '(ş)Ar', 'er': '(ş)Ar', 'şar': '(ş)Ar', 'şer': '(ş)Ar',
    # Ordinal -(I)ncI & inflections
    'ncı': '(I)ncI', 'nci': '(I)ncI', 'ncu': '(I)ncI', 'ncü': '(I)ncI',
    'ıncı': '(I)ncI', 'inci': '(I)ncI', 'uncu': '(I)ncI', 'üncü': '(I)ncI',
    'ncısı': '(I)ncIsI', 'ncisi': '(I)ncIsI', 'ncusu': '(I)ncIsI', 'ncüsü': '(I)ncIsI',
    'ıncısı': '(I)ncIsI', 'incisi': '(I)ncIsI', 'uncusu': '(I)ncIsI', 'üncüsü': '(I)ncIsI',
    # Relative -ki
    'ki': 'ki',
}


def _last_vowel(word: str) -> str:
    w = tr_lower(word)
    for ch in reversed(w):
        if ch in _VOWELS:
            return ch
    return 'e'


def _render_template(template: str, stem_vowel: str, ends_vowel: bool, ends_hard: bool) -> str:
    """Realize a morphological template given the stem's final vowel and coda."""
    out = []
    cur_v = stem_vowel
    i = 0
    while i < len(template):
        if template[i] == '(':
            j = template.index(')', i)
            tok = template[i + 1:j]
            if tok == 'I':
                if not ends_vowel:
                    v = _FOUR_WAY.get(cur_v, 'i')
                    out.append(v)
                    cur_v = v
            else:
                if ends_vowel:
                    out.append(tok)
            i = j + 1
            continue
        ch = template[i]
        if ch == 'A':
            v = 'a' if cur_v in _BACK_VOWELS else 'e'
            out.append(v)
            cur_v = v
        elif ch == 'I':
            v = _FOUR_WAY.get(cur_v, 'i')
            out.append(v)
            cur_v = v
        elif ch == 'D':
            out.append('t' if (i == 0 and ends_hard) else 'd')
        elif ch == 'C':
            out.append('ç' if (i == 0 and ends_hard) else 'c')
        else:
            out.append(ch)
            if ch in _VOWELS:
                cur_v = ch
        i += 1
    return ''.join(out)


def attach_turkish_suffix(stem: str, suffix: str, *, apostrophe: bool = False) -> str:
    """Attach a Turkish suffix to a spoken stem with vowel harmony and consonant mutation.

    Examples:
        attach_turkish_suffix('iki bin yirmi dört', 'te') -> 'iki bin yirmi dörtte'
        attach_turkish_suffix('iki bin yirmi dört', 'de') -> 'iki bin yirmi dörtte'
        attach_turkish_suffix('on beş', 'i') -> 'on beşi'
        attach_turkish_suffix('yüz', 'de') -> 'yüzde'
        attach_turkish_suffix('dört', 'ü') -> 'dördü'
        attach_turkish_suffix('te re te', 'nin', apostrophe=True) -> "te re te'nin"
    """
    if not suffix:
        return stem
    suf_low = tr_lower(suffix)
    words = stem.split()
    if not words:
        return stem + ("'" if apostrophe else '') + suf_low

    last = words[-1]
    last_low = tr_lower(last)
    v = _last_vowel(last_low)
    ends_vowel = bool(last_low) and last_low[-1] in _VOWELS
    ends_hard = bool(last_low) and last_low[-1] in _HARD_CONSONANTS

    if suf_low in _SUFFIX_TEMPLATES:
        realized = _render_template(_SUFFIX_TEMPLATES[suf_low], v, ends_vowel, ends_hard)
    else:
        # Unknown suffix fallback: still enforce consonant hardening on initial d/t and c/ç
        realized = suf_low
        if realized.startswith('d') and ends_hard:
            realized = 't' + realized[1:]
        elif realized.startswith('t') and not ends_hard:
            realized = 'd' + realized[1:]
        elif realized.startswith('c') and ends_hard:
            realized = 'ç' + realized[1:]
        elif realized.startswith('ç') and not ends_hard:
            realized = 'c' + realized[1:]

    if apostrophe:
        return f"{stem}'{realized}"

    # Stem-final consonant softening before vowel-initial suffix (e.g. dört + ü -> dördü)
    if realized and realized[0] in _VOWELS and last_low in _SOFTEN_STEMS:
        words[-1] = _SOFTEN_STEMS[last_low]
        stem = ' '.join(words)
    return stem + realized


# ---------------------------------------------------------------------------
# Dates, times, percentages, currency, units, acronyms
# ---------------------------------------------------------------------------
_MONTHS = (
    'Ocak', 'Şubat', 'Mart', 'Nisan', 'Mayıs', 'Haziran',
    'Temmuz', 'Ağustos', 'Eylül', 'Ekim', 'Kasım', 'Aralık',
)

_CURRENCY_PREFIX: Dict[str, str] = {
    '$': 'dolar',
    '€': 'euro',
    '£': 'sterlin',
    '₺': 'lira',
}

_CURRENCY_SUFFIX: Dict[str, str] = {
    'tl': 'lira',
    '₺': 'lira',
    'usd': 'dolar',
    'eur': 'euro',
    'gbp': 'sterlin',
}

# Measurement units expanded after numbers.
# Keys are matched case-insensitively except single-letter/case-sensitive entries handled explicitly.
_UNITS_MULTI: Dict[str, str] = {
    'mg': 'miligram',
    'kg': 'kilogram',
    'gr': 'gram',
    'km': 'kilometre',
    'cm': 'santimetre',
    'mm': 'milimetre',
    'ml': 'mililitre',
    'lt': 'litre',
    'gb': 'gigabayt',
    'mb': 'megabayt',
    'kb': 'kilobayt',
    'tb': 'terabayt',
    'hz': 'hertz',
    'khz': 'kilohertz',
    'mhz': 'megahertz',
    'ghz': 'gigahertz',
    'ms': 'milisaniye',
    'sn': 'saniye',
    'dk': 'dakika',
    'sa': 'saat',
    'km/s': 'kilometre bölü saat',
    'km/sa': 'kilometre bölü saat',
    'm/s': 'metre bölü saniye',
    'mbps': 'megabit bölü saniye',
    'gbps': 'gigabit bölü saniye',
    'kw': 'kilovat',
    'kwh': 'kilovatsaat',
    'mw': 'megavat',
    'mah': 'miliamper saat',
    'm²': 'metrekare',
    'km²': 'kilometrekare',
    'cm²': 'santimetrekare',
    'm³': 'metreküp',
    '°c': 'santigrat derece',
    '°f': 'fahrenhayt derece',
}

_UNITS_SINGLE_CASE_SENSITIVE: Dict[str, str] = {
    'g': 'gram',
    'm': 'metre',
    'L': 'litre',
    'W': 'vat',
    'V': 'volt',
    'A': 'amper',
}

# Turkish letter names for letter-by-letter acronym pronunciation
_TR_LETTER_NAMES: Dict[str, str] = {
    'a': 'a', 'b': 'be', 'c': 'ce', 'ç': 'çe', 'd': 'de', 'e': 'e',
    'f': 'fe', 'g': 'ge', 'ğ': 'ğe', 'h': 'he', 'ı': 'ı', 'i': 'i',
    'j': 'je', 'k': 'ke', 'l': 'le', 'm': 'me', 'n': 'ne', 'o': 'o',
    'ö': 'ö', 'p': 'pe', 'r': 're', 's': 'se', 'ş': 'şe', 't': 'te',
    'u': 'u', 'ü': 'ü', 'v': 've', 'y': 'ye', 'z': 'ze',
    'q': 'ku', 'w': 've', 'x': 'iks',
}

# Common Turkish & technical acronyms -> canonical spoken form.
# Spelled-out acronyms are expanded to their spoken letter sequence;
# pronounceable acronyms (TÜBİTAK, AFAD, ODTÜ, NATO...) are spoken as words.
ACRONYMS: Dict[str, str] = {
    # Turkish institutions & exams (spelled out)
    'TBMM': 'te be me me',
    'TRT': 'te re te',
    'YKS': 'ye ke se',
    'TYT': 'te ye te',
    'AYT': 'a ye te',
    'YDT': 'ye de te',
    'YDS': 'ye de se',
    'LGS': 'le ge se',
    'DGS': 'de ge se',
    'KPSS': 'ke pe se se',
    'SGK': 'se ge ka',
    'KDV': 'ke de ve',
    'ÖTV': 'ö te ve',
    'ÖSYM': 'ö se ye me',
    'TDK': 'te de ke',
    'TTK': 'te te ke',
    'THY': 'te he ye',
    'TCDD': 'te ce de de',
    'PTT': 'pe te te',
    'TCMB': 'te ce me be',
    'BDDK': 'be de de ke',
    'SPK': 'se pe ke',
    'TFF': 'te fe fe',
    'CHP': 'ce he pe',
    'AKP': 'a ke pe',
    'MHP': 'me he pe',
    'İBB': 'i be be',
    'ABB': 'a be be',
    'İETT': 'i e te te',
    'KYK': 'ke ye ke',
    'TSK': 'te se ke',
    'EGM': 'e ge me',
    'JGK': 'je ge ke',
    'BTK': 'be te ke',
    'KVKK': 'ke ve ke ke',
    'EPDK': 'e pe de ke',
    'YSK': 'ye se ke',
    'HSK': 'he se ke',
    'AYM': 'a ye me',
    'MGM': 'me ge me',
    'SHGM': 'se he ge me',
    'DSİ': 'de se i',
    'TC': 'te ce',
    'T.C.': 'te ce',
    'ABD': 'a be de',
    'AB': 'a be',
    'BM': 'be me',
    'GS': 'ge se',
    'FB': 'fe be',
    'BJK': 'be je ke',
    'TS': 'te se',
    # Pronounceable Turkish & international acronyms
    'TÜBİTAK': 'tübitak',
    'AFAD': 'afad',
    'RTÜK': 'rtük',
    'TÜİK': 'tüik',
    'TOKİ': 'toki',
    'ODTÜ': 'odtü',
    'İTÜ': 'itü',
    'MEB': 'meb',
    'YÖK': 'yök',
    'MİT': 'mit',
    'İSKİ': 'iski',
    'İGDAŞ': 'igdaş',
    'EGO': 'ego',
    'ESHOT': 'eshot',
    'BOTAŞ': 'botaş',
    'TEDAŞ': 'tedaş',
    'TEİAŞ': 'teiaş',
    'İŞKUR': 'işkur',
    'DİSK': 'disk',
    'KESK': 'kesk',
    'OHAL': 'ohal',
    'ALES': 'ales',
    'TUS': 'tus',
    'DUS': 'dus',
    'ASELSAN': 'aselsan',
    'ROKETSAN': 'roketsan',
    'HAVELSAN': 'havelsan',
    'TUSAŞ': 'tusaş',
    'BAYKAR': 'baykar',
    'TÜSİAD': 'tüsiad',
    'MÜSİAD': 'müsiad',
    'TÜRSAB': 'türsab',
    'NATO': 'nato',
    'UNESCO': 'unesco',
    'FIFA': 'fifa',
    'UEFA': 'uefa',
    'OPEC': 'opec',
    'IBAN': 'iban',
    'PIN': 'pin',
    'SIM': 'sim',
    # Common tech / media acronyms (spelled out in Turkish)
    'TV': 'te ve',
    'HD': 'he de',
    'SMS': 'se me se',
    'ATM': 'a te me',
    'PDF': 'pe de fe',
    'USB': 'u se be',
    'URL': 'u re le',
    'API': 'a pe i',
    'CPU': 'ce pe u',
    'GPU': 'ge pe u',
    'GSM': 'ge se me',
    'GPS': 'ge pe se',
    'DNA': 'de ne a',
    'RNA': 're ne a',
    'EKG': 'e ke ge',
    'IMF': 'i me fe',
    'VIP': 'vi ay pi',
    'NBA': 'en bi ey',
    'TTS': 'te te se',
    'ASR': 'a se re',
    'WER': 've e re',
    'CER': 'ce e re',
}

_ORDINAL_CAP_NOUNS = {
    'Dünya', 'Murat', 'Mehmet', 'Selim', 'Mahmut', 'Abdülhamit',
    'Cadde', 'Sokak', 'Bölüm', 'Sınıf', 'Kat', 'Yüzyıl', 'Cumhuriyet',
    'Meclis', 'Ordu', 'Lig', 'Ağır', 'Sulh', 'Asliye', 'İdare',
}

_ROMAN_VALUES: Dict[str, int] = {
    'II': 2, 'III': 3, 'IV': 4, 'V': 5, 'VI': 6, 'VII': 7, 'VIII': 8,
    'IX': 9, 'X': 10, 'XI': 11, 'XII': 12, 'XIII': 13, 'XIV': 14,
    'XV': 15, 'XVI': 16, 'XVII': 17, 'XVIII': 18, 'XIX': 19, 'XX': 20, 'XXI': 21,
}

# Suffix capture pattern (Turkish letters after apostrophe)
_TR_ALPHA = r'a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ'
_SUF_OPT = rf"(?:'([{_TR_ALPHA}]+))?"


def _read_number_token(num_str: str) -> str:
    """Convert a numeric token (thousands-grouped, decimal, or plain integer) to Turkish words."""
    neg = False
    if num_str.startswith('-'):
        neg = True
        num_str = num_str[1:]
    # Strip thousands separators like 1.500 or 1.250.000
    if re.fullmatch(r'\d{1,3}(?:\.\d{3})+(?:,\d+)?', num_str):
        num_str = num_str.replace('.', '')
    if ',' in num_str:
        ip, fp = num_str.split(',', 1)
        words = _decimal_to_words(ip, fp)
    else:
        words = _digit_str_to_words(num_str, preserve_leading_zeros=(len(num_str) > 1 and num_str.startswith('0')))
    return ('eksi ' + words) if neg else words


def _spell_acronym(token: str) -> str:
    return ' '.join(_TR_LETTER_NAMES.get(c, c) for c in tr_lower(token))


# ---------------------------------------------------------------------------
# Precompiled regexes
# ---------------------------------------------------------------------------
_RE_DATE = re.compile(
    rf'(?<![\d{_TR_ALPHA}])(\d{{1,2}})([./-])(\d{{1,2}})\2(\d{{4}}){_SUF_OPT}(?![\d{_TR_ALPHA}])'
)
_RE_TIME = re.compile(
    rf'(?<![\d{_TR_ALPHA}])([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?{_SUF_OPT}(?![\d{_TR_ALPHA}])'
)
_NUM_CORE = r'(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?'
_RE_PCT_PREFIX = re.compile(rf'%\s*({_NUM_CORE}){_SUF_OPT}(?![\d{_TR_ALPHA}])')
_RE_PCT_SUFFIX = re.compile(rf'(?<![\d{_TR_ALPHA}])({_NUM_CORE})\s*%{_SUF_OPT}(?![\d{_TR_ALPHA}])')

_RE_CURR_PREFIX = re.compile(rf'([$€£₺])\s*({_NUM_CORE}){_SUF_OPT}(?![\d{_TR_ALPHA}])')
_RE_CURR_SUFFIX = re.compile(
    rf'(?<![\d{_TR_ALPHA}])(-?{_NUM_CORE})\s*(TL|USD|EUR|GBP|₺){_SUF_OPT}(?![\d{_TR_ALPHA}])',
    re.IGNORECASE,
)

# Multi-char units sorted longest first so km/sa matches before km, kWh before kW, etc.
_MULTI_UNIT_PAT = '|'.join(
    re.escape(k) for k in sorted(_UNITS_MULTI.keys(), key=len, reverse=True)
)
_RE_NUM_MULTI_UNIT = re.compile(
    rf'(?<![\d{_TR_ALPHA}])(-?{_NUM_CORE})\s*({_MULTI_UNIT_PAT}){_SUF_OPT}(?![{_TR_ALPHA}\d/²³])',
    re.IGNORECASE,
)
_SINGLE_UNIT_PAT = '|'.join(re.escape(k) for k in _UNITS_SINGLE_CASE_SENSITIVE)
_RE_NUM_SINGLE_UNIT = re.compile(
    rf'(?<![\d{_TR_ALPHA}])(-?{_NUM_CORE})\s+({_SINGLE_UNIT_PAT}){_SUF_OPT}(?![{_TR_ALPHA}\d/²³])'
)

# Known acronyms sorted longest first
_ACRONYM_PAT = '|'.join(re.escape(k) for k in sorted(ACRONYMS.keys(), key=len, reverse=True))
_RE_KNOWN_ACRONYM = re.compile(
    rf'(?<![{_TR_ALPHA}\d])({_ACRONYM_PAT}){_SUF_OPT}(?![{_TR_ALPHA}\d])'
)
# Unknown 2-5 uppercase consonant-only abbreviations (no Turkish vowels)
_UPPER_CONSONANTS = 'BCÇDFGĞHJKLMNPRSŞTVYZQWX'
_RE_CONSONANT_ACRONYM = re.compile(
    rf'(?<![{_TR_ALPHA}\d])([{_UPPER_CONSONANTS}]{{2,5}}){_SUF_OPT}(?![{_TR_ALPHA}\d])'
)

_RE_ROMAN_ORD = re.compile(
    rf'(?<![{_TR_ALPHA}\d])({"|".join(sorted(_ROMAN_VALUES, key=len, reverse=True))})\.(?=\s+[{_TR_ALPHA}])'
)

_RE_ORD_WITH_SUF = re.compile(rf'(?<![\d{_TR_ALPHA}])(\d{{1,9}})\.\'([{_TR_ALPHA}]+)(?![\d{_TR_ALPHA}])')
_RE_ORD_SPACE = re.compile(rf'(?<![\d{_TR_ALPHA}])(\d{{1,9}})\.(?=\s+([{_TR_ALPHA}]+))')

_RE_FRACTION = re.compile(rf'(?<![\d{_TR_ALPHA}])(\d{{1,6}})/(\d{{1,6}}){_SUF_OPT}(?![\d{_TR_ALPHA}])')
_RE_RANGE = re.compile(rf'(?<![\d{_TR_ALPHA}])(\d{{1,9}})-(\d{{1,9}}){_SUF_OPT}(?![\d{_TR_ALPHA}])')
_RE_THOUSANDS = re.compile(rf'(?<![\d{_TR_ALPHA}])(-?\d{{1,3}}(?:\.\d{{3}})+)(?:,(\d+))?{_SUF_OPT}(?![\d{_TR_ALPHA}])')
_RE_DECIMAL = re.compile(rf'(?<![\d{_TR_ALPHA}])(-?\d+),(\d+){_SUF_OPT}(?![\d{_TR_ALPHA}])')
_RE_NUMBER = re.compile(rf'(?<![\d{_TR_ALPHA}])(-?\d+){_SUF_OPT}(?![\d{_TR_ALPHA}])')


def _replace_date(m: re.Match) -> str:
    day, month, year, suf = int(m.group(1)), int(m.group(3)), int(m.group(4)), m.group(5)
    if not (1 <= day <= 31 and 1 <= month <= 12 and 1000 <= year <= 2999):
        return m.group(0)
    spoken = f'{digits_to_words(day)} {_MONTHS[month - 1]} {digits_to_words(year)}'
    return attach_turkish_suffix(spoken, suf) if suf else spoken


def _replace_time(m: re.Match) -> str:
    hh, mm, ss, suf = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
    if ss is not None:
        h_w = 'sıfır sıfır' if hh == 0 else digits_to_words(hh)
        m_w = _digit_str_to_words(m.group(2), preserve_leading_zeros=True) if mm < 10 else digits_to_words(mm)
        s_w = _digit_str_to_words(ss, preserve_leading_zeros=True) if int(ss) < 10 else digits_to_words(int(ss))
        spoken = f'{h_w} {m_w} {s_w}'
    elif mm == 0:
        spoken = 'sıfır sıfır' if hh == 0 else digits_to_words(hh)
    else:
        h_w = 'sıfır sıfır' if hh == 0 else digits_to_words(hh)
        m_w = f'sıfır {digits_to_words(mm)}' if mm < 10 else digits_to_words(mm)
        spoken = f'{h_w} {m_w}'
    return attach_turkish_suffix(spoken, suf) if suf else spoken


def _replace_pct(m: re.Match) -> str:
    num_s, suf = m.group(1), m.group(2)
    spoken = f'yüzde {_read_number_token(num_s)}'
    return attach_turkish_suffix(spoken, suf) if suf else spoken


def _replace_curr_prefix(m: re.Match) -> str:
    sym, num_s, suf = m.group(1), m.group(2), m.group(3)
    unit = _CURRENCY_PREFIX[sym]
    spoken = f'{_read_number_token(num_s)} {unit}'
    return attach_turkish_suffix(spoken, suf) if suf else spoken


def _replace_curr_suffix(m: re.Match) -> str:
    num_s, sym, suf = m.group(1), m.group(2), m.group(3)
    unit = _CURRENCY_SUFFIX[tr_lower(sym)]
    spoken = f'{_read_number_token(num_s)} {unit}'
    return attach_turkish_suffix(spoken, suf) if suf else spoken


def _replace_multi_unit(m: re.Match) -> str:
    num_s, unit_raw, suf = m.group(1), m.group(2), m.group(3)
    unit_spoken = _UNITS_MULTI[tr_lower(unit_raw)]
    spoken = f'{_read_number_token(num_s)} {unit_spoken}'
    return attach_turkish_suffix(spoken, suf) if suf else spoken


def _replace_single_unit(m: re.Match) -> str:
    num_s, unit_raw, suf = m.group(1), m.group(2), m.group(3)
    unit_spoken = _UNITS_SINGLE_CASE_SENSITIVE[unit_raw]
    spoken = f'{_read_number_token(num_s)} {unit_spoken}'
    return attach_turkish_suffix(spoken, suf) if suf else spoken


def _replace_known_acronym(m: re.Match) -> str:
    acr, suf = m.group(1), m.group(2)
    spoken = ACRONYMS[acr]
    if suf:
        return attach_turkish_suffix(spoken, suf, apostrophe=True)
    return spoken


def _replace_consonant_acronym(m: re.Match) -> str:
    acr, suf = m.group(1), m.group(2)
    spoken = _spell_acronym(acr)
    if suf:
        return attach_turkish_suffix(spoken, suf, apostrophe=True)
    return spoken


def _replace_ord_with_suf(m: re.Match) -> str:
    n, suf = int(m.group(1)), m.group(2)
    ord_w = ordinal_to_words(n)
    suf_low = tr_lower(suf)
    # Strip redundant ordinal ending if written like 3.'üncü or 2.'nci
    if suf_low in ('ncı', 'nci', 'ncu', 'ncü', 'ıncı', 'inci', 'uncu', 'üncü'):
        return ord_w
    for pref in ('ncı', 'nci', 'ncu', 'ncü', 'ıncı', 'inci', 'uncu', 'üncü'):
        if suf_low.startswith(pref) and len(suf_low) > len(pref):
            suf = suf[len(pref):]
            break
    return attach_turkish_suffix(ord_w, suf)


def _replace_ord_space(m: re.Match) -> str:
    n_str, next_word = m.group(1), m.group(2)
    first_ch = next_word[0]
    is_lower_next = first_ch == tr_lower(first_ch) and first_ch != tr_upper(first_ch)
    if is_lower_next or next_word in _ORDINAL_CAP_NOUNS:
        return ordinal_to_words(int(n_str))
    # Sentence-ending cardinal before a new capitalized sentence (e.g. "Numaram 3. Tamam.")
    return digits_to_words(int(n_str)) + '.'


def _replace_fraction(m: re.Match) -> str:
    a, b, suf = int(m.group(1)), int(m.group(2)), m.group(3)
    spoken = f'{digits_to_words(a)} bölü {digits_to_words(b)}'
    return attach_turkish_suffix(spoken, suf) if suf else spoken


def _replace_range(m: re.Match) -> str:
    a, b, suf = int(m.group(1)), int(m.group(2)), m.group(3)
    spoken = f'{digits_to_words(a)} {digits_to_words(b)}'
    return attach_turkish_suffix(spoken, suf) if suf else spoken


def _replace_thousands(m: re.Match) -> str:
    int_s = m.group(1).replace('.', '')
    frac_s = m.group(2)
    suf = m.group(3)
    if frac_s is not None:
        neg = int_s.startswith('-')
        spoken = ('eksi ' if neg else '') + _decimal_to_words(int_s.lstrip('-'), frac_s)
    else:
        spoken = _read_number_token(int_s)
    return attach_turkish_suffix(spoken, suf) if suf else spoken


def _replace_decimal(m: re.Match) -> str:
    ip, fp, suf = m.group(1), m.group(2), m.group(3)
    neg = ip.startswith('-')
    spoken = ('eksi ' if neg else '') + _decimal_to_words(ip.lstrip('-'), fp)
    return attach_turkish_suffix(spoken, suf) if suf else spoken


def _replace_number(m: re.Match) -> str:
    raw, suf = m.group(1), m.group(2)
    # Guard negative sign attached to a preceding word (handled by lookbehind, but be extra safe)
    spoken = _read_number_token(raw)
    return attach_turkish_suffix(spoken, suf) if suf else spoken


def normalize_turkish(text: str, preserve_punct: bool = True, *, lowercase: bool = False) -> str:
    """Normalize Turkish text into clean, deterministic spoken form for TTS.

    Args:
        text: Input Turkish text (may contain numbers, dates, times, currency, units, acronyms).
        preserve_punct: If True, keep prosodic punctuation (.,?!:;-...). If False, strip punctuation.
        lowercase: If True, apply Turkish-aware lowercasing (İ->i, I->ı) to the result.

    Returns:
        Normalized Turkish string ready for TTS tokenization.
    """
    if not text:
        return ''

    # 1. Unicode NFC + curly quote / whitespace normalization
    s = unicodedata.normalize('NFC', text)
    s = s.replace('I' + _COMBINING_DOT_ABOVE, 'İ')
    s = s.replace('\u00a0', ' ').replace('\u200b', '')
    s = s.translate(str.maketrans({
        '’': "'", '‘': "'", 'ʼ': "'", '`': "'",
        '“': '"', '”': '"',
    }))

    # 2. Structured numeric expressions (most specific first)
    s = _RE_DATE.sub(_replace_date, s)
    s = _RE_TIME.sub(_replace_time, s)
    s = _RE_PCT_PREFIX.sub(_replace_pct, s)
    s = _RE_PCT_SUFFIX.sub(_replace_pct, s)
    s = _RE_CURR_PREFIX.sub(_replace_curr_prefix, s)
    s = _RE_CURR_SUFFIX.sub(_replace_curr_suffix, s)
    s = _RE_NUM_MULTI_UNIT.sub(_replace_multi_unit, s)
    s = _RE_NUM_SINGLE_UNIT.sub(_replace_single_unit, s)

    # 3. Acronyms (known Turkish/tech acronyms, then unknown vowelless abbreviations)
    s = _RE_KNOWN_ACRONYM.sub(_replace_known_acronym, s)
    s = _RE_CONSONANT_ACRONYM.sub(_replace_consonant_acronym, s)

    # 4. Roman & Arabic ordinals
    s = _RE_ROMAN_ORD.sub(lambda m: ordinal_to_words(_ROMAN_VALUES[m.group(1)]), s)
    s = _RE_ORD_WITH_SUF.sub(_replace_ord_with_suf, s)
    s = _RE_ORD_SPACE.sub(_replace_ord_space, s)

    # 5. Fractions, ranges, thousands-grouped numbers, decimals, cardinals + suffixes
    s = _RE_FRACTION.sub(_replace_fraction, s)
    s = _RE_RANGE.sub(_replace_range, s)
    s = _RE_THOUSANDS.sub(_replace_thousands, s)
    s = _RE_DECIMAL.sub(_replace_decimal, s)
    s = _RE_NUMBER.sub(_replace_number, s)

    # 6. Punctuation handling
    if preserve_punct:
        # Normalize ellipses & spaces before punctuation
        s = re.sub(r'\s+([.,?!;:])', r'\1', s)
        s = re.sub(r'\s+', ' ', s).strip()
    else:
        s = re.sub(r"[^\w\s']", ' ', s)
        s = re.sub(r"(?:^|\s)'+|'+(?:\s|$)", ' ', s)
        s = re.sub(r'\s+', ' ', s).strip()

    if lowercase:
        s = tr_lower(s)
    return s
