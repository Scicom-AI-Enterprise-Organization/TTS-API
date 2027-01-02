"""
LLM-based text normalizer: sends text to any OpenAI-compatible /chat/completions
endpoint (OPENAI_BASE_URL) with the few-shot prompt in app/prompt.py, constrained
to `{"normalized": "..."}` via `response_format` json_schema so the reply is always
just the normalized text, ready to feed the TTS LM.

This module must stay importable without the GPU stack (torch/NeuCodec) so its
unit tests run anywhere; only aiohttp + app.env + app.prompt are allowed here.
"""

import asyncio
import calendar
import json
import os
import re
import logging
from collections import Counter
from enum import Enum

import aiohttp

from app.dictation import code_changed
from app.env import OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL_NAME, OPENAI_TIMEOUT
from app.prompt import (SYSTEM_PROMPT, EXAMPLES, JSON_SCHEMA, CALLER_PROMPT_HEADER, CLOCK_HINT_HEADER,
                        NUMBER_LANGUAGE_HINT, POSTCODE_HINT, POSTCODE_HINT_TAIL, UNIT_HINT)
from app.spoken_normalizer.core import _ADDRESS
from app.spoken_normalizer.lang import _GENERATED, latin_scores, local_lang
from app.spoken_normalizer.numbers import digits as spoken_digits, en_cardinal, ms_cardinal, zh_cardinal


class NormalizerMode(str, Enum):
    rule = 'rule'        # legacy malaya-derived pipeline (app/normalizer)
    llm = 'llm'          # OpenAI-compatible LLM with the prompt in app/prompt.py
    spoken = 'spoken'    # rule-based replica of the LLM (app/spoken_normalizer), no network


class LLMNormalizerError(Exception):
    """LLM endpoint unreachable, non-200, or returned an unusable reply."""


_CODE_FENCE = re.compile(r'^```(?:json)?\s*(.*?)\s*```$', re.DOTALL)


# How each clock time is read, worked out here and handed to the LLM with the text
# (CLOCK_HINT_HEADER), so a time is read the same way every time. The rule and examples alone
# left the LLM inconsistent on 6 of 61 time sentences over 20 runs (2026-11-16): "at 8:00" ->
# "eight p m" 20/20, "14:05" -> "dua empat lima minit" 1/20. The reading (the user's): a
# written time is 24-hour unless am/pm or a period word is written, said on the 12-hour clock
# with its period; Malay "pukul" + hour + minutes "minit" + period, English hour + minutes +
# a m / p m, Chinese period + hour 点 + minutes 分. A whole hour is the hour alone.
_MS_PERIODS = r'pagi|petang|malam|tengah\s?hari|tengahari|tengah\s+malam'
_ZH_PERIODS = '凌晨|早上|上午|中午|下午|晚上|傍晚'
_CLOCK = re.compile(
    r'(?P<cue>(?<![A-Za-z])(?:pukul|jam|pkl)\s+)?'
    rf'(?P<pre>(?<![A-Za-z])(?:{_MS_PERIODS})\s+|{_ZH_PERIODS})?'
    r'(?<![\d:.,/])(?P<h>\d{1,2})(?:(?P<sep>[:.])(?P<m>[0-5]\d))?(?![\d])(?![.:]\d)'
    r'(?:\s?(?P<ap>[AaPp](?:\.\s?[Mm]\.|\s?[Mm]))(?![A-Za-z])'
    rf'|\s?(?P<post>{_MS_PERIODS})(?![A-Za-z]))?', re.IGNORECASE)
_EN_PERIOD_AFTER = re.compile(r'\s?(?:noon|midnight|in\s+the\s+(?:morning|afternoon|evening)|at\s+night)(?![A-Za-z])',
                              re.IGNORECASE)
_EN_CUE_BEFORE = re.compile(r'(?<![A-Za-z])(?:at|by|from|until|till|to|before|after|around|since)\s*$', re.IGNORECASE)
_MS_CUE_BEFORE = re.compile(r'(?<![A-Za-z])(?:pada|sebelum|selepas|dari|hingga|sehingga|sampai|antara|dan)\s*$',
                            re.IGNORECASE)


def _ms_period(h24):
    if h24 == 0:
        return 'tengah malam'
    if h24 < 12:
        return 'pagi'
    if h24 == 12:
        return 'tengah hari'
    return 'petang' if h24 <= 18 else 'malam'


def _zh_period(h24):
    if h24 < 6:
        return '凌晨'
    if h24 < 12:
        return '上午'
    if h24 == 12:
        return '中午'
    return '下午' if h24 < 18 else '晚上'


def _clock_lang(text, m):
    if _HAN_CHAR.search(text):
        return 'zh'
    if m.group('cue') or (m.group('pre') and not re.match(_ZH_PERIODS, m.group('pre'))) or m.group('post'):
        return 'ms'
    before = text[:m.start()]
    if _EN_CUE_BEFORE.search(before):
        return 'en'
    if _MS_CUE_BEFORE.search(before):
        return 'ms'
    ms, en = latin_scores(text)
    if ms == en:            # no marker word either way: "bas pertama 7:05"
        return _lexicon_lang(text)
    return 'ms' if ms > en else 'en'


# When the marker words tie, the dictionaries bundled with the legacy normalizer decide: a word
# only in the Malay ones (DBP, Kamus Dewan, malay_words) votes Malay, a word only in the English
# one votes English. Marker words alone sent "bas pertama 7:05" to English (neither word is a
# marker), read "seven zero five a m" 10 of 10.
_LEXICONS = None


def _lexicon_lang(text):
    global _LEXICONS
    if _LEXICONS is None:
        data = os.path.join(os.path.dirname(__file__), 'normalizer', 'data')

        def words(*names):
            out = set()
            for n in names:
                try:
                    with open(os.path.join(data, f'{n}.json')) as f:
                        out.update(w.lower() for w in json.load(f))
                except (OSError, ValueError):
                    pass
            return out

        _LEXICONS = (words('malay_words', 'dbp_words', 'kamus_dewan_words'), words('english_words'))
    ms_words, en_words = _LEXICONS
    ms = en = 0
    for tok in re.findall(r'[a-z]{2,}', text.lower()):
        ms += tok in ms_words and tok not in en_words
        en += tok in en_words and tok not in ms_words
    return 'ms' if ms > en else 'en'


def clock_readings(text):
    """[(written, spoken)] for every clock time in `text`, in order. Empty for Tamil text."""
    return [(m.group(0).strip(), spoken) for m, spoken in _clock_times(text)]


def _clock_times(text):
    """[(match, spoken)] for every clock time in `text`, in order."""
    if not text or re.search('[஀-௿]', text):
        return []
    out = []
    for m in _CLOCK.finditer(text):
        h, sep, mm, ap = int(m.group('h')), m.group('sep'), m.group('m'), m.group('ap')
        pre, post, cue = m.group('pre'), m.group('post'), m.group('cue')
        if sep == ':':
            ok = True
        elif sep == '.':                    # 8.00 only beside a time word: RM8.00, 37.50 are not times
            ok = bool(ap or pre or post or cue)
        else:                               # a bare hour only with am/pm: 9am
            ok = bool(ap)
        if not ok or h > 24 or (ap and not 1 <= h <= 12):
            continue
        h24 = (h % 12) + (12 if ap and ap[0] in 'Pp' else 0) if ap else h % 24
        h12 = h24 % 12 or 12
        minutes = mm if mm and mm != '00' else None
        lang = _clock_lang(text, m)
        after = text[m.end():]
        if lang == 'zh':
            period = pre if pre and re.match(_ZH_PERIODS, pre) else _zh_period(h24)
            hour = '零' if h24 == 0 else ('两' if h12 == 2 else zh_cardinal(h12))
            spoken = f'{period}{hour}点'
            if minutes:
                spoken += ('零' if minutes[0] == '0' else '') + zh_cardinal(int(minutes)) + '分'
        elif lang == 'ms':
            words = [cue.strip() if cue else 'pukul']
            if pre:
                words.append(' '.join(pre.split()))
            words.append(ms_cardinal(h12))
            if minutes:
                words += [ms_cardinal(int(minutes)), 'minit']
            if post:
                words.append(' '.join(post.split()))
            elif not pre:
                words.append(_ms_period(h24))
            spoken = ' '.join(words)
        else:
            words = [en_cardinal(h12)]
            if minutes:
                words.append(('zero ' if minutes[0] == '0' else '') + en_cardinal(int(minutes)))
            if ap or not _EN_PERIOD_AFTER.match(after):
                period = 'a m' if h24 < 12 else 'p m'
                words.append(period.upper() if ap and ap[0].isupper() and ap[-1].isupper() else period)
            spoken = ' '.join(words)
        out.append((m, spoken))
    return out


def clock_hint(text):
    """The CLOCK_HINT_HEADER block for `text`, or None when it has no clock time."""
    readings = clock_readings(text)
    if not readings:
        return None
    return CLOCK_HINT_HEADER + '\n' + '\n'.join(f'{w} -> {s}' for w, s in readings)


# The language a number is read in. A short Malay reply had its amount read in English:
# "Okay, 100 ringgit, betul?" -> "Okay, one hundred ringgit, betul?" 10 of 10, "100 ringgit,
# boleh?" 6 of 10 (gemma-4-31b, 2026-11-24). "ringgit" belongs to both languages, and the one
# Malay word sits at the far end. The marker words the spoken normalizer uses decide it here:
# the sentence's (more Malay than English; a tie such as "Total 100 ringgit." takes the
# call's earlier turns, context_language, and without them is left to the LLM), then each number's nearest neighbours (lang.local_lang). When every number is
# Malay, the LLM is told (NUMBER_LANGUAGE_HINT) and a reply with English number words is
# rejected. "ok" and
# "okey" are Malay markers there but say nothing here ("RM100, ok?"), and a clock time keeps
# the reading clock_hint gave it, even an English one ("call balik at 3pm").
_DIGIT_RUN = re.compile(r'\d+(?:[.,:]\d+)*')
_SHARED_WORD = re.compile(r'(?i)(?<![A-Za-z])(?:ok|okey|okay)(?![A-Za-z])')
_EN_NUMBER_WORD = re.compile(
    r'(?i)(?<![a-z])(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|'
    r'(?:thir|four|fif|six|seven|eigh|nine)teen|(?:twen|thir|for|fif|six|seven|eigh|nine)ty|'
    r'hundred|thousand|million|billion)(?![a-z])')


def _marker_scores(text):
    """latin_scores(text) without the words that say nothing about the language here: "ok"
    and the number words a normalizer writes (a stored turn is normalized text, and its
    "twenty one" is a misreading, not English)."""
    words = re.findall(r"[A-Za-z][A-Za-z']*", _SHARED_WORD.sub(' ', text or ''))
    return latin_scores(' '.join(w for w in words if w.lower() not in _GENERATED))


def context_language(context):
    """The conversation's language from `context` (the call's earlier turns, oldest first):
    the newest turn whose marker words lean one way decides. None when none does."""
    for turn in reversed(list(context or ())):
        ms, en = _marker_scores(turn)
        if ms != en:
            return 'ms' if ms > en else 'en'
    return None


def sentence_language(text, context=()):
    """'ms' or 'en' by `text`'s own marker words; a text that cannot tell (an address, a
    bare amount) takes the conversation's (context_language). None when neither can."""
    ms, en = latin_scores(_SHARED_WORD.sub(lambda m: ' ' * len(m.group(0)), text or ''))
    if ms != en:
        return 'ms' if ms > en else 'en'
    return context_language(context)


# The voice slides from "month" towards "moon" when the bill tab's name stands in a Malay reply
# (a caller's test heard "Munthly bill", 2026-12-22). The live voice, "Pada tab Monthly Bill, tekan
# View Bill ...", first vowel nearer to "moon" than to "month": 24 of 60 takes as written, 0 of 60
# in quotes, no added pause. Only this name: quotes make a plain "yuran monthly" worse (1 -> 10 of 40).
_MONTHLY_BILL = re.compile(r"""(?<![\w"'“‘-])(?:Monthly Bill|MONTHLY BILL)(?![\w"'”’-])""")


def quoted_monthly_bill(text, context=()):
    """`Monthly Bill`, the name on the screen, in quotes when the reply is Malay (sentence_language)."""
    if not text or 'monthly bill' not in text.lower() or sentence_language(text, context) != 'ms':
        return text
    return _MONTHLY_BILL.sub('"Monthly Bill"', text)


_CALL_LANGUAGE = re.compile(r'(?i)(?<![a-z])call in (english|malay|mandarin|chinese)(?![a-z])')


def prompt_language(prompt):
    """'en', 'ms' or 'zh' when a caller `prompt` says which language the call is in ("This is a
    phone call in Malay with ..."), else None. A voice agent sends such a prompt with every
    request, so it must not switch the rules below off as a prompt about one text does."""
    m = _CALL_LANGUAGE.search(prompt or '')
    return m and {'english': 'en', 'malay': 'ms'}.get(m.group(1).lower(), 'zh')


def fallback_language(text, context=(), call=None):
    """The language to hand the spoken normalizer when the LLM fails: the conversation's
    (context_language) for a Latin-script text whose own words cannot tell, else None (it
    detects the language itself). `call`: prompt_language(), which decides when given."""
    if not text or _HAN_CHAR.search(text) or re.search('[஀-௿]', text):
        return None
    if call:
        return call
    if sentence_language(text):
        return None
    return context_language(context)


def number_language(text, context=()):
    """'ms' when `text` is Latin script and every number in it is read in Malay, else None.

    `context`: the texts of the call's earlier turns (the interleave history). An agent
    sends a reply sentence by sentence, so a read-back address comes alone:
    "21 Kondok Abu, Jalan Uptown, 60000 Kuala Lumpur." has no marker word of either
    language, and the LLM read it in English 10 of 10 in a Malay call (prod, 2026-11-24);
    the question after it ("Betul ke alamat ini?") was the next request. Such a text takes
    its language from the turns before it."""
    if not text or not re.search(r'\d', text) or _HAN_CHAR.search(text) or re.search('[஀-௿]', text):
        return None
    if sentence_language(text, context) != 'ms':
        return None
    text = _SHARED_WORD.sub(lambda m: ' ' * len(m.group(0)), text)       # same offsets
    clocks = [m.span() for m, _ in _clock_times(text)]
    numbers = [m for m in _DIGIT_RUN.finditer(text)
               if not any(a <= m.start() < b for a, b in clocks)]
    if not numbers or any(local_lang(text, m.start(), m.end(), 'ms') != 'ms' for m in numbers):
        return None
    return 'ms'


# Postcodes. Five digits before a place name, in a text with an address word (the spoken
# normalizer's own test), are a postcode and read digit by digit. The LLM knows that, but a
# round one in Malay looks like an amount: "60000 Kuala Lumpur" -> "enam puluh ribu" in 5 of
# 10 hinted replies (gemma-4-31b, 2026-11-25; "47300", "53100" 10 of 10 digits). As with
# clock times, the reading is worked out here, handed to the LLM (POSTCODE_HINT), and a
# reply that does not keep it is rejected. Only when the language is known (the text's own
# words or the call's): alone, "Lot 7, Kampung Baru, 20000 Kuala Terengganu" is read in
# Malay by the LLM, and an English reading handed to it would only get that rejected.
_POSTCODE = re.compile(r'(?<![A-Za-z0-9_.,])(\d{5})(?![A-Za-z0-9_])(?![.,]\d)(?=,?\s+[A-Z][a-z])')
_MONEY_BEFORE = re.compile(r'(?i)(?:rm|myr|usd|sgd|\$)\s*$')


def postcode_readings(text, context=()):
    """[(written, spoken)] for every postcode in `text`, read digit by digit in the language
    of its neighbours (the sentence's, or the conversation's when the sentence cannot tell).
    Empty for Chinese and Tamil text, for text without an address word, and when neither
    the text nor the call tells the language."""
    if not text or _HAN_CHAR.search(text) or re.search('[஀-௿]', text) or not _ADDRESS.search(text):
        return []
    base = sentence_language(text, context)
    if base is None:
        return []
    return [(m.group(1), spoken_digits(m.group(1), local_lang(text, m.start(), m.end(), base)))
            for m in _POSTCODE.finditer(text) if not _MONEY_BEFORE.search(text[:m.start()])]


def postcode_hint(text, context=()):
    """The POSTCODE_HINT line for `text`, or None when it has no postcode."""
    readings = postcode_readings(text, context)
    if not readings:
        return None
    return ' '.join([*(POSTCODE_HINT.format(written=w, spoken=s) for w, s in readings), POSTCODE_HINT_TAIL])


# House and unit numbers ("17-1, Jalan 9/23E"): the dash is said, "seventeen dash one". Read
# as the language of the text (or the call); when neither tells, the reading in English and
# in Malay are both handed over and either may come back. Unlike the postcode hint this one
# goes in with a caller prompt too: the voice agent's own prompt ("15-03 is fifteen oh
# three") is what turned 17-1 into "seventeen zero one".
_UNIT_NAMES = {'en': 'English', 'ms': 'Malay'}
# 1 to 3 digit groups, two or three of them, an optional block letter in front ("A-17-1"),
# followed by a capitalised word (the street: "17-1, Jalan") or after a unit word ("Unit
# 15-03"), so "3-5 days ... Jalan Tun Razak" stays a range.
_UNIT_NO = re.compile(r'(?<![A-Za-z0-9_./-])(?:[A-Za-z]{1,2}-)?(\d{1,3}(?:-\d{1,3}){1,2})(?![A-Za-z0-9_/-])(?![.,]\d)')
_UNIT_AFTER = re.compile(r',?\s+[A-Z]')
_UNIT_BEFORE = re.compile(r'(?i)(?<![A-Za-z])(?:no|nombor|number|unit|lot|blok|block|rumah|house|alamat|address)\.?\s*:?\s*$')


def _unit_reading(written, lang):
    """'17-1', 'en' -> 'seventeen dash one'; a group with a leading zero digit by digit."""
    return ' dash '.join(spoken_digits(g, lang) if len(g) > 1 and g[0] == '0'
                         else (en_cardinal if lang == 'en' else ms_cardinal)(int(g))
                         for g in written.split('-'))


def unit_readings(text, context=()):
    """[(written, [spoken, ...])] for every dashed house or unit number in an address in
    `text`: one reading in the text's language, or the English and the Malay one when the
    language is unknown. Empty for Chinese and Tamil text and without an address word."""
    if not text or _HAN_CHAR.search(text) or re.search('[஀-௿]', text):
        return []
    base = sentence_language(text, context)
    langs = [base] if base in _UNIT_NAMES else list(_UNIT_NAMES)
    if not _ADDRESS.search(text):
        return []
    return [(m.group(1), [_unit_reading(m.group(1), lg) for lg in langs]) for m in _UNIT_NO.finditer(text)
            if _UNIT_AFTER.match(text, m.end()) or _UNIT_BEFORE.search(text[:m.start()])]


def unit_hint(text, context=()):
    """The UNIT_HINT lines for `text`, or None when it has no dashed unit number."""
    readings = unit_readings(text, context)
    if not readings:
        return None
    lines = []
    for written, spoken in readings:
        if len(spoken) == 1:
            said = f'"{spoken[0]}"'
        else:
            said = ' or '.join(f'"{s}" in {_UNIT_NAMES[lg]}' for s, lg in zip(spoken, _UNIT_NAMES))
        lines.append(UNIT_HINT.format(written=written, spoken=said))
    return ' '.join(lines)


def _english_numbers_added(text, normalized):
    """The reply has an English number word the text did not already have."""
    def count(s):
        return Counter(w.lower() for w in _EN_NUMBER_WORD.findall(s))
    return bool(count(normalized) - count(text))


def build_messages(text, prompt=None, context=()):
    """`prompt` is the caller's extra context (the request's `prompt` field), put both at
    the end of the system prompt and in brackets above the text (why both: app/prompt.py);
    blank or None leaves the messages exactly as without it. A clock time in `text` adds its
    reading (clock_hint) the same two ways, and so does NUMBER_LANGUAGE_HINT when every number
    is read in Malay (number_language; not with a caller prompt, which decides that itself),
    and a postcode's digit-by-digit reading (postcode_hint; not with a caller prompt either),
    and a house or unit number's dash (unit_hint; with a caller prompt too).
    `context` is the call's earlier turns, for a text whose words cannot tell its language.
    Other text gets the messages unchanged."""
    prompt = (prompt or '').strip()
    hint = clock_hint(text)
    post = postcode_hint(text, context) if not prompt else None
    unit = unit_hint(text, context)
    lang_hint = NUMBER_LANGUAGE_HINT if not prompt and number_language(text, context) == 'ms' else None
    extra = [x for x in (prompt, hint, post, unit, lang_hint) if x]
    system = SYSTEM_PROMPT
    if prompt:
        system = f'{system}\n\n{CALLER_PROMPT_HEADER}\n{prompt}'
    if hint:
        system = f'{system}\n\n{hint}'
    if post:
        system = f'{system}\n\n{post}'
    if unit:
        system = f'{system}\n\n{unit}'
    if lang_hint:
        system = f'{system}\n\n{lang_hint}'
    messages = [{'role': 'system', 'content': system}]
    for before, after in EXAMPLES:
        messages.append({'role': 'user', 'content': before})
        messages.append({
            'role': 'assistant',
            'content': json.dumps({'normalized': after}, ensure_ascii=False),
        })
    user = text
    if extra:
        user = '\n'.join(f'[{x}]' for x in extra) + '\n' + text
    messages.append({'role': 'user', 'content': user})
    return messages


def parse_normalized(content):
    """Extract the normalized text from a model reply. Guided decoding guarantees
    clean JSON, but stay defensive for backends that ignore response_format:
    unwrap code fences, accept a bare JSON string, else use the raw text."""
    content = (content or '').strip()
    fenced = _CODE_FENCE.match(content)
    if fenced:
        content = fenced.group(1).strip()
    try:
        out = json.loads(content)
    except (json.JSONDecodeError, ValueError):
        return content or None
    if isinstance(out, dict) and isinstance(out.get('normalized'), str):
        return out['normalized'].strip() or None
    if isinstance(out, str):
        return out.strip() or None
    return None


# ---------------------------------------------------------------------------
# "Nothing to normalize" fast path
# ---------------------------------------------------------------------------
# One LLM round trip is ~0.55 s of TTFB (gemma-4-31b behind the serverless proxy, measured
# from tm-h20 on 2026-09-04: mean 0.56 s, max 0.67 s over 21 sentences), and on plain
# conversational text it hands the input back unchanged (19/19 plain evalset sentences
# came back byte-identical). Everything SYSTEM_PROMPT asks the model to rewrite -- numbers,
# money, IC/phone numbers, dates, times, percentages, decimals, ordinals, units, emails,
# URLs -- plus what it expands in practice beyond that ("Dr." -> "Doctor", acronyms) leaves
# a lexical trace: a digit, a symbol, a dotted or ALL-CAPS token, or a known abbreviation.
# Text with none of those skips the call and gets the same pre/post cleanup the LLM path
# applies, so the output is identical to a no-op LLM reply. Conservative on purpose: any
# doubt still goes to the LLM (a wasted call costs latency, a wrong skip costs correctness).
# main.py gates this behind LLM_NORMALIZER_SKIP_PLAIN; bench/normalizer_gate_eval.py
# checks the assumption against the live LLM.

_PLAIN_PUNCT = ".,!?;:'’‘\"“”()\\-–—…、。，！？；：「」『』（）"
# Tamil vowel signs and virama (U+0BBE..U+0BCD) are combining marks, which Python's \w does
# not match -- without this every Tamil sentence looked like it contained symbols and went
# to the LLM regardless of the gate. Whole Tamil block treated as letters.
_TAMIL = '஀-௿'
_NEEDS_LLM = re.compile(
    r'\d'                                   # any digit (Unicode-aware)
    rf'|[^\w\s{_TAMIL}{_PLAIN_PUNCT}]'      # any symbol beyond plain punctuation: % $ @ & / + = # * ...
    r'|_'                                   # \w admits underscore (markdown, identifiers)
    r'|\w\.\w'                              # dotted tokens: site.com, e.g., U.S.
    r'|\b[A-Z]{2,}\b'                       # acronyms / all caps: IC, TNB, OTP, RM
    # abbreviations that are rarely ordinary words: match bare
    r'|(?i:\b(?:dr|mr|mrs|ms|prof|sdn|bhd|jln|tmn|hj|etc|eg|ie|vs|approx|dept|govt|tel|fax|'
    r'ext|acct|amt|mth|yr|wk|sept|km|cm|mm|ml|kg|mg|gb|mb|kb|tb|hz|khz|mhz|ghz|mph|kph|kmh|'
    r'lbs|oz|sq)\b)'
    # ... and ones that are ordinary words too ("no", "am", "sat"): only when written with a period
    r'|(?i:\b(?:no|st|rd|co|inc|ltd|corp|min|max|sec|hrs?|mins?|mon|tues?|wed|thur?s?|fri|sat|'
    r'sun|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec|am|pm|en|pn|tn|cik|ir|ref|acc|bal|ave|'
    r'blvd|ft)\.)'
)


def needs_normalization(text):
    """True if `text` may contain something the LLM normalizer would rewrite.

    False means the text is plain words and punctuation only, for which the LLM returns
    its input unchanged -- so the caller can skip the call. See the note above.
    """
    return bool(_NEEDS_LLM.search(text or ''))


_UNSPOKEN = re.compile(r'\d|[^\w\s' + _TAMIL + re.escape(_PLAIN_PUNCT) + r']|\w\.\w')


def has_unspoken(text):
    """Narrower than needs_normalization(): only what is unspeakable as written (a digit, a
    symbol, a dotted token). Acronyms and abbreviations do not count -- the TTS LM reads those
    and the LLM leaves most of them alone. Used by LLM_NORMALIZER_RULE_FIRST to decide whether
    the spoken normalizer left anything for the LLM to do."""
    return bool(_UNSPOKEN.search(text or ''))


# ---------------------------------------------------------------------------
# Replies that must not be spoken
# ---------------------------------------------------------------------------
# The LLM sometimes hands back a reply that reads well and is wrong in a way no listener can
# recover from: a number dropped, the digits of a read-back dropped or left as digits ("D 3 6 7 6"
# came back as written), or English text read with Chinese numerals ("8 8 0 1" -> "八 八 零 一"),
# which the TTS then speaks in Mandarin. Each leaves a trace that needs no second model to see. rejected_reason() names it; llm_normalize() raises
# on it, so the TTS path falls back to the spoken rules, which read every digit.
_HAN = '㐀-䶿一-鿿豈-﫿'
_CJK_TEXT = re.compile(f'[{_HAN}　-〿！-？]')
_HAN_CHAR = re.compile(f'[{_HAN}]')
_DIGIT_WORD = re.compile(
    r'(?i)(?<![a-z])(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|double|triple|'
    r'kosong|sifar|satu|dua|tiga|empat|lima|enam|tujuh|lapan|sembilan)(?![a-z])|[零〇一二两三四五六七八九]')
_NUMBER_WORD = re.compile(
    r'(?i)(?<![a-z])(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|'
    r'(?:thir|four|fif|six|seven|eigh|nine)teen|(?:twen|thir|for|fif|six|seven|eigh|nine)ty|'
    r'hundred|thousand|million|billion|half|quarter|first|second|third|'
    r'(?:four|fif|six|seven|eigh|nin|ten|eleven|twelf|(?:\w+teen)|(?:\w+tie)|hundred|thousand)th|'
    r'kosong|sifar|satu|dua|tiga|empat|lima|enam|tujuh|lapan|sembilan|sepuluh|sebelas|belas|'
    r'puluh|ratus|ribu|juta|bilion|seratus|seribu|sejuta|separuh|pertama|'
    r'ke(?:dua|tiga|empat|lima|enam|tujuh|lapan|sembilan|sepuluh|sebelas))(?![a-z])'
    r'|[零〇一二两三四五六七八九十百千万亿半]')
# Digits that are read one at a time: a 7+ digit run (not a round amount), single digits
# spaced out, or dash-joined groups of 9+ digits (IC, phone; a dashed date has 8).
_READ_BACK = re.compile(r'(?<![\d,.])(?:\d(?: \d(?!\d)){6,}|\d+(?:-\d+)+|\d{7,})(?![\d,.]\d)')


def _read_back_digits(text):
    need = 0
    for m in _READ_BACK.finditer(text):
        run = re.sub(r'\D', '', m.group(0))
        if '-' in m.group(0) and len(run) < 9:
            continue
        if ' ' not in m.group(0) and '-' not in m.group(0) and run.endswith('000'):
            continue
        need += len(run)
    return need


def _spoken_digits(out):
    words = [w.lower() for w in _DIGIT_WORD.findall(out)]
    return len(words) + words.count('triple')       # "double eight" is two words already


_ORDINAL_WORD = re.compile(r'(?i)pertama|ke\w+|first|second|third|\w+th')


def _runs_on(rest):
    """`rest` opens with a number word that would continue a clock reading. An ordinal does
    not: "pukul lapan malam, pertama pukul tujuh ..." is two readings."""
    w = _NUMBER_WORD.match(rest)
    return bool(w) and not _ORDINAL_WORD.fullmatch(w.group(0))


def _clock_kept(normalized, spoken):
    """`spoken` is in the reply as a whole reading: not "pukul pagi lapan" inside "pukul pagi
    lapan sifar sifar", i.e. no number word runs on after it."""
    squashed = ' '.join(normalized.split())
    for m in re.finditer(re.escape(' '.join(spoken.split())), squashed, re.IGNORECASE):
        rest = squashed[m.end():]
        if _HAN_CHAR.match(spoken[-1:] or ' ') or spoken.endswith('点') or spoken.endswith('分'):
            if not re.match(r'[零〇一二两三四五六七八九十百半整分]', rest):
                return True
        elif not re.match(r'[A-Za-z]', rest) and not _runs_on(rest.lstrip(' ,')) \
                and not re.match(r'(?i)\s*(?:minit|minutes?|o.?clock|[ap]\.?\s?m\b)', rest):
            return True
    return False


# Malay says one hundred and one thousand with the prefix se-: "seratus", "seribu". The LLM
# wrote "satu ratus" for RM120, 110 km/j, RM180,000 (10 of 20 shapes, many 10/10), never for
# RM100 or RM199.90. "satu ribu" stays when it ends a larger group: 21,000 is "dua puluh satu
# ribu", 201,000 "dua ratus satu ribu".
_SATU_RATUS = re.compile(r'\b([Ss])atu ratus\b')
_SATU_RIBU = re.compile(r'(?<![A-Za-z])(?<!puluh )(?<!ratus )(?<!belas )([Ss])atu ribu\b')


def malay_hundreds(text, normalized):
    """"satu ratus" -> "seratus" (and a leading "satu ribu" -> "seribu") in the reply, unless
    the text itself wrote that phrase, which is the caller's to keep."""
    if not re.search(r'(?i)\bsatu r(?:atus|ibu)\b', text):
        normalized = _SATU_RATUS.sub(lambda m: ('S' if m.group(1) == 'S' else 's') + 'eratus', normalized)
        normalized = _SATU_RIBU.sub(lambda m: ('S' if m.group(1) == 'S' else 's') + 'eribu', normalized)
    return normalized


# An email domain with "mail" glued into it is not a word the TTS LM knows, so it reads it by
# spelling: "yopmail" came back "yop-ma-il" (Malay grapheme rules; "Mail" is also a Malay
# name, read ma-il). Spelled "mel", the Malay loan for mail ("emel") and how Malaysian English
# says it, it reads as one syllable. Prod TTS, 8 takes each, phonemes by wav2vec2-espeak
# (2026-11-19): "yopmail" in a Malay sentence 1/8 "mel", 5/8 two syllables; "yopmel" 7/8;
# English 1/7 -> 6/7; "hotmail" English 3/6 -> 6/6. Spacing it off ("yop mel") is worse (5/8),
# and "gmail" is left alone: the LM knows it ("ji-mel" 6/8) and "G mel" read "ji-ma" 3/8.
# Only the domain right after "@" or a spelled "at" (English "at", Malay "pada"/"di": an agent
# reading back in Malay writes "... lima pada yopmail dot com", 2026-11-20), before "." / "dot"
# / "titik".
_MAIL_DOMAIN = re.compile(
    r'(?:@|(?<![A-Za-z])(?:at|pada|di)\s+)([A-Za-z0-9-]*mail[A-Za-z0-9-]*)(?=(?:\.|\s+(?:dot|titik)\s+)[A-Za-z])',
    re.IGNORECASE)
_MAIL_KNOWN = {'mail', 'gmail', 'email'}


def mail_words(normalized):
    """"at yopmail dot com" -> "at yopmel dot com": a "mail" glued into an email domain is
    spelled as it is said. Runs on the LLM's reply and on the text the LLM was skipped for."""
    def domain(m):
        label = m.group(1)
        if label.lower() in _MAIL_KNOWN:
            return m.group(0)
        spoken = re.sub('(?i)mail', lambda w: {'MAIL': 'MEL', 'Mail': 'Mel'}.get(w.group(0), 'mel'), label)
        return m.group(0)[:m.start(1) - m.start(0)] + spoken
    return _MAIL_DOMAIN.sub(domain, normalized)


# A Malaysian IC is spelled out here, before the LLM sees the text, in its three parts with a
# pause at each dash: 770110-14-1111 -> "seven seven zero one one zero, one four, one one one
# one". The LLM is not asked: over 384 synthetic ICs on production (2026-12-28) it wrote a wrong
# digit in 7 (560523-01-5556 gained a "kosong satu") and the word "dash" in 40 of 192 English
# ones, and its one string of twelve digits makes the TTS LM lose count where equal digits meet
# across a dash (770110-14-1111: 11 of 12 takes).
_IC_WRITTEN = re.compile(
    r'(?i)(?<![\w./@+#=&%-])(ic|nric|mykad)?'
    r'(\d{6})([- ]?)(\d{2})\3(\d{4})(?![\w@/-])(?!\.\w)')
_IC_LABEL = re.compile(
    r'(?i)(?<![a-z])(?:ic|i\.c\.|nric|mykad|(kad pengenalan)|identity card|identification card)(?![a-z])')
_OTHER_LABEL = re.compile(
    r'(?i)(?<![a-z])(?:ticket|tiket|accounts?|akaun|acc|orders?|pesanan|reference|rujukan|ref|invoice|invois|inv|'
    r'serial|siri|phone|telefon|tel|mobile|hotline|tracking|receipt|resit|bills?|bil|case|kes|policy|polisi|'
    r'passport|pasport|parcel|amount|jumlah|rm)(?![a-z])')
_DIGITS = {'en': 'zero one two three four five six seven eight nine'.split(),
           'ms': 'kosong satu dua tiga empat lima enam tujuh lapan sembilan'.split()}


def _ic_label_before(text, end):
    """What the words before `end` in the same clause call the number there: 'ic', 'other', or
    None. The nearest label counts; a digit in between belongs to another number."""
    before = re.split(r'[.;!?\n]\s|\d', re.sub(r'(?i)(?<![a-z])i\.c\.', 'IC', text[:end]))[-1]
    ic, other = ([m.end() for m in r.finditer(before)] for r in (_IC_LABEL, _OTHER_LABEL))
    if not ic and not other:
        return None
    return 'ic' if max(ic, default=-1) > max(other, default=-1) else 'other'


def ic_words(text, context=(), spans=None, lang=None):
    """`text` with every IC written as it is spoken. Dashed or spaced 6-2-4 unless the words
    before it call it something else (a ticket, an account); twelve digits together only when
    they call it an IC. The first six must be a real date, and nothing glued to a letter, a
    URL or an email address is touched. Malay or English as sentence_language() has it, else
    by a "kad pengenalan", else English; `lang` (prompt_language) overrides that. `spans` gets each reading (rejected_reason's `keep`).
    Chinese and Tamil text is left to the LLM."""
    if not text or _HAN_CHAR.search(text) or re.search('[஀-௿]', text):
        return text
    cue = _IC_LABEL.search(text)
    lang = lang or sentence_language(text, context) or ('ms' if cue and cue.group(1) else 'en')

    def spoken(m):
        glued, date, sep, state, last = m.groups()
        year, month, day = (int(date[i:i + 2]) for i in (0, 2, 4))
        if not 1 <= month <= 12 or not 1 <= day <= calendar.monthrange(2000 + year, month)[1]:
            return m.group(0)
        label = 'ic' if glued else _ic_label_before(text, m.start())
        if label == 'other' or (not sep and label != 'ic'):
            return m.group(0)
        out = ', '.join(' '.join(_DIGITS[lang][int(d)] for d in part) for part in (date, state, last))
        if spans is not None:
            spans.append(out)
        return f'{glued} {out}' if glued else out
    return _IC_WRITTEN.sub(spoken, text)


def code_words(text, codes, lang):
    """The digit runs dictation_words() wrote one at a time ("1 8 3 5"), in words when `lang` is
    known. As digits the LLM still read the last of three in pairs, 13 of 20 with an agent's prompt."""
    if not codes or lang not in _DIGITS:
        return text
    return re.sub(r'(?<![\d.,])\d(?: \d)+(?![.,]?\d)', lambda m: ' '.join(_DIGITS[lang][int(d)] for d in m.group(0).split())
                  if m.group(0).replace(' ', '') in codes else m.group(0), text)


# An amount in ringgit is read here too in a call with a voice agent's prompt. The prompt asks for account and
# reference numbers digit by digit, and the LLM sometimes read a price that way: "Yuran monthly Puan ialah RM189."
# -> "satu lapan sembilan ringgit", "RM129" -> "satu dua puluh sembilan ringgit" (a caller's bill; live, 2026-12-30,
# TMI-199). 17 amounts in 11 sentences, twice each: 27 of 238 Malay and 11 of 136 English readings were off, most of
# them digit by digit. Without a prompt the same lines were right, so nothing changes there.
_RM_AMOUNT = r'(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?(?!\d|[.,]\d)'
_AMOUNT_BEFORE = r'(?<![\w.,/@#=&%+?-])(?<!\d [-–—])(?<!\d [-–—] )'
_NO_MULTIPLE = r'(?! ?(?:million|juta|billion|bilion|ribu|thousand|k|m|bn)(?![a-z]))'
_RINGGIT = re.compile(
    rf'(?i){_AMOUNT_BEFORE}(?:'
    rf'(?:RM|MYR) ?{_RM_AMOUNT}{_NO_MULTIPLE}(?: ringgit(?![a-z]))?(?: ?[-–—] ?(?:(?:RM|MYR) ?)?{_RM_AMOUNT}{_NO_MULTIPLE}(?: ringgit(?![a-z]))?)?'
    rf'|{_RM_AMOUNT} ?ringgit(?![a-z])(?: ((?:dan |and )?)(\d{{1,2}}) sen(?![a-z]))?'
    r')(?![\w@%-]|/\d)')
_RANGE_WORD = {'en': 'to', 'ms': 'hingga'}


def ringgit_words(text, lang, spans=None):
    """"RM129", "129 ringgit", "136 ringgit 75 sen" and "RM50-RM100" in words of `lang` ('en' or 'ms', the
    language of the call), as the LLM writes them when it is right. Left to the LLM: an amount under one
    ringgit, "RM1.2 juta", "RM50k", and any other language. `spans` gets each reading (rejected_reason's `keep`)."""
    if lang not in _RANGE_WORD or not text or _HAN_CHAR.search(text) or re.search('[஀-௿]', text):
        return text
    from app.spoken_normalizer.numbers import cardinal      # no dependencies, but not needed to import this module

    def words(n):
        return cardinal(int(n), lang).replace('-', ' ')

    def amount(whole, sen):
        whole, sen = int(whole.replace(',', '')), int((sen or '0').ljust(2, '0'))
        return whole and f'{words(whole)} ringgit' + (f' {words(sen)} sen' if sen else '')

    def spoken(m):
        whole, sen, whole2, sen2, said, said_sen, joined, more_sen = m.groups()
        first = amount(whole or said, sen or said_sen)
        second = amount(whole2, sen2) if whole2 else None
        if not first or (whole2 and not second) or (more_sen and said_sen):
            return m.group(0)
        out = first + (f' {_RANGE_WORD[lang]} {second}' if second else '') + (f' {joined}{words(more_sen)} sen' if more_sen else '')
        if spans is not None:
            spans.append(out)
        return out
    return _RINGGIT.sub(spoken, text)


# A count of things is read here as well, for the same reason: "You have 12345 points" came back digit by digit, in
# pairs ("dua belas tiga puluh empat lima pelanggan") or half in the other language, in 56 of 144 readings with an
# agent's prompt (live, 2027-01-02; 8 of 144 with a comma in the number). The word after the number says it is a count.
_COUNT_NOUN = (r'(?:(?:reward|loyalty|bonus|extra|more|new|total|active|unique|separate|different|remaining|registered) ){0,2}'
               r'(?:(?P<ms>mata|kali|(?P<who>pelanggan|pengguna|orang|langganan))|points?(?! (?:to|at) (?:an?|the|your|this|that|another|some)(?![a-z]))|(?P<people>customers?|users?|people|subscribers?)|times|views?|(?P<unit>unit)|units)'
               r'(?![a-z-])(?! ?[\d@/])')
_COUNT = re.compile(rf'(?i){_AMOUNT_BEFORE}(?<!\d )(?P<n>\d{{1,3}}(?:,\d{{3}})+|[1-9]\d{{2,8}})(?P<to> (?:to|hingga|sampai) (?P<m>\d{{1,3}}(?:,\d{{3}})+|[1-9]\d{{2,8}}))? (?={_COUNT_NOUN})')
# "For ticket 12345 customers can ...", "hubungi 15999 pelanggan ...": the number belongs to the word before it.
_NOT_A_COUNT = re.compile(
    r'(?i)(?<![a-z])(?:accounts?|akaun|acc\.?|tickets?|tiket|orders?|pesanan|reference|rujukan|ref\.?|numbers?|nombor|no\.?|num\.?|codes?|kod|id|pin|otp|tac|'
    r'password|invoice|invois|inv\.?|error|ralat|version|versi|case|kes|reports?|laporan|serial|siri|booking|tempahan|tracking|policy|polisi|postcode|poskod|call|dial|dail|hubungi|'
    r'telefon|phone|hotline|talian|line|extension|ext\.?|sambungan|whatsapp|channel|saluran|sms|year|tahun|in|since|sejak|model|room|bilik|block|blok|lot|unit|page|form|borang)(?: ?[:#])?'
    r'(?: (?:is|was|ialah|adalah|anda|awak|ini|itu))*[:,]? ?$')


def count_words(text, lang, spans=None):
    """"12345 points", "10,000 pelanggan" and "1000 to 2000 users" with the number in words: Malay before a Malay noun,
    English before an English one in an English call, else the language of the sentence, else `lang`, the language of the
    call ('en' or 'ms'; any other changes nothing).
    A number after a word that names it ("ticket 12345 customers ...") or that may be a year is left to the LLM."""
    if lang not in _RANGE_WORD or not text or _HAN_CHAR.search(text) or re.search('[஀-௿]', text):
        return text
    from app.spoken_normalizer.numbers import cardinal

    def spoken(m):
        year = (m.group('who') or m.group('people')) and all(
            re.fullmatch(r'(?:19[5-9]|20[0-4])\d', n) for n in (m.group('n'), m.group('m')) if n)     # "by 2024 customers ..."
        if year or _NOT_A_COUNT.search(text[:m.start()]):
            return m.group(0)
        if m.group('ms'):
            said = 'ms'
        elif lang == 'en' and not m.group('unit'):
            said = 'en'                         # not by the sentence's words: "program" counts as Malay there
        else:
            said = sentence_language(text) or lang
        out = cardinal(int(m.group('n').replace(',', '')), said).replace('-', ' ')
        if m.group('to'):
            out += f' {_RANGE_WORD[said]} ' + cardinal(int(m.group('m').replace(',', '')), said).replace('-', ' ')
        if spans is not None:
            spans.append(out)
        return out + ' '
    return _COUNT.sub(spoken, text)


# A phone number written in groups is spelled out by rule too, with a pause between its groups:
# 019-2222 2222 -> "zero one nine, two two two two, two two two two". Over 80 made-up numbers
# with repeated digits (2026-12-28) the LLM wrote a digit too many or too few in 5, and in one
# unbroken string the TTS LM loses count of the run (011-3333 3338: 5 of 6 takes).
_PHONE_WRITTEN = re.compile(
    r'(?<![\w./@+#=&%-])(?<![^a-zA-Z]:)(?:(?<=/\d{4} )|(?<!\d ))(?:'
    r'(?P<cc>\+?60)[- ]?(?P<area>1\d|[3-79]|8\d)[- ]?(?P<rest>\d{3,4}[- ]?\d{3,4})'
    r'|(?P<area0>01\d|0[3-79]|08\d)[- ]?(?P<rest0>\d{3,4}[- ]?\d{3,4})'
    r'|(?P<toll>1[- ]?[38]00)[- ]?(?P<rest1>\d{2}[- ]?\d{4})'
    r')(?![\w@/-])(?!\.\w)(?! \d{2}(?!/\d\d?/\d{4}))')
_PHONE_LABEL = re.compile(
    r'(?i)(?<![a-z])(?:phone|telephone|telefon|tel|mobile|hotline|call|contact|whatsapp|dial|hubungi|bimbit|talian)(?![a-z])')
_NOT_PHONE_LABEL = re.compile(
    r'(?i)(?<![a-z])(?:ticket|tiket|accounts?|akaun|acc|orders?|pesanan|reference|rujukan|ref|invoice|invois|inv|'
    r'serial|siri|tracking|receipt|resit|bills?|bil|case|kes|policy|polisi|passport|pasport|parcel|amount|jumlah|'
    r'rm|ic|nric|mykad|kad pengenalan)(?![a-z])')
_PLUS = {'en': 'plus', 'ms': 'tambah'}


def _phone_groups(area, rest):
    """The groups a listener writes down: as written, else three or four and then four."""
    digits = re.sub(r'\D', '', rest)
    want = 6 if area[-2:-1] == '8' else 8 if area[-1:] == '3' and area in ('3', '03') else 7
    if len(digits) != want and not (len(digits) == 8 and area.lstrip('0')[:1] == '1'):
        return None
    parts = re.split('[- ]', rest)
    return parts if len(parts) > 1 else [digits[:-4], digits[-4:]] if len(digits) > 6 else [digits[:3], digits[3:]]


def phone_words(text, context=(), spans=None, lang=None):
    """`text` with every Malaysian phone number (0xx, +60, 1300, 1800) written as it is spoken,
    a comma at each group. Any other number written that way (a ticket, an account) is read the
    same, which is right for it too. Without a dash or a space in it, only when the words before
    it call it a phone number. `context` and `spans` as in ic_words; run that first."""
    if not text or _HAN_CHAR.search(text) or re.search('[஀-௿]', text):
        return text
    lang = lang or sentence_language(text, context) or 'en'

    def spoken(m):
        g = m.groupdict()
        if m.group(0).lstrip('+').isdigit():
            before = re.split(r'[.;!?\n]\s|\d', text[:m.start()])[-1]
            yes, no = ([x.end() for x in r.finditer(before)] for r in (_PHONE_LABEL, _NOT_PHONE_LABEL))
            if not yes or max(yes) < max(no, default=-1):
                return m.group(0)
        if g['toll']:
            rest = re.sub(r'\D', '', g['rest1'])
            groups = [re.sub(r'\D', '', g['toll']), rest[:2], rest[2:]]
        else:
            area = g['area'] or g['area0']
            groups = _phone_groups(area, g['rest'] or g['rest0'])
            if not groups:
                return m.group(0)
            groups = [area] + groups
        out = ', '.join(' '.join(_DIGITS[lang][int(d)] for d in part) for part in groups)
        if g['cc']:
            six_zero = ' '.join(_DIGITS[lang][int(d)] for d in '60')
            out = (f'{_PLUS[lang]} ' if g['cc'][0] == '+' else '') + f'{six_zero}, {out}'
        if spans is not None:
            spans.append(out)
        return out
    return _PHONE_WRITTEN.sub(spoken, text)


# The TTS LM reads an ordinary word in capitals badly: 20 English words, 6 takes each through the
# whole API (2026-12-28), 83 of 120 heard right in capitals and 120 of 120 in small letters
# ("PASSWORD", "ROUTER", "SETTINGS" 0 of 6). So the words a screen or a form prints in capitals
# go to small letters. A list, not a dictionary: the bundled ones hold KWSP, LHDN and SPAN too.
_CAPITAL_WORDS = frozenset('''
    account accept activate active address after agent alert amount apply back balance bank bill billing block blocked
    broadband call cancel cancelled card change check click close complete confirm confirmed connect connected connection contact continue
    credit current customer data date debit delete delivery details device disconnect done download due email enter
    error exit expired failed final free help home hotline immediately important info internet invalid invoice last
    late link locked login logout mandatory menu message mobile modem monthly name network next notice number offline
    online only open order overdue package paid password payment pending phone plan please postpaid power prepaid
    press print problem promo reboot receipt refund register reload reminder remove renew report request required
    reset restart resume return router save scan search secure security select send service settings setup sign start
    status stop submit success successful support suspend suspended switch terminate ticket today tomorrow total
    transfer update upgrade urgent username valid verify version void voucher wait warning wifi wireless your
    akaun aktif alamat amaran baharu baki batal bayar bayaran berjaya buka daftar gagal harga jumlah kembali lulus
    mesej nama nombor notis pembayaran penting percuma perhatian peringatan sahkan segera semak sekarang sila simpan
    tamat tarikh tekan terima teruskan tidak tunggakan tutup wajib
'''.split())
_CAPITAL_SMALL = frozenset('the and you for not are our all new now off out any was has to of in on is a at be or '
                           'dan di ke ini itu yang dari anda untuk'.split())
_CAPITALS = re.compile(r"(?<![\w./@#&%+=:_-])[A-Z]+(?:[ ]+[A-Z]+)*(?![\w/@#&%+=_-])(?!\.\w)")


def plain_capitals(text):
    """Ordinary words written in capitals, in small letters: "Reset your PASSWORD" -> "Reset your
    password". Acronyms, names and codes stay. "THE", "TO" and the like only between two such words."""
    if not text:
        return text
    text = _MONTHLY_BILL.sub('Monthly Bill', text)      # a name on the screen: quoted_monthly_bill() looks for it later

    def small(m):
        words = m.group(0).split(' ')
        known = [w.lower() in _CAPITAL_WORDS for w in words]
        if not any(known):
            return m.group(0)
        first, last = known.index(True), len(known) - 1 - known[::-1].index(True)
        for i, w in enumerate(words):
            if known[i] or (first < i < last and w.lower() in _CAPITAL_SMALL):
                words[i] = w.lower()
        return ' '.join(words)
    out = _CAPITALS.sub(small, text)
    return out[:1].upper() + out[1:] if text[:1].isupper() else out


# Dates and sen the LLM reads badly, put in words it reads well: "03/04/2027" in English came back
# digit by digit, "RM0.05" as "zero point zero five ringgit". Day before month, as Malaysia writes it.
_DATE_WRITTEN = re.compile(r'(?i)(\bthe )?(?<![\w./@#=&%?+:-])(\d{1,2})([/-])(\d{1,2})\3((?:19|20)\d\d)(?![\w@/-])(?!\.\w)')
_NUMBER_LABEL = re.compile(
    r'(?i)(?<![a-z])(?:ticket|tiket|reference|rujukan|ref|serial|siri|tracking|code|kod|account|akaun|'
    r'(?:nombor |no )(?:invois|pesanan|kes|polisi)|(?:order|invoice|policy|case) (?:number|no))'
    r'(?: (?:number|numbers|no\.?|id|is|ialah|adalah|anda|saya|your|my)){0,3}[:# ]*$')
_MONTHS = {'en': 'January February March April May June July August September October November December'.split(),
           'ms': 'Januari Februari Mac April Mei Jun Julai Ogos September Oktober November Disember'.split()}
_SEN = re.compile(r'(?<![\w./@#=&%+?-])RM ?0\.(\d\d)(?![\w/@%-])(?!\.\w)')


def date_words(text, context=(), lang=None):
    """"03/04/2027" -> "the 3rd of April 2027" or "3 April 2027", and "RM0.05" -> "5 sen", in Malay or English text."""
    if not text or _HAN_CHAR.search(text) or re.search('[஀-௿]', text):
        return text
    lang = lang or sentence_language(text, context) or 'en'

    def spoken(m):
        day, month, year = int(m.group(2)), int(m.group(4)), int(m.group(5))
        # "My reference is 08/12/2026", "Ticket 03-04-2027": a number shaped like a date
        # and "03 12-12-2027", a phone number's tail
        if m.group(3) == '-' and re.search(r'\d ?$', text[:m.start(2)]) or _NUMBER_LABEL.search(re.split(r'[.;!?\n]\s|\d', re.sub(r'(?i)\bno\.', 'no', text[:m.start(2)]))[-1]):
            return m.group(0)
        if not 1 <= month <= 12 or not 1 <= day <= calendar.monthrange(year, month)[1]:
            return m.group(0)
        if lang == 'ms':
            return f'{m.group(1) or ""}{day} {_MONTHS[lang][month - 1]} {year}'
        th = 'th' if day in (11, 12, 13) else {1: 'st', 2: 'nd', 3: 'rd'}.get(day % 10, 'th')      # "3 April" is read "three April"
        return f'{m.group(1) or "the "}{day}{th} of {_MONTHS[lang][month - 1]} {year}'
    return _SEN.sub(lambda m: f'{int(m.group(1))} sen' if int(m.group(1)) else m.group(0), _DATE_WRITTEN.sub(spoken, text))


# A name in capitals ("NAVIN A/L SURESH") comes out as other syllables ("shersh", 5 of 6 takes;
# "Suresh" 6 of 6 right). Only where the sentence says a name is coming, or bin / a/l joins it.
_NAME_RUN = re.compile(r"(?<![\w./@#&%+=:_-])[A-Z][A-Z']*(?:[ ]+(?:[aA]/[lLpP]|[sSdD]/[oO]|bin|binti|anak(?: lelaki| perempuan)?|[A-Z][A-Z']*))+"
                       r"(?![\w/@#&%+=_-])(?!\.\w)")
_NAME_ALONE = re.compile(r"(?:(?<=\b[Ee]ncik )|(?<=\b[Pp]uan )|(?<=\b[Cc]ik )|(?<=\b[Tt]uan )|(?<=\bMr )|(?<=\bMr\. )|(?<=\bMs )|(?<=\bMs\. )|"
                         r"(?<=\bMrs )|(?<=\bMrs\. )|(?<=\bMiss )|(?<=\bMadam )|(?<=\bDr )|(?<=\bDr\. ))([A-Z][A-Z']{3,})(?![\w/@#&%+=_-])(?!\.\w)")
_NAME_JOIN = re.compile(r'(?i)(?<![a-z])(?:bin|binti|anak|a/l|a/p|s/o|d/o)(?![a-z])')
# five letters and more that can be said as a word: a name with nothing to announce it, or SOCSO
_SAYABLE = re.compile(r"(?<![\w./@#&%+=:_-])(?=[A-Z]*[AEIOU][A-Z]*[AEIOU])(?![A-Z]*[B-DF-HJ-NP-TV-XZ]{4})[A-Z]{5,}(?![\w/@#&%+=_-])(?!\.\w)")
# organisations and codes stay as written: over 10 of them capitals and "Asean" came out alike
# (3 and 4 of 80 takes clearly off), and ASEAN itself was worse in small letters. 14 names: 11 of
# 112 takes off in capitals, 5 in small letters (2026-12-28), most of the gap from THINESH.
_SPELLED = frozenset('iccid asean socso maxis celcom petronas bernama perodua proton perkeso sirim maybank unifi mimos felda '
                     'risda mardi unicef unesco nasa opec imei iban paypal shopee lazada tiktok ascii captcha'.split())
_CODE_CUE = re.compile(r'(?i)(?<![a-z])(?:code|codes|kod|serial|siri|id|voucher|baucar|promo|ref|reference|rujukan|spell|eja|letters?|huruf|'
                       r'otp|tac|pin|password|passcode|passphrase|kata laluan|(?:key|kunci)(?= (?:is|ialah|adalah|anda|saya)|:)|login|token|captcha)(?![a-z])')
_NEW_NAME_FIELD = re.compile(r'(?i)(?:, *|(?<![a-z])(?:and|dan) )(?:the |your |my )?(?:nama|name)(?! pengguna)(?![a-z])')
_NOT_NAME = frozenset('ic id otp tac sim sms pin app it ai tv usb lte epf socso kwsp lhdn asean myr rm url faq ceo hr'.split())


def names_in_capitals(text):
    """"Nama NAVIN A/L SURESH" -> "Nama Navin A/L Suresh". Run it before parent_words."""
    if not text:
        return text

    def small(m):
        sentence = re.split(r'[;!?\n]|(?<=[A-Za-z0-9]{3})\.\s', text[:m.start()])[-1]
        cue = [x.end() for x in _NAME_CUE.finditer(sentence)]
        if not _NAME_JOIN.search(m.group(0)) and (not cue or _CODE_CUE.search(sentence[cue[-1]:] + m.group(0))):
            return m.group(0)

        def word(w):
            s = w.group(0)
            if s.lower() in ('bin', 'binti', 'anak'):
                return s.lower()
            keep = len(s) < 2 or s.lower() in _NOT_NAME or s.lower() in _SPELLED or not re.search("[AEIOUY]", s) and s != 'NG'
            return s if keep else s.capitalize()
        return re.sub(r"(?<![A-Za-z/])[A-Z][A-Z']*(?![A-Za-z/])", word, m.group(0))
    text = _NAME_RUN.sub(small, text)
    return _NAME_ALONE.sub(lambda m: m.group(0) if m.group(1).lower() in _NOT_NAME | _SPELLED or not re.search('[AEIOUY]', m.group(1))
                           else m.group(1).capitalize(), text)


def sayable_capitals(text):
    """"SURESH will meet you" -> "Suresh will meet you". Not after a word that announces a code."""
    if not text:
        return text

    def small(m):
        sentence = re.split(r'[;!?\n]|(?<=[A-Za-z0-9]{3})\.\s', text[:m.start()])[-1]
        cue = [x.end() for x in _NEW_NAME_FIELD.finditer(sentence)]        # "OTP anda ABEKU, nama pemilik SURESH"
        code = m.group(0).lower() in _SPELLED or _CODE_CUE.search(sentence[cue[-1] if cue else 0:])
        return m.group(0) if code else m.group(0).capitalize()
    return _SAYABLE.sub(small, text)


# Spellings this TTS LM says clearly in place of ones it garbles, each compared blind by a
# listening model, Malay and English, 6 takes (2026-12-28): "five G Roam" 0 clear ("five G oh
# Roam"), "five G, Roam" 6; "dot org" 0 ("or-jak"), "dot o r g" 6; "a m" 3 ("em-em"), "A M" 6;
# "w w w" 2 (two or four Ws), "triple w" 6; "REF" in Malay 0 ("raf"), "R E F" 6.
_VOICE_SPELLING = [
    (re.compile(r'(?<![A-Za-z])((?:[Ff]ive|[Ll]ima) G) (?=Roam(?![a-z]))'), r'\1, '),
    (re.compile(r'(?i)(?<![a-z])(dot|titik) org(?![a-z])'), r'\1 o r g'),
    (re.compile(r'(?i)(?<![a-z])(?:w w w|(?:double[ -]?u ){2}double[ -]?u)(?![a-z])'), 'triple w'),
    # "a m" with a gap or dots only: "Which one am I paying for" is not a time
    (re.compile(r'(?<![A-Za-z])(' + '|'.join(
        'one two three four five six seven eight nine ten eleven twelve twenty thirty forty fifty oh zero thirteen fourteen '
        'fifteen sixteen seventeen eighteen nineteen'.split()) + r') a(?:\.? m|\.m)(?![A-Za-z])(?:\.(?= +[a-z]))?'), r'\1 A M'),
    (re.compile(r'(?<![\w-])REF(?![\w-])'), 'R E F'),
]


# The TTS LM loses count of one digit said five times or more without a pause. A comma every two to
# four digits helps. "triple seven, double seven" was counted best of all and was live in English from
# 2026-12-30, but a read-back has to repeat the number digit by digit as it was given (2027-01-02).
_RUN_WORD = '|'.join(sorted({w for v in _DIGITS.values() for w in v} | {'sifar'}))
_LONG_RUN = re.compile(rf'(?i)(?<![\w-])(?P<before>(?P<b>{_RUN_WORD}) (?!(?P=b)(?![\w-])))?(?P<d>{_RUN_WORD})(?P<more>(?: (?P=d)){{4,}})(?![\w-])'
                       rf'(?P<after> (?={_RUN_WORD})(?=\w+(?![\w-])))?')


# How many digits go between two commas; longer runs take three at a time until one of these is left.
_RUN_GROUPS = {5: (2, 3), 6: (3, 3), 7: (3, 4), 8: (4, 4)}


def run_pauses(text):
    """Five or more equal digit words in a row, every one of them said, with pauses so that the voice
    keeps count: "zero one nine seven seven seven seven seven seven seven" -> "zero one nine, seven
    seven seven, seven seven seven seven". Never "double" or "triple": a read-back repeats the
    number as it was given. A comma to the digits around the run. The digits never change."""
    def spoken(m):
        words, parts = (m.group('d') + m.group('more')).split(), []
        while words:
            for n in _RUN_GROUPS.get(len(words), (3,)):
                parts.append(' '.join(words[:n]))
                words = words[n:]
        before = m.group('before')
        return (before.rstrip() + ', ' if before else '') + ', '.join(parts) + (', ' if m.group('after') else '')
    return _LONG_RUN.sub(spoken, text)


def voice_spelling(normalized):
    """The last step before the voice: text that is right but that the TTS LM says badly.
    Malay and English only: nothing was compared in Chinese or Tamil."""
    if _HAN_CHAR.search(normalized) or re.search('[஀-௿]', normalized):
        return normalized
    for pattern, spelling in _VOICE_SPELLING:
        normalized = pattern.sub(spelling, normalized)
    return run_pauses(normalized)


# "Subramaniam a/l Krishnan": the LLM wrote it out in some names (2026-12-28) and left the rest
# to the TTS LM, which said "a slash l". Written small between two capitalized words it is a
# name; in capitals it may be accounts payable, annual leave or a delivery order, so it needs a
# word that says a name is coming. The rest is left to the LLM.
_PARENT = re.compile(r"(?<=[A-Za-z.'])\s+([aA]/[lLpP]|[sSdD]/[oO])\.?\s+(?=[A-Z])")
_PARENT_WORDS = {'a/l': 'anak lelaki', 'a/p': 'anak perempuan', 's/o': 'son of', 'd/o': 'daughter of'}
_NAME_CUE = re.compile(
    r'(?i)(?<![a-z])(?:names?|nama|encik|en|puan|pn|cik|tuan|mr|mrs|ms|miss|madam|dr|holder|pemegang)(?![a-z])')

_LEDGER_BEFORE = re.compile(r'(?i)(?<![a-z])(?:check|paid|pay|review|open|view|total|your|our|the|semak|bayar|buka|jumlah)$')
_LEDGER_AFTER = re.compile(
    r'(?i)(?:balance|invoice|report|ag(?:e)?ing|ledger|account|payment|department|dept|team|clerk|voucher|statement|'
    r'number|note|baki|invois|laporan|akaun|bayaran|jabatan)s?(?![a-z])')


def parent_words(text, spans=None):
    """"Kavitha a/p Rajendran" -> "Kavitha anak perempuan Rajendran". `spans` as in ic_words."""
    if not text:
        return text

    def spoken(m):
        before = text[:m.start()]
        if not re.search(r"(?:^|[^A-Za-z.'])[A-Z][A-Za-z.']*$", before):
            return m.group(0)
        if _LEDGER_BEFORE.search(before) or _LEDGER_AFTER.match(text, m.end()):
            return m.group(0)
        # the sentence so far: a full stop after an initial or "Mr" does not end it
        sentence = re.split(r'[;!?\n]|(?<=[A-Za-z0-9]{3})(?<!Mrs)\.\s', before)[-1]
        if m.group(1) != m.group(1).lower() and not _NAME_CUE.search(sentence):
            return m.group(0)
        out = _PARENT_WORDS[m.group(1).lower()]
        if spans is not None:
            spans.append(out)
        return f' {out} '
    return _PARENT.sub(spoken, text)


_DIGIT_VALUE = {w: str(i) for words in _DIGITS.values() for i, w in enumerate(words)} | {'oh': '0', 'sifar': '0'}
_DIGIT_CHAIN = re.compile(
    r'(?i)(?<![a-z])(?:{0})(?:[\s,-]+(?:(?:dash|hyphen|slash|sengkang|strip|palang|(?:tanda )?sempang)[\s,-]+)?(?:{0}))*(?![a-z])'.format(
        '|'.join(_DIGIT_VALUE)))


def _digit_parts(chain):
    """A chain of digit words as its comma-separated parts, in digits: ["770110", "14", "1111"]."""
    parts = (''.join(_DIGIT_VALUE.get(w, '') for w in re.findall('[a-z]+', p.lower())) for p in chain.split(','))
    return [p for p in parts if p]


_LONG_GROUPS = re.compile(r'(?<![\d,.])\+?(?:0|60)\d*(?:[ -]\d{2,})+(?![\d,.]\d)')      # a phone the rule did not know


_MULTIPLIER = re.compile(r'(?i)(?<![a-z])(double|triple)[\s\-\u2010-\u2015\u2212]+({}|\d(?![\d.,]\d|\d))(?![a-z])'.format('|'.join(_DIGIT_VALUE)))


def _undouble(text):
    """"double eight" -> "eight eight", "triple-five" -> "five five five"."""
    return _MULTIPLIER.sub(lambda m: ' '.join([m.group(2)] * (2 if m.group(1).lower() == 'double' else 3)), text)


def digits_as_stated(text, normalized):
    """The reply with every digit said: the LLM's own "triple seven" becomes "seven seven seven", whatever
    the caller's prompt says. Only the words of the text itself stay, each as often as it has them."""
    key = lambda m: (m.group(1).lower(), _DIGIT_VALUE.get(m.group(2).lower(), m.group(2)))
    own = [key(m) for m in _MULTIPLIER.finditer(text)]

    def spoken(m):
        if key(m) in own:
            own.remove(key(m))
            return m.group(0)
        return _undouble(m.group(0))
    return _MULTIPLIER.sub(spoken, normalized)


_SHORT_NUMBER = re.compile(r'(?<![\d.,])(?<!RM)(?<!RM )\d{5,8}(?!\d|[.,]\d)')


# a number read as an amount, "fifty five thousand": then it is not read digit by digit
_SCALE_WORD = re.compile(r'(?i)(?<![a-z])(?:(?:twen|thir|for|fif|six|seven|eigh|nine)ty|hundred|thousand|million|billion|puluh|\w*ratus|\w*ribu|\w*juta|bilion)(?![a-z])')


def _equal_runs(text, normalized):
    """The numbers of five to eight digits with four or more equal ones in a row that the reply must
    hand back digit by digit, as {start: (end, digits)}: an equal digit is the one that gets lost. In a
    reply that reads something as an amount only those it clearly reads digit by digit."""
    runs = {}
    chains = ''.join(' ' + ''.join(_digit_parts(m.group(0))) for m in _DIGIT_CHAIN.finditer(normalized))
    for m in _SHORT_NUMBER.finditer(text):
        same = re.search(r'(\d)\1{3,}', m.group(0))
        if same and (not _SCALE_WORD.search(normalized) or same.group(1) * 3 in chains):
            runs[m.start()] = (m.end(), m.group(0))
    return runs


def _long_number_changed(text, normalized):
    """A number of nine digits or more that is read digit by digit (written in digits, or
    already in words) is not in the reply with exactly those digits, or not in the text's order,
    or the reply has a digit next to it that the text does not have there. Shorter numbers with a
    long run of one digit too (_equal_runs)."""
    if _HAN_CHAR.search(normalized):
        return False
    text, normalized = _undouble(text), _undouble(normalized)
    need = _equal_runs(text, normalized)
    for r in (_READ_BACK, _LONG_GROUPS):
        for m in r.finditer(text):
            run = re.sub(r'\D', '', m.group(0))
            if len(run) >= 9 and (run != m.group(0) or not run.endswith('000')):      # a round amount is no read-back
                if len(run) > len(need.get(m.start(), (0, ''))[1]):
                    need[m.start()] = (m.end(), run)
    for m in _DIGIT_CHAIN.finditer(text):
        run = ''.join(_digit_parts(m.group(0)))
        if len(run) >= 9:
            need[m.start()] = (m.end(), run)
    chains = [_digit_parts(m.group(0)) for m in _DIGIT_CHAIN.finditer(normalized)]
    number_after = re.compile(r'[\s,;:&#-]*(?:\d|%s)' % _NUMBER_WORD.pattern.replace('(?i)', ''), re.IGNORECASE)
    number_before = re.compile(r'(?:\d|(?<![a-z])[a-z]+)[\s,;:&#-]*$', re.IGNORECASE)
    at, last_end = (0, 0), 0                         # chain, part: each number after the one before it
    for start, (end, run) in sorted(need.items()):
        if start < last_end:                         # inside a longer one
            continue
        found = next(((c, i, j) for c in range(at[0], len(chains))
                      for i in range(at[1] if c == at[0] else 0, len(chains[c]))
                      for j in range(i + 1, len(chains[c]) + 1) if ''.join(chains[c][i:j]) == run), None)
        if not found:
            return True
        c, i, j = found
        before = number_before.search(text[:start])
        before = before and (before.group(0)[0].isdigit() or _NUMBER_WORD.match(before.group(0)))
        if (j < len(chains[c]) and not number_after.match(text, end)) or (i > (at[1] if c == at[0] else 0) and not before):
            return True
        at, last_end = (c, j), end
    return False


def rejected_reason(text, normalized, prompt=None, keep=(), clocks=(), number_lang=None, postcodes=(), units=(), call=None):
    """Why the LLM's `normalized` reply to `text` must not be spoken, or None if it may.

    `clocks`: the clock_readings() handed to the LLM, each to come back whole.
    `postcodes`: the postcode_readings() handed to the LLM, the same way.
    `units`: the unit_readings() handed to the LLM, (written, [spoken, ...]); one of each
    must come back, also with a caller prompt.
    `number_lang`: number_language(text); 'ms' rejects English number words the text did
    not have.
    `keep`: phrases already spelled out (rules.product_names) that the reply
    must hand back unchanged. Skipped for Tamil (no digit-word list here). With a caller
    `prompt` the keep, Chinese and leftover-digit checks are off, since a prompt may ask for
    exactly that, unless it only says which language the call is in (`call`, prompt_language)."""
    free = prompt and not call
    for _, spoken in units:
        if not any(_clock_kept(normalized, s) for s in spoken):
            return 'unit number changed'
    if not free:
        squashed = ' '.join(normalized.lower().split())
        for k in keep:
            if ' '.join(k.lower().split()) not in squashed:
                return 'spelled-out phrase changed'
    if not prompt:
        for spoken in clocks:
            if not _clock_kept(normalized, spoken):
                return 'clock time changed'
        for spoken in postcodes:
            if not _clock_kept(normalized, spoken):
                return 'postcode changed'
    if re.search('[஀-௿]', text):
        return None
    changed = not free and _long_number_changed(text, normalized)
    if not re.search(r'\d', text):               # an IC is already in words here
        return 'read-back digits changed' if changed else None
    if not re.search(r'\d', normalized) and not _NUMBER_WORD.search(normalized):
        return 'number dropped'
    if _spoken_digits(normalized) + len(re.findall(r'\d', normalized)) < _read_back_digits(text):
        return 'read-back digits dropped'
    if changed:
        return 'read-back digits changed'
    if free:
        return None
    if re.search(r'\d', normalized):
        return 'digits left'
    if call != 'zh' and _HAN_CHAR.search(normalized) and not _CJK_TEXT.search(text):
        return 'Chinese numerals in non-Chinese text'
    if not prompt and number_lang == 'ms' and _english_numbers_added(' '.join((text, *clocks, *postcodes, *(x for _, ss in units for x in ss))), normalized):
        return 'English numbers in Malay text'
    return None


async def llm_normalize(text, base_url=None, api_key=None, model=None, timeout=None,
                        prompt=None, keep=(), context=(), codes=()):
    """Normalize `text` via the OpenAI-compatible endpoint, with the caller's `prompt`
    (see build_messages) if given. `context`: the texts of the call's earlier turns
    (interleave history), for a text whose own words cannot tell its language. Raises LLMNormalizerError on any failure, including a
    reply rejected_reason() refuses (`keep` goes there) and one that does not say `codes`
    (dictation.dictation_words) digit by digit, also with a `prompt`; callers decide whether to fall back
    to the rule-based path."""
    base_url = (OPENAI_BASE_URL if base_url is None else base_url).rstrip('/')
    api_key = OPENAI_API_KEY if api_key is None else api_key
    model = OPENAI_MODEL_NAME if model is None else model
    timeout = OPENAI_TIMEOUT if timeout is None else timeout

    if not base_url or not model:
        raise LLMNormalizerError('OPENAI_BASE_URL / OPENAI_MODEL_NAME not configured')

    payload = {
        'model': model,
        'messages': build_messages(text, prompt, context),
        'temperature': 0,
        # verbalization expands the text (digits -> words); chars overestimate tokens,
        # so this cap is safe.
        'max_tokens': min(4096, 256 + 2 * len(text)),
        'response_format': {'type': 'json_schema', 'json_schema': JSON_SCHEMA},
    }
    headers = {'Content-Type': 'application/json'}
    if api_key:
        headers['Authorization'] = f'Bearer {api_key}'

    try:
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=timeout)
        ) as session:

            async def post(p):
                async with session.post(
                    f'{base_url}/chat/completions', json=p, headers=headers
                ) as r:
                    return r.status, await r.text()

            status, body = await post(payload)
            if status == 400:
                # backend may not support response_format json_schema; retry unconstrained
                logging.warning(
                    f'llm normalizer got 400, retrying without response_format: {body[:200]}'
                )
                payload.pop('response_format')
                status, body = await post(payload)
            if status != 200:
                raise LLMNormalizerError(f'{base_url} returned {status}: {body[:500]}')
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        raise LLMNormalizerError(f'request to {base_url} failed: {e!r}') from e

    try:
        content = json.loads(body)['choices'][0]['message']['content']
    except (ValueError, LookupError, TypeError) as e:
        raise LLMNormalizerError(f'malformed completion response: {body[:500]}') from e

    normalized = parse_normalized(content)
    if normalized is None:
        raise LLMNormalizerError(f'unusable reply from model: {content[:500]!r}')
    normalized = digits_as_stated(text, mail_words(malay_hundreds(text, normalized)))
    # a clock, postcode or unit-number reading handed to the LLM must come back as given
    # (clock_hint, postcode_hint, unit_hint), and Malay numbers in Malay (number_language)
    reason = rejected_reason(text, normalized, prompt, keep, [s for _, s in clock_readings(text)],
                             number_language(text, context),
                             [s for _, s in postcode_readings(text, context)] if not prompt else (),
                             unit_readings(text, context), prompt_language(prompt))
    if not reason and codes and code_changed(codes, normalized):
        reason = 'code not read digit by digit'
    if reason:
        raise LLMNormalizerError(f'rejected reply ({reason}): {normalized[:500]!r}')
    return normalized
