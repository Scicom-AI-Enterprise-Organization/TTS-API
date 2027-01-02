"""Codes, spelled letters and symbols, written so that the LLM normalizer cannot misread them.

Testers of a voicebot reported (2026-12): the last digits of an account read in pairs ("sixty-nine
thirty-seven"), 116 read "eleven six", an address spelled "h-e-l-p palang u-n-i-f-i titik c-o-m",
and "_" not said. Reproduced on production, 6 of 6 each. The causes:

- The voice agent sends one caller `prompt` with every request, and it says that a house number is
  read in pairs. A number with no label next to it ("Is it 6937?") was read that way too. With a
  label ("ending with 6937") it was right, and so it was without the prompt.
- "h-e-l-p" had its dashes read out, "1-1-6" too, and "palang" / "titik" are the agent's own words.
- "aina_88" lost its underscore, and in Malay text a lone "_" stayed, which no voice can say.

dictation_words() rewrites these before the LLM is asked, without choosing a language: digits stay
digits, one at a time ("6 9 3 7"), and "at", "dot" and "underscore" are said in Malay calls too.
code_changed() then checks that the reply has every such code digit by digit. Chinese and Tamil
text is left alone. Imports nothing heavy, so the tests run anywhere.
"""

import re

_OTHER_SCRIPT = re.compile('[㐀-䶿一-鿿豈-﫿஀-௿]')
_ADDRESS = (r'house|unit|lot|block|blok|address|alamat|rumah|jalan|jln|street|road|taman|lorong|floor|tingkat|'
            r'postcode|poskod')
_ADDRESS_RE = re.compile(rf'(?i)(?<![a-z])(?:{_ADDRESS})(?![a-z])')

# --- letters and digits spelled with dashes: h-e-l-p, 1-1-6
_SPELLED = re.compile(r'(?<![\w-])[A-Za-z0-9](?:-[A-Za-z0-9]){2,}(?![\w-])')
_PAIR = re.compile(r'(?<![\w-])([A-Za-z0-9])-([A-Za-z0-9])(?![\w-])')      # "m-y", "8-8" next to a spelled run
_CONNECTOR = r'(?:@|\.|_|(?<![A-Za-z])(?:at|dot|titik|palang|alias|underscore|dash)(?![A-Za-z]))'

# --- an email address dictated in words or letters
_LABEL = r'(?:(?<![A-Za-z0-9])[A-Za-z0-9](?: [A-Za-z0-9])+(?![A-Za-z0-9])|(?<![A-Za-z0-9])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)'
_AT = r'(?:\s*@\s*|,?\s+(?:at|palang|alias),?\s+)'
_DOT = r'(?:\s*\.\s*|,?\s+(?:dot|titik),?\s+)'
_TLDS = 'com net org edu gov my sg biz info io co'.split()
_TLD = '(?:' + '|'.join(['|'.join(_TLDS)] + [' '.join(t) for t in _TLDS]) + ')'
_DICTATED = re.compile(rf'(?i)({_LABEL})({_AT})({_LABEL}(?:{_DOT}{_LABEL})*?)((?:{_DOT}{_TLD}(?![A-Za-z0-9-])(?! [a-z0-9](?![a-z0-9])))+)')
_WRITTEN = re.compile(r'\S+@\S+')
# a public address that is always said in words, however the agent spelled it
_IN_WORDS = {'help@unifi.com.my': 'help at unifi dot com dot my'}

# --- a token with an underscore (a user id, an email), and a login with a dot in it
_UNDERSCORED = re.compile(r'(?<![\w@.+-])(?=[\w.+-]*(?<!_)_(?!_))[A-Za-z0-9_](?:[\w.+-]*\w)?(?:@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*)?(?![\w@])')
# a login at a provider with no domain ending: "aina88@unifi" gained a "dot com" 18 times in 20
_AT_LOGIN = re.compile(r'(?<![\w@.+-])[A-Za-z0-9][\w.+-]*@[A-Za-z0-9-]+(?![\w@-])(?!\.\w)')
_LONE_DOT = re.compile(r'(?i)(?:(?<=\ba )|(?<=\bthe )|(?<=\bor )|(?<=\batau )|(?<=\bdan )|(?<=\band )|(?<=\bsimbol )|(?<=\bsymbol ))\.(?=\s+\S|\s*$)')
_LONE = re.compile(r'(?<![^\s"\'(])_(?![^\s"\'),.?!])')
_LOGIN = re.compile(r'(?i)(?<![a-z])((?:login|log in|username|user ?name|user id|id pengguna|nama pengguna)(?: (?:id|name|is|ialah|adalah|anda|awak|puan|encik|you have|now))*:? )'
                    r'(?=[a-z0-9.]*[a-z])([a-z0-9]+(?:\.[a-z0-9]+)+)(?![\w@/-])')

# --- a slash in a menu or button name: "View/Pay Bill" stayed "/" 8 times in 8 with an agent's prompt, and
# the voice said it as it liked. A name: Capitalized/Capitalized, in quotes, after a word like "tap", or with
# a capitalized word after it. "and/or", "cash/card", units, dates, fractions and web addresses are not.
_MENU_SLASH = re.compile(r'(?<![\w./@:&-])[A-Z][a-z]+(?:/[A-Z][a-z]+)+(?![\w/@-])(?!\.\w)')
_MENU_CUE = re.compile(r'(?i)(?<![a-z])(?:tap|press|click|select|choose|open|go to|menu|button|tab|screen|section|page|'
                       r'tekan|klik|pilih|buka|pergi ke|butang|skrin|bahagian|halaman)(?![a-z])')
_DAY_OR_MONTH = re.compile(r'(?i)(?:mon|tue|wed|thu|fri|sat|sun|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|isnin|selasa|rabu|'
                           r'khamis|jumaat|sabtu|ahad|mac|mei|ogos|okt|dis)[a-z]*')

# --- a number with nothing around it that says what it is
_NUMBER = re.compile(r'(?<![\w.,/@#%+&=:$-])(?<!\d )\d{3,8}(?![\w/@%-])(?![.,:]\d)(?! \d)')    # not a phone's last group
_SENTENCE_END = re.compile(r'((?<=[.?!;])(?<!\b[Nn]o\.)(?<!\b[DMdm]r\.)(?<!\bref\.)(?<!\bacc\.)\s+)')
# ... and one that is called the last digits of something. With the agent's prompt "We have 6937 as
# the last four digits" was still read in pairs 1 time in 6.
_ENDING = re.compile(r'(?i)(?<![a-z])(?:ending|ends|berakhir)(?: (?:with|in|dengan))? (?:[a-z0-9]{3,8}(?:,? (?:and|or|dan|atau) |, ))*$')
_ENDING_WORD = re.compile('(?i)ending|ends|berakhir')
_LAST_DIGITS = re.compile(r'(?i)(?<![a-z])(?:last|final)(?: \w+)? digits?(?![a-z])|(?<![a-z])digit(?: yang)? terakhir(?![a-z])')
_FILLER = frozenset('''
okay ok okey alright right yes yeah no sorry thanks thank you so and or then just to confirm is it was that this the a
correct number did we get have heard hear got said say i me let repeat again please sir madam
baik ya betul tak ke kah tidak maaf terima kasih jadi dan atau adakah ia itu ini ialah adalah nombor nombornya saya kami
dengar sebut ulang semula sekali lagi puan encik cik tuan anda awak kan untuk sahkan pengesahan
mean meant which one last final part end yang mana maksudkan maksud bahagian akhir hujung
zero one two three four five six seven eight nine double triple
kosong sifar satu dua tiga empat lima enam tujuh lapan sembilan
'''.split())
_CUE = re.compile(
    r'(?i)(?<![a-z])(?:(?P<code>digits?|ending|ends|berakhir|terakhir|accounts?|akaun|ic|nric|mykad|otp|tac|pin|codes?|kod|'
    r'phone|telephone|telefon|mobile|bimbit|orders?|pesanan|reference|rujukan|ticket|tiket|reports?|laporan|serial|siri)|'
    rf'(?P<other>{_ADDRESS}|ringgit|rm|sen|balance|baki|amount|jumlah|price|harga|how many|how much|berapa banyak|years?|tahun|'
    r'mbps|gb|percent|peratus))(?![a-z])')
_DIGIT_BY_DIGIT = re.compile(r'(?i)digit[ -]by[ -]digit')


_MAYBE_AMOUNT = re.compile(r'(?:19[5-9]|20[0-4])\d|\d*00')        # a year or a round number


# With an agent's prompt a number in a longer sentence was read in pairs too: "I could not find 5111 in
# our records" -> "fifty one eleven", 10 times in 10. There a number of four digits or more is a code
# unless the sentence says otherwise: an amount, a count ("5111 customers"), a time, an address.
_QUANTITY = re.compile(
    r'(?i)(?<![a-z])(?:total|sum|cost|costs|fee|fees|caj|yuran|usage|used|guna|points?|mata|worth|bernilai|sebanyak|about|around|over|under|nearly|'
    r'almost|than|up to|sekitar|kira-kira|hampir|lebih|kurang|at|by|before|after|until|since|pukul|jam|sebelum|selepas|hingga|sejak|'
    r'pay|paid|bayar|dibayar|charged?|dicaj|owe|refund|channel|saluran|page|muka surat|model)(?: \w+)?$')
_AFTER_CODE = re.compile(
    r'(?i)\s*(?:$|[,.;?!"\')]|(?:in|on|for|from|with|as|is|was|and|or|to|again|please|right|correct|here|under|'
    r'dalam|pada|untuk|dari|daripada|dengan|sebagai|ialah|adalah|dan|atau|ya|betul|kan|di|ini|itu|tadi|semula|lagi|tidak|tak)(?![a-z]))')
_CLOCK = re.compile(r'(?:[01]\d|2[0-3])[0-5]\d')
_CLOCK_CUE = re.compile(r"(?i)(?<![a-z])(?:pukul|jam|time|masa|waktu|hours?|hrs|o'clock|flight|penerbangan|berlepas|tiba|depart\w*|arriv\w*|appointment|temu janji|slot)(?![a-z])")
# A number that its own sentence calls a code: "your code is 10000", "nombor rujukan anda 2024", "1500 is your PIN".
# A round number or a year was left to the LLM, which may take it for an amount. With an agent's prompt it read 191 of
# 192 digit by digit, and the last lost a digit (1028834000) that no check could see, because a long number that ends
# in 000 may be an amount; without a prompt it read 18 of 48 as an amount ("two thousand"). Live, 2027-01-02. Only
# words that name a code count: "ticket", "order" and "account" need "number" with them ("the ticket is 300").
_NO = r'(?:numbers?|no\.?|num|id)'
_KIND = r'(?:accounts?|akaun|ticket|tiket|reference|rujukan|ref|orders?|pesanan|serial|siri|case|kes|reports?|laporan|tracking|booking|tempahan|invoice|invois|customer|pelanggan)'
_CODE_NAME = rf'(?:(?:{_KIND} )?(?:codes?|kod)(?: (?:pos|pengesahan|rujukan|promosi|keselamatan))?|otp|tac|pin|(?:one[- ]time )?password|kata laluan|{_KIND} {_NO}|(?:nombor|no\.?|id) {_KIND})'
_CODE_BEFORE = re.compile(
    rf'(?i)(?<![a-z-]){_CODE_NAME}(?:nya)?(?P<link>[:,]|(?: (?:number|no\.?|is|was|as|ialah|adalah|iaitu|anda|awak|encik|puan|cik|tuan|saya|'
    r'you|we|i|me|have|gave|sent|entered|beri|berikan|hantar|masukkan|ini|itu|tadi|yang|that)){1,6}:?)? ?$')
_CODE_BEHIND = re.compile(rf'(?i) (?:is|was|ialah|adalah) (?:(?:your|the|my|our) )?(?:[a-z]+ )?{_CODE_NAME}(?![a-z-])'
                          r'(?P<rest>(?: (?:anda|awak|encik|puan|cik|tuan|saya|ini|itu|now|today|sekarang|here|okay|ok|ya|right|betul|kan))*)(?= ?(?:$|[,.;:?!"\')]))')
_CODE_GOES_ON = re.compile(r'(?i) (?:sah|telah|sudah|akan|hanya|expires|has|will|which|that|yang|but|tetapi|so|jadi|if|when|while|because|valid|only|'
                           r'jika|kalau|apabila|bila|kerana|sebab|seperti|supaya)(?![a-z])')
_CODE_BEHIND_ON = re.compile(_CODE_BEHIND.pattern.split('(?P<rest>')[0] + '(?:' + _CODE_GOES_ON.pattern[4:] + '| (?:and|dan|in|dalam|on|pada|to|untuk masuk)(?![a-z]))')
_COUNTED = re.compile(r'(?i) ?(?:ringgit|sen|dollars?|points?|mata|customers?|pelanggan|users?|pengguna|units?|people|orang|times|kali|views?|'
                      r'million|billion|juta|bilion|ribu|thousand)(?![a-z])')
_RANGE = re.compile(r'(?i) ?(?:to|until|hingga|sampai|ke|-|–) ?(?:RM ?)?\d')
_CLAUSE = re.compile(r'(?i)[,;:.?!]\s|(?<![a-z])(?:and|but|so|dan|tetapi|jadi)(?![a-z])')
_PRICE_OF = re.compile(r'(?i)(?<![a-z])(?:prices?|costs?|fees?|harga|caj|yuran|amount|jumlah|total|bilangan|number of|how many|berapa|nilai|value) ?$')
# "Your outstanding amount for this account number is 1028834000": the amount is what the number is, the label only says whose.
_AMOUNT_FOR = re.compile(r'(?i)(?<![a-z])(?:amount|balance|bill|payment|refund|fees?|charges?|total|cost|price|deposit|debt|jumlah|baki|bil|bayaran|'
                         r'tunggakan|caj|yuran|harga|kos|nilai)(?: [a-z]+){0,2} (?:for|of|on|in|under|to|bagi|untuk|pada|dalam|di bawah)(?![a-z])')
# What may come before the label in its clause. In "the refund for this booking number is 1500" and "the last time you changed
# your PIN was 2024" the number belongs to the refund and the time, and no list of such nouns is ever complete: so the clause
# has to be about the code, with nothing in front of it but these. Anything else is left to the LLM, as before.
_OPENER = _FILLER | frozenset('''
your my our his her their new old temporary current latest first second next other same full secret here there here's it's that's i've we've
code kod verification security promo promotion activation confirmation redemption voucher access reset digit digits sms email system
four five six three two one okey oh ah hi hello well now actually found see check read spell give note
ni tu baru lama sementara semasa terkini pertama kedua penuh rahsia berikut punya milik ada jumpa semak catat boleh
'''.split())
_LONG_NUMBER = re.compile(_NUMBER.pattern.replace('{3,8}', '{3,16}'))


def _labelled(m):
    """Does the sentence itself call the number of match `m` a code?"""
    long = len(m.group(0)) > 8
    if long and not m.group(0).endswith('000'):
        return False                            # the reply check has these
    before, text, end = m.string[:m.start()], m.string, m.end()
    if _RANGE.match(text, end):
        return False                            # "120 to 180 seconds"
    label = _CODE_BEFORE.search(before)
    behind = not label and (_CODE_BEHIND.match(text, end) or _CODE_BEHIND_ON.match(text, end))
    if not label and not behind:
        return False
    subject = _CLAUSE.split(before[:label.start()] if label else before)[-1]
    if label and long:
        named = re.search(r'(?i) (?:is|was|ialah|adalah|iaitu)(?![a-z])', label.group('link') or '')
        return not (_COUNTED.match(text, end) or named and _AMOUNT_FOR.search(subject))
    if behind or label.group('link'):
        if not all(w in _OPENER for w in re.findall(r"[a-z0-9']+", subject.lower())):
            return False
    elif _PRICE_OF.search(subject):
        return False                            # "harga kod 300"; "the refund for order number 2000" names the order
    return bool(behind or _AFTER_CODE.match(text, end) or _CODE_GOES_ON.match(text, end))


def _in_order(text, codes):
    """`codes` in the order `text` says them: each pass of dictation_words() adds its own at the end."""
    free, found = text, []
    for code in sorted(codes, key=len, reverse=True):
        m = re.search(rf'(?<![^\W_])(?<!\d ){" ".join(code)}(?![^\W_])(?! \d)', free) or re.search(rf'(?<![^\W_]){" ".join(code)}(?![^\W_])', free)
        if not m:
            return list(codes)
        found.append((m.start(), code))
        free = free[:m.start()] + '|' * len(m.group(0)) + free[m.end():]
    return [code for _, code in sorted(found)]


_TWO_PAIRS = re.compile(r'(?<![\w.,/:-])(\d\d)-(\d\d)(?![\w/:-])(?!\.\d)')         # "Okay, 53-63."


def _says_code(turns):
    """Does the newest cue in `turns` (oldest first) speak of a code?"""
    for turn in reversed(turns):
        cues = list(_CUE.finditer(turn or ''))
        if cues:
            return bool(cues[-1].group('code'))
    return False


def _is_code(number, turns, others=()):
    """Is an unlabelled `number` a code? The newest cue in `turns` (oldest first) decides. With no
    cue at all it is, except a round number or a year, which may be an amount or a date; next to a
    number of the same length that is neither (`others`: "2625 or 2024?") it is a code as well."""
    for turn in reversed(turns):
        cues = list(_CUE.finditer(turn or ''))
        if cues:
            return bool(cues[-1].group('code'))
    return not _MAYBE_AMOUNT.fullmatch(number) or any(
        len(o) == len(number) and not _MAYBE_AMOUNT.fullmatch(o) for o in others)


def _spaced(digits, codes):
    codes.append(digits)
    return ' '.join(digits)


def _spell_token(token, codes):
    """'siti.nur_88@yahoo.com' -> 'siti dot nur underscore 8 8 at yahoo dot com'."""
    token = re.sub(r'\d+', lambda m: f' {_spaced(m.group(0), codes)} ', token)
    for symbol, word in (('_', 'underscore'), ('.', 'dot'), ('@', 'at'), ('-', 'dash'), ('+', 'plus')):
        token = token.replace(symbol, f' {word} ')
    return ' '.join(token.split())


def _dictated(m):
    local, at, domain, tld = m.groups()
    if _WRITTEN.fullmatch(m.group(0)):
        return m.group(0)                       # an ordinary address: the LLM reads it right
    names = [''.join(x.split()) for x in re.split(rf'(?i){_DOT}', domain + tld) if x]
    whole = f"{''.join(local.split())}@{'.'.join(names)}".lower()
    before = m.string[:m.start()].rstrip()
    if whole in _IN_WORDS and not re.search(r'(?i)(?:[._-]|(?<![a-z])(?:dot|titik|underscore|dash))$', before):
        return _IN_WORDS[whole]
    domain = re.sub(rf'(?i){_DOT}', ' dot ', domain)
    tld = ''.join(f" dot {''.join(x.split())}" for x in re.split(rf'(?i){_DOT}', tld) if x)
    return f'{local} at {domain}{tld}'


def _menu_slash(m):
    if any(_DAY_OR_MONTH.fullmatch(p) for p in m.group(0).split('/')):
        return m.group(0)
    before, after = re.split(r'[.?!;]\s', m.string[:m.start()])[-1], m.string[m.end():]
    if not (before[-1:] in '"\'“‘' and before or _MENU_CUE.search(before) or re.match(r' [A-Z][a-z]', after)):
        return m.group(0)
    return m.group(0) if _ADDRESS_RE.search(m.string) else m.group(0).replace('/', ' slash ')


def dictation_words(text, context=(), codes=None, prompt=None):
    """`text` with codes, spelled letters and symbols written the way they are said (module
    docstring). `context`: the call's earlier turns, oldest first. Every digit run spelled here is
    appended to the list `codes`, for code_changed(). With a caller `prompt` an unlabelled number is
    only touched when the prompt itself has codes read digit by digit: one that says "this is a
    price" is the caller's to decide."""
    if not text or _OTHER_SCRIPT.search(text):
        return text
    codes = codes if codes is not None else []

    def spelled(m):
        run = m.group(0).replace('-', '')
        if run.isdigit():
            if _ADDRESS_RE.search(text):
                return m.group(0)               # 3-1-6, Jalan ...: a unit number, its dashes are said
            codes.append(run)
        else:
            codes.extend(re.findall(r'\d+', run))
        return ' '.join(run)

    spelling = any(re.search('[A-Za-z]', m.group(0)) for m in _SPELLED.finditer(text))
    if spelling:
        def pair(m):
            near = (re.search(rf'(?i){_CONNECTOR},?\s*$', text[:m.start()])
                    or re.match(rf'(?i),?\s*{_CONNECTOR}\s*\S', text[m.end():]))
            if not near:
                return m.group(0)
            if (m.group(1) + m.group(2)).isdigit():
                codes.append(m.group(1) + m.group(2))
            return f'{m.group(1)} {m.group(2)}'
        text = _PAIR.sub(pair, text)
    text = _SPELLED.sub(spelled, text)
    text = _DICTATED.sub(_dictated, text)
    text = _UNDERSCORED.sub(lambda m: _spell_token(m.group(0), codes) if m.group(0) != '_' else 'underscore', text)
    text = _AT_LOGIN.sub(lambda m: _spell_token(m.group(0), codes), text)
    text = _LONE.sub('underscore', text)
    text = _LONE_DOT.sub('dot', text)
    text = _LOGIN.sub(lambda m: m.group(1) + _spell_token(m.group(2), codes), text)

    text = _MENU_SLASH.sub(_menu_slash, text)

    if prompt and not _DIGIT_BY_DIGIT.search(prompt):
        return text
    parts, turns = _SENTENCE_END.split(text), list(context or ())
    for i, part in enumerate(parts):
        words = re.findall(r"[a-z']+", part.lower())
        bare = part.strip() and all(w in _FILLER for w in words)
        others = _NUMBER.findall(part)
        last = _LAST_DIGITS.search(part) and not any(m.group('other') for m in _CUE.finditer(part))

        def number(m):
            if _labelled(m):
                return _spaced(m.group(0), codes)
            if len(m.group(0)) > 8:
                return m.group(0)
            ending = _ENDING.search(m.string[:m.start()])
            if ending and _MAYBE_AMOUNT.fullmatch(m.group(0)) and not any(
                    c.group('code') and not _ENDING_WORD.fullmatch(c.group('code')) for c in _CUE.finditer(part)):
                ending = None                   # "the offer ends in 2027"
            wide = (prompt and len(m.group(0)) > 3 and not any(c.group('other') for c in _CUE.finditer(part))
                    and not (_CLOCK.fullmatch(m.group(0)) and _CLOCK_CUE.search(part))
                    and _AFTER_CODE.match(m.string, m.end()) and not _QUANTITY.search(m.string[:m.start()].rstrip()))
            if last or ending or (bare or wide) and _is_code(m.group(0), turns, others):
                return _spaced(m.group(0), codes)
            return m.group(0)
        parts[i] = _LONG_NUMBER.sub(number, part)
        if bare and _says_code(turns):
            parts[i] = _TWO_PAIRS.sub(lambda m: _spaced(m.group(1) + m.group(2), codes), parts[i])
        turns.append(part)
    text = ''.join(parts)
    codes[:] = _in_order(text, codes)
    return text


_VALUE = {w: str(i % 10) for i, w in enumerate(
    'zero one two three four five six seven eight nine kosong satu dua tiga empat lima enam tujuh lapan sembilan'.split())}
_VALUE.update({'oh': '0', 'sifar': '0', '零': '0', '〇': '0'}, **{c: str(i) for i, c in enumerate('一二三四五六七八九', 1)})


def code_changed(codes, normalized):
    """True when the reply does not say every one of `codes` digit by digit ("sixty nine thirty
    seven" for 6937, a digit lost or said twice, two digits swapped)."""
    said, times = [], 1
    for w in re.findall(r'[a-z]+|\d|[零〇一二三四五六七八九]|[^\W\d_]', normalized.lower()):
        if w in ('double', 'triple'):
            times = 2 if w == 'double' else 3
            continue
        said.append((_VALUE.get(w) or (w if w.isdigit() else '|')) * times)
        times = 1
    said, end = ''.join(said), 0
    for code, after in zip(codes, [*codes[1:], None]):
        at = said.find(code, end)
        # one equal digit too many on either side ("55555" said with six fives), unless it is the code next to it
        while at >= 0 and ((at > end and said[at - 1] == code[0])
                           or (said[at + len(code):at + len(code) + 1] == code[-1]
                               and not (after and said.startswith(after, at + len(code))))):
            at = said.find(code, at + 1)
        if at < 0:
            return True
        end = at + len(code)
    return False
