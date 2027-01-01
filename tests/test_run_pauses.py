"""Pauses in a long run of one digit (llm_normalizer.run_pauses): no torch, no network."""
import re

import pytest

from app.llm_normalizer import _DIGITS, run_pauses, voice_spelling

EN, MS = _DIGITS['en'], _DIGITS['ms']


@pytest.mark.parametrize('text, out', [
    ('Please call zero one nine seven seven seven seven seven seven seven for help.',
     'Please call zero one nine, triple seven, double seven, double seven for help.'),
    ('Nombor anda kosong satu dua tujuh tujuh tujuh tujuh tujuh tujuh tujuh, betul?',
     'Nombor anda kosong satu dua, triple tujuh, double tujuh, double tujuh, betul?'),
    ('Your account number is one zero five five five five five five four five, correct?',
     'Your account number is one zero, triple five, triple five, four five, correct?'),
    ('It is two two two two two.', 'It is triple two, double two.'),
    ('Six six six six six six six six.', 'Triple six, triple six, double six.'),
    ('Lima lima lima lima lima.', 'Triple lima, double lima.'),
    # a phone number arrives already in groups
    ('Please call zero one nine, seven seven seven, seven seven seven seven for help.',
     'Please call zero one nine, triple seven, double seven, double seven for help.'),
    ('Is it zero one nine, two two two two, two two two two?', 'Is it zero one nine, triple two, triple two, double two?'),
    ('Kosong satu dua, lapan lapan lapan, lapan lapan lapan lapan.', 'Kosong satu dua, triple lapan, double lapan, double lapan.'),
    ('Nombor akaun sifar sifar sifar sifar sifar sifar.', 'Nombor akaun triple sifar, triple sifar.'),
    ('It is zero one seven, seven seven seven, seven seven seven seven.', 'It is zero one seven, triple seven, double seven, double seven.'),
])
def test_long_run_gets_pauses(text, out):
    assert run_pauses(text) == out
    assert voice_spelling(text) == out


@pytest.mark.parametrize('text', [
    'The last four digits are seven seven seven seven.',            # four are said right as they are
    'Please call zero one nine, triple seven, double seven, double seven for help.',
    'one one zero one zero one, one one, one one one one',           # an IC keeps its parts
    'zero one seven seven seven, seven seven seven seven',            # not whole groups
    'seven seven seven, seven seven seven one',
    'satu satu kosong satu kosong satu, satu satu, satu satu satu satu',      # an IC keeps its parts
    'Empat digit terakhir ialah tujuh tujuh tujuh tujuh.',
    'one one-one one one one', 'Someone one one one onerous', 'zero one two three four five six seven', '', 'Hello there.',
    'It is nine ninety nine ninety nine.',
])
def test_everything_else_is_left_alone(text):
    assert run_pauses(text) == text


def plain(text):
    """Every digit as one word, no commas."""
    text = re.sub(r'(?i)(double|triple) (\w+)', lambda m: ' '.join([m.group(2)] * (2 if m.group(1).lower() == 'double' else 3)), text)
    return text.replace(',', '')


@pytest.mark.parametrize('words', [EN, MS])
@pytest.mark.parametrize('n', range(1, 25))
def test_digits_never_change(words, n):
    for d in range(10):
        for around in ('%s', 'zero %s', '%s nine', 'satu dua %s tiga', 'Is it %s?'):
            for cut in {0, 3, n // 2}:
                run = [words[d]] * n
                text = around % (', '.join(' '.join(x) for x in (run[:cut], run[cut:]) if x))
                out = run_pauses(text)
                assert plain(out) == plain(text)
                assert run_pauses(out) == out
                if n >= 5 and cut in (0, n):
                    assert max(len(x.split()) for x in re.findall(rf'{words[d]}(?: {words[d]})*', out)) <= 4
                    assert 'triple' in out
