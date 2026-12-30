"""Pauses in a long run of one digit (llm_normalizer.run_pauses): no torch, no network."""
import re

import pytest

from app.llm_normalizer import _DIGITS, run_pauses, voice_spelling

EN, MS = _DIGITS['en'], _DIGITS['ms']


@pytest.mark.parametrize('text, out', [
    ('Please call zero one nine seven seven seven seven seven seven seven for help.',
     'Please call zero one nine, seven seven seven, seven seven seven seven for help.'),
    ('Nombor anda kosong satu dua tujuh tujuh tujuh tujuh tujuh tujuh tujuh, betul?',
     'Nombor anda kosong satu dua, tujuh tujuh tujuh, tujuh tujuh tujuh tujuh, betul?'),
    ('Your account number is one zero five five five five five five four five, correct?',
     'Your account number is one zero, five five five, five five five, four five, correct?'),
    ('It is two two two two two.', 'It is two two, two two two.'),
    ('Six six six six six six six six.', 'Six six six six, six six six six.'),
])
def test_long_run_gets_pauses(text, out):
    assert run_pauses(text) == out
    assert voice_spelling(text) == out


@pytest.mark.parametrize('text', [
    'The last four digits are seven seven seven seven.',            # four are said right as they are
    'Please call zero one nine, seven seven seven, seven seven seven seven for help.',
    'Kosong satu dua, lapan lapan lapan, lapan lapan lapan lapan.',
    'one one-one one one one', 'Someone one one one onerous', 'zero one two three four five six seven', '', 'Hello there.',
    'It is nine ninety nine ninety nine.',
])
def test_everything_else_is_left_alone(text):
    assert run_pauses(text) == text


@pytest.mark.parametrize('words', [EN, MS])
@pytest.mark.parametrize('n', range(1, 25))
def test_digits_never_change(words, n):
    for d in range(10):
        for around in ('%s', 'zero %s', '%s nine', 'satu dua %s tiga', 'Is it %s?'):
            text = around % ' '.join([words[d]] * n)
            out = run_pauses(text)
            assert out.replace(',', '') == text.replace(',', '')
            assert run_pauses(out) == out
            if n >= 5:
                assert max(len(x.split()) for x in re.findall(rf'{words[d]}(?: {words[d]})*', out)) <= 4
