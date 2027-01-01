"""Pauses in a long run of one digit (llm_normalizer.run_pauses): no torch, no network."""
import re

import pytest

from app.llm_normalizer import _DIGITS, digits_as_stated, rejected_reason, run_pauses, voice_spelling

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
    ('Lima lima lima lima lima.', 'Lima lima, lima lima lima.'),
])
def test_long_run_gets_pauses(text, out):
    assert run_pauses(text) == out
    assert voice_spelling(text) == out


@pytest.mark.parametrize('text', [
    'The last four digits are seven seven seven seven.',            # four are said right as they are
    'Please call zero one nine, seven seven seven, seven seven seven seven for help.',      # a phone arrives in groups
    'Is it zero one nine, two two two two, two two two two?',
    'one one zero one zero one, one one, one one one one',           # an IC keeps its parts
    'zero one seven seven seven, seven seven seven seven',            # not whole groups
    'seven seven seven, seven seven seven one',
    'Kosong satu dua, lapan lapan lapan, lapan lapan lapan lapan.',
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
                    assert 'triple' not in out and 'double' not in out


@pytest.mark.parametrize('text, reply, out', [
    ('Your reference number is 777777777.', 'Your reference number is triple seven, triple seven, triple seven.',
     'Your reference number is seven seven seven, seven seven seven, seven seven seven.'),
    ('Kod anda 77555.', 'Kod anda double-tujuh Triple lima.', 'Kod anda tujuh tujuh lima lima lima.'),
    ('Code 88.', 'Code double 8.', 'Code 8 8.'),
    ('Double up your data, code 777.', 'Double up your data, code triple seven.', 'Double up your data, code seven seven seven.'),
    ('www.example.com', 'triple w dot example dot com', 'triple w dot example dot com'),
    ('A double room for 2.', 'A double room for two.', 'A double room for two.'),
    ('The Double 11.11 sale', 'The Double 11.11 sale', 'The Double 11.11 sale'),
    ('Code 55555.', 'Code triple\u2011five double\u2011five.', 'Code five five five five five.'),
    ('You said double seven, code 888.', 'You said double seven, code triple eight.', 'You said double seven, code eight eight eight.'),
    ('You said double seven, 77.', 'You said double seven, double seven.', 'You said double seven, seven seven.'),
    ('You said double seven, 8?', 'You said double seven, eight?', 'You said double seven, eight?'),      # the text's own words
])
def test_llm_shorthand_becomes_digits(text, reply, out):
    assert digits_as_stated(text, reply) == out


@pytest.mark.parametrize('text, reply, bad', [
    ('Your code is 55555.', 'Your code is five five five five.', True),
    ('Your code is 55555.', 'Your code is five five five five five five.', True),
    ('Your code is 55555.', 'Your code is five five, five five five.', False),
    ('Your code is 55555.', 'Your code is five five.', True),
    ('Your security code is 55555.', 'Your security code is five five.', True),
    ('Your loyalty number is 55555.', 'Your loyalty number is five five six five five.', True),
    ('Your code is 55555.', 'Your code is five five six five five.', True),
    ('Your code is 55555.', 'Your code is five five five five five six.', True),
    ('Your codes are 55555 and 55555.', 'Your codes are five five five five five.', True),
    ('Your codes are 55555 and 55555.', 'Your codes are five five five five five and five five five five five.', False),
    ('Your code is 10000.', 'Your code is one zero zero zero.', True),
    ('Your code is 10000.', 'Your code is one zero zero zero zero.', False),
    ('Your code is 10000.', 'Your code is ten thousand.', False),
    ('Your code is 55555, bill 100.', 'Your code is five five five five five, bill one hundred.', False),
    ('Nombor anda 77777777.', 'Nombor anda tujuh tujuh tujuh tujuh tujuh tujuh tujuh satu.', True),
    ('Nombor anda 0012222.', 'Nombor anda kosong kosong satu dua dua dua dua.', False),
    ('Nombor anda 0012222.', 'Nombor anda kosong kosong satu dua dua dua.', True),
    ('There are 55555 users.', 'There are fifty five thousand five hundred fifty five users.', False),
    ('It costs RM55555.', 'It costs fifty five thousand five hundred fifty five ringgit.', False),
    ('About 100000 users.', 'About one hundred thousand users.', False),
])
def test_equal_digits_lost_by_the_llm_are_rejected(text, reply, bad):
    assert (rejected_reason(text, reply) is not None) == bad
