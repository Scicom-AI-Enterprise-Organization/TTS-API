"""The rules and reply checks when the caller's `prompt` only says which language the call is in: a
voice agent sends one with every request. No GPU, no network."""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest

from app.llm_normalizer import (code_words, date_words, fallback_language, ic_words, phone_words, prompt_language, rejected_reason)

EN = 'This is a phone call in English with a customer. Say every number in English words, never in Malay or Chinese.'
MS = 'This is a phone call in Malay with a customer. Say every number in Malay words, never in English or Chinese.'
ZH = 'This is a phone call in Mandarin with a customer. Say every number in Mandarin, never in English or Malay.'


@pytest.mark.parametrize('prompt, lang', [
    (EN, 'en'), (MS, 'ms'), (ZH, 'zh'), ('A call in Chinese.', 'zh'), (None, None), ('', None),
    ('normalize this in Malay', None), ('please spell one by one in en', None), ('English call', None),
    ('this is a postcode, normalize it in chinese', None),
])
def test_prompt_language(prompt, lang):
    assert prompt_language(prompt) == lang


def test_the_call_decides_the_language_of_the_rules():
    ic = 'Your IC is 770110-14-1111, correct?'
    assert 'seven seven zero one one zero, one four, one one one one' in ic_words(ic, (), None, 'en')
    assert 'tujuh tujuh kosong satu satu kosong, satu empat, satu satu satu satu' in ic_words(ic, (), None, 'ms')
    assert phone_words('Call 019-2222 2222.', (), None, 'ms') == 'Call kosong satu sembilan, dua dua dua dua, dua dua dua dua.'
    assert date_words('Due on 03/04/2027.', (), 'ms') == 'Due on 3 April 2027.'
    assert fallback_language('Your fee is 5.', (), 'ms') == 'ms'
    assert fallback_language('费用是5', (), 'en') is None


IC_TEXT = 'Your IC is seven seven zero one one zero, one four, one one one one, fee RM5.'
IC_KEEP = ['seven seven zero one one zero, one four, one one one one']


@pytest.mark.parametrize('reply, reason', [
    (IC_TEXT.replace('RM5', 'five ringgit'), None),
    (IC_TEXT.replace(', one four, ', ' dash one four dash ').replace('RM5', 'five ringgit'), 'spelled-out phrase changed'),
    (IC_TEXT, 'digits left'),
])
def test_reply_checks_hold_with_a_call_prompt(reply, reason):
    assert rejected_reason(IC_TEXT, reply, EN, IC_KEEP, call='en') == reason
    assert rejected_reason(IC_TEXT, reply, 'Say the dashes in the IC.', IC_KEEP) is None      # the caller's to decide


def test_codes_in_words():
    text = 'Akaun berakhir 1 0 1 6 atau 1 8 3 5, tingkat 2 3.'
    assert code_words(text, ['1016', '1835'], 'ms') == \
        'Akaun berakhir satu kosong satu enam atau satu lapan tiga lima, tingkat 2 3.'
    assert code_words(text, ['1016'], 'zh') == code_words(text, [], 'ms') == code_words(text, ['1016'], None) == text


def test_long_number_and_chinese_numerals_with_a_call_prompt():
    text = 'Your order is 2401023344556.'
    right = 'Your order is two four zero one zero two three three four four five five six.'
    assert rejected_reason(text, right, EN, call='en') is None
    assert rejected_reason(text, right.replace('five five', 'five five five'), EN, call='en') == 'read-back digits changed'
    assert rejected_reason('Is it 5?', 'Is it 五?', EN, call='en') == 'Chinese numerals in non-Chinese text'
    assert rejected_reason('Is it 5?', 'Is it 五?', ZH, call='zh') is None
