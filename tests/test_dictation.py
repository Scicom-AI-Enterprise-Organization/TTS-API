"""Codes, spelled letters and symbols (app/dictation.py). No GPU, no network:

    uv run --with aiohttp --with pytest pytest tests/test_dictation.py -v
"""

import asyncio
import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest

from app import llm_normalizer
from app.dictation import code_changed, dictation_words
from app.spoken_normalizer import normalize as spoken_normalize

# what a voice agent sends with every request of a call
PROMPT = ('This is a phone call in English. A house number in an address is read in pairs '
          '(1835 is eighteen thirty-five). Account and reference numbers are read digit by digit.')


def run(text, context=(), prompt=None):
    codes = []
    return dictation_words(text, context, codes, prompt), codes


@pytest.mark.parametrize('prompt', [None, PROMPT])
@pytest.mark.parametrize('text, out, codes', [
    ('Is it 6937?', 'Is it 6 9 3 7?', ['6937']),
    ('6937.', '6 9 3 7.', ['6937']),
    ('Just to confirm, 6937?', 'Just to confirm, 6 9 3 7?', ['6937']),
    ('Okay, 116.', 'Okay, 1 1 6.', ['116']),
    ('You said 116, is that right?', 'You said 1 1 6, is that right?', ['116']),
    ('One one six, or 116?', 'One one six, or 1 1 6?', ['116']),
    ('Baik, 6937.', 'Baik, 6 9 3 7.', ['6937']),
    ('Adakah ia 6937?', 'Adakah ia 6 9 3 7?', ['6937']),
    ('Thank you. Is it 6937? Please hold.', 'Thank you. Is it 6 9 3 7? Please hold.', ['6937']),
    ('We have 6937 as the last four digits.', 'We have 6 9 3 7 as the last four digits.', ['6937']),
    ('Empat digit terakhir akaun ialah 6937.', 'Empat digit terakhir akaun ialah 6 9 3 7.', ['6937']),
    ('Is it the account at Jalan Mawar, ending with 6937 or ending in 1500?',
     'Is it the account at Jalan Mawar, ending with 6 9 3 7 or ending in 1 5 0 0?', ['6937', '1500']),
    ('Terdapat 2 akaun, berakhir dengan 0005 dan 1234.', 'Terdapat 2 akaun, berakhir dengan 0 0 0 5 dan 1 2 3 4.', ['0005', '1234']),
    ('There are 3 accounts, ending with 0005, 1234 and 6937.',
     'There are 3 accounts, ending with 0 0 0 5, 1 2 3 4 and 6 9 3 7.', ['0005', '1234', '6937']),
    ('So that is 1-1-6, correct?', 'So that is 1 1 6, correct?', ['116']),
])
def test_unlabelled_code_is_read_digit_by_digit(text, out, codes, prompt):
    assert run(text, prompt=prompt) == (out, codes)


@pytest.mark.parametrize('text', [
    'Your bill is RM6,937.00, due on 11/06/2027.',
    'Bil anda RM116 perlu dibayar sebelum 3:30 petang.',
    'Is it RM116?', 'Is it RM 116?', 'Is it 116.50?', 'Is it 1,168?', 'Is it 116%?',
    'There are 116 customers in 2027.',
    'Please call 1300-88-1222 or 019-2222 2222.',
    'The appointment is on 5/12 at 10:30 am.',
    'Is it 10:30?', 'Is it 2027?', 'Is it 500?', 'Is it 12?', 'Is it 1500?',
    'Your address is 1835, Jalan Mawar, 40150 Shah Alam.',
    'Is your house number 1835?', 'Nombor rumah anda 1835, betul?',
    'Is it 17-1, Jalan Mawar?', 'Is it 3-1-6, Jalan Mawar?',
    'Your plan is 500Mbps for RM129.',
    'The last four digits are for RM116.', 'The last digits of the address, 1835 Jalan Mawar.',
    'Thank you . Please hold .', 'The offer ends in 2027 and costs RM116.',
    'The offer ends in 2027.', 'Promosi berakhir 2027.',
    'Is it 019-2222 2222?', 'Nombor saya 012-345 6789.', 'Is it 1300 88 1222?',
    'Your order number is 2401023344556.',
    'It takes 3-5 days.', 'Wi-Fi 6 and e-mel, a T-shirt or an x-ray.',
    'Puan boleh memohon melalui emel ke help@unifi.com.my.',
    'Is it john.tan-88@hotmail.com?',
    'Ali alias Abu.', 'Semak di unifi.com.my.', 'Semak di speedtest titik contoh titik com titik my.',
    'Sila lihat palang merah itu.', 'Look at the screen. Come at 5.',
    '是6937吗？', '6937 சரியா?', '',
])
@pytest.mark.parametrize('prompt', [None, PROMPT])
def test_everything_else_is_left_alone(text, prompt):
    assert run(text, prompt=prompt) == (text, [])


def test_the_call_says_what_an_unlabelled_number_is():
    assert run('Is it 1835?', ['What is your house number?'])[1] == []
    assert run('1835, betul?', ['Boleh saya dapatkan alamat rumah anda?'])[1] == []
    assert run('What is your house number? 1835?')[1] == []
    assert run('Is it 116?', ['Your balance is one hundred ringgit.'])[1] == []
    # a code cue decides for a year-like and a round number too, and the newest cue wins
    assert run('Is it 2027?', ['What are the last four digits?'])[1] == ['2027']
    assert run('Is it 1500?', ['Your address is Jalan Mawar.', 'Which account is it?'])[1] == ['1500']
    assert run('Is it 1835?', ['Which account is it?', 'What is your house number?'])[1] == []


def test_a_prompt_about_this_number_is_the_callers_to_decide():
    assert run('Is it 6937?', prompt='This is a price in ringgit.') == ('Is it 6937?', [])


@pytest.mark.parametrize('text, out', [
    # Malay too: "at" and "dot"
    ('Baik, saya sebut perlahan: h-e-l-p palang u-n-i-f-i titik c-o-m titik m-y.',
     'Baik, saya sebut perlahan: help at unifi dot com dot my.'),
    ('h-e-l-p @ u-n-i-f-i . c-o-m . m-y', 'help at unifi dot com dot my'),
    ('h-e-l-p@u-n-i-f-i.c-o-m.m-y.', 'help at unifi dot com dot my.'),
    ('H-E-L-P, at, U-N-I-F-I, dot, C-O-M, dot, M-Y', 'help at unifi dot com dot my'),
    ('Emel ke help alias unifi titik com titik my.', 'Emel ke help at unifi dot com dot my.'),
    ('help palang unifi titik com titik my, betul?', 'help at unifi dot com dot my, betul?'),
    # a customer's own spelling stays letter by letter
    ('Emel anda a-i-n-a palang g-m-a-i-l titik c-o-m, betul?', 'Emel anda a i n a at g m a i l dot com, betul?'),
    ('T S 1 8 @ y o p m a i l . c o m', 'T S 1 8 at y o p m a i l dot com'),
    ('r-a-h-m-a-n', 'r a h m a n'),
])
def test_dictated_address(text, out):
    assert run(text)[0] == out


@pytest.mark.parametrize('text, out, codes', [
    ('Your user ID is aina_88, correct?', 'Your user ID is aina underscore 8 8, correct?', ['88']),
    ('Emel anda aina_rahman@gmail.com, betul?', 'Emel anda aina underscore rahman at gmail dot com, betul?', []),
    ('Emel puan ialah siti.nur_88@yahoo.com.', 'Emel puan ialah siti dot nur underscore 8 8 at yahoo dot com.', ['88']),
    ('a-i-n-a _ 8-8 @ gmail . com', 'a i n a underscore 8 8 at gmail dot com', ['88']),
    ('Ada _ dalam emel anda?', 'Ada underscore dalam emel anda?', []),
    ('Is it a . or a _ ?', 'Is it a dot or a underscore ?', []),
    ('Your login is siti.nur.', 'Your login is siti dot nur.', []),
    ('ID pengguna anda ialah siti.nur88, betul?', 'ID pengguna anda ialah siti dot nur 8 8, betul?', ['88']),
    ('Your ID is aina.rahman88@unifi, correct?', 'Your ID is aina dot rahman 8 8 at unifi, correct?', ['88']),
    ('Fill in ____ here.', 'Fill in ____ here.', []),
])
def test_symbols(text, out, codes):
    assert run(text) == (out, codes)


@pytest.mark.parametrize('prompt', [None, PROMPT])
@pytest.mark.parametrize('text, out', [
    ('Tap View/Pay Bill in the app.', 'Tap View slash Pay Bill in the app.'),
    ('Go to "View/Pay Bill" and choose your account.', 'Go to "View slash Pay Bill" and choose your account.'),
    ('You will find it under View/Pay Bill.', 'You will find it under View slash Pay Bill.'),
    ('Sila tekan View/Pay Bill dalam aplikasi.', 'Sila tekan View slash Pay Bill dalam aplikasi.'),
    ('Tekan butang Settings/Profile.', 'Tekan butang Settings slash Profile.'),
    ('It says "Login/Register".', 'It says "Login slash Register".'),
])
def test_a_slash_in_a_menu_name_is_always_said(text, out, prompt):
    assert run(text, prompt=prompt) == (out, [])


@pytest.mark.parametrize('text', [
    'Bring your IC and/or passport.', 'You can pay by cash/card.', 'He/she can call us.', 'He/She can call us.',
    'Speed is 100Mbps/50Mbps.', 'The date is 5/12.', 'It is 1/2 of the price.', 'RM129/month.', 'RM129/bulan.',
    'Available 24/7.', 'Go to unifi.com.my/support.', 'Go to https://unifi.com.my/View/Pay for more.',
    'Support is Mon/Wed/Fri.', 'Choose Monday/Tuesday.', 'Tap the TCP/IP option.', 'Kavitha a/p Rajendran',
    'NAVIN A/L SURESH', 'Pilih alamat Jalan Mawar/Melur Indah.', 'Kredit/Debit.',
])
def test_other_slashes_are_left_alone(text):
    assert run(text) == (text, [])


def test_code_changed():
    assert code_changed(['6937'], 'Is it sixty nine thirty seven?')
    assert code_changed(['116'], 'Okay, eleven six.')
    assert code_changed(['116'], 'one six one')
    assert code_changed(['88'], 'aina underscore eighty eight')
    assert code_changed(['6937', '116'], 'one one six, six nine three seven')
    for reply in ('six nine three seven', 'enam sembilan tiga tujuh', '六九三七', 'six, nine, three, seven'):
        assert not code_changed(['6937'], f'Is it {reply}?')
    assert not code_changed(['88'], 'double eight')
    assert not code_changed(['2204'], 'two two oh four')
    assert not code_changed([], 'eleven six')


def test_the_reply_is_rejected_with_a_prompt_too(monkeypatch):
    class Reply:
        status = 200
        async def text(self):
            return json.dumps({'choices': [{'message': {'content': '{"normalized": "Is it sixty nine thirty seven?"}'}}]})
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
    monkeypatch.setattr(llm_normalizer.aiohttp.ClientSession, 'post', lambda *a, **k: Reply())
    with pytest.raises(llm_normalizer.LLMNormalizerError, match='digit by digit'):
        asyncio.run(llm_normalizer.llm_normalize('Is it 6 9 3 7?', 'http://x', 'k', 'm', prompt=PROMPT, codes=['6937']))


def test_the_fallback_reads_the_code_too():
    assert spoken_normalize('Is it 6 9 3 7?') == 'Is it six nine three seven?'
    assert spoken_normalize('Adakah ia 1 1 6?') == 'Adakah ia satu satu enam?'


@pytest.mark.parametrize('text, out', [
    ('Yang mana satu, 2625 atau 2024?', 'Yang mana satu, 2 6 2 5 atau 2 0 2 4?'),
    ('2625 dan 2024.', '2 6 2 5 dan 2 0 2 4.'),
    ('Which one, 2024 or 2625?', 'Which one, 2 0 2 4 or 2 6 2 5?'),
    ('Puan maksudkan 5363?', 'Puan maksudkan 5 3 6 3?'),
    ('So the last part is 5363?', 'So the last part is 5 3 6 3?'),
])
def test_two_codes_one_like_a_year(text, out):
    assert dictation_words(text) == out


@pytest.mark.parametrize('text', [
    'Is it 2023 or 2024?', 'Tahun 2023 atau 2024?', 'There are 2625 customers in 2024.', 'Baik, 2024.',
    'Which one, 100 or 2024?', 'Harga 2625 atau 2024 ringgit?',
])
def test_years_and_amounts_are_left_to_the_llm(text):
    assert dictation_words(text) == text


def test_a_year_like_code_follows_the_call():
    assert dictation_words('Baik, 2024.', ('Boleh beri empat digit terakhir akaun?',)) == 'Baik, 2 0 2 4.'
    assert dictation_words('Baik, 2024.', ('Tahun berapa puan mula melanggan?',)) == 'Baik, 2024.'


AGENT = 'This is a phone call in English. A house number is read in pairs. Account and IC numbers are read digit by digit.'


@pytest.mark.parametrize('text, out', [
    ('I could not find 5111 in our records.', 'I could not find 5 1 1 1 in our records.'),
    ('The number you gave me is 5111.', 'The number you gave me is 5 1 1 1.'),
    ('Saya tidak jumpa 6824 dalam sistem.', 'Saya tidak jumpa 6 8 2 4 dalam sistem.'),
    ('Puan beri saya 6824 tadi, betul?', 'Puan beri saya 6 8 2 4 tadi, betul?'),
    ('I am still seeing 5111, could you check it?', 'I am still seeing 5 1 1 1, could you check it?'),
    ('Is it invoice no. 4471?', 'Is it invoice no. 4 4 7 1?'),
    ('Between 2625 and 2024, which one is it?', 'Between 2 6 2 5 and 2 0 2 4, which one is it?'),
])
def test_a_code_in_a_longer_sentence(text, out):
    codes = []
    assert dictation_words(text, (), codes, AGENT) == out
    assert codes
    # with no prompt the LLM reads it right by itself; one whose label says what it is is written out all the same
    assert dictation_words(text) == (out if 'invoice no.' in text else text)


@pytest.mark.parametrize('text', [
    'There are 2625 customers.', 'You have used 5111 of it.', 'Your total is 5111.', 'You paid 5111 for it.', 'The call was at 1430.',
    'Is it 1835, Jalan Mawar?', 'Your house number is 1835.', 'Baki puan 5111.', 'The offer started in 2024.', 'It costs about 5111.',
    'Penerbangan AK6120 berlepas pukul 0730 dan tiba 0915.', 'The slot is 1430, okay?',
    'Ada 5111 pelanggan.', 'Sebelum 1430 ya.', 'The price is 2599.', 'We have 500 in stock.', 'Bil puan 5111 ringgit.', 'Okay, 10-12.',
])
def test_other_numbers_in_longer_sentences_stay(text):
    assert dictation_words(text, (), [], AGENT) == text


def test_the_call_decides_in_longer_sentences_too():
    ask = ('What is your house number?',)
    assert dictation_words('I could not find 1835 in our records.', ask, [], AGENT) == 'I could not find 1835 in our records.'
    ask = ('Boleh beri empat digit terakhir IC?',)
    assert dictation_words('Okay, 53-63.', ask, [], AGENT) == 'Okay, 5 3 6 3.'
    assert dictation_words('Saya tidak jumpa 2024 dalam sistem.', ask, [], AGENT) == 'Saya tidak jumpa 2 0 2 4 dalam sistem.'


@pytest.mark.parametrize('codes, reply, bad', [
    (['55555'], 'Your code is five five five five five and expires in two minutes.', False),
    (['55555'], 'Your code is five five five five five five and expires in two minutes.', True),
    (['55555'], 'Kod anda lima lima lima lima dan sah untuk dua minit.', True),
    (['0012222'], 'It is zero zero one two two two two.', False),
    (['0012222'], 'It is zero zero zero one two two two two.', True),
    (['5555', '5555'], 'five five five five, five five five five', False),
    (['5555', '5555'], 'five five five five, five five five five five', True),
    (['1835', '5111'], 'one eight three five, five one one one', False),
])
def test_code_with_a_digit_too_many_or_too_few(codes, reply, bad):
    assert code_changed(codes, reply) == bad


@pytest.mark.parametrize('prompt', [None, AGENT])
@pytest.mark.parametrize('text, code', [
    ('Your code is 10000.', '10000'), ('Your reference number is 2000, is that right?', '2000'),
    ('The OTP is 300 and expires in 2 minutes.', '300'), ('I have your ticket number as 1500.', '1500'),
    ('Okay, order number 250, let me check.', '250'), ('Your PIN is 2024, please keep it safe.', '2024'),
    ('1500 is your verification code.', '1500'), ('Your account number: 7000000.', '7000000'),
    ('Kod anda ialah 2024.', '2024'), ('Nombor rujukan anda ialah 1028834000, betul?', '1028834000'),
    ('OTP anda 50010 dan sah untuk 2 minit.', '50010'), ('Nombor akaun puan 2024, betul ke?', '2024'),
    ('Your reference number is 1028834000 if you need to call back.', '1028834000'),
    ('Nombor rujukan anda ialah 1028834000 seperti yang tertera pada bil.', '1028834000'),
    ('Your OTP is 1500 valid for five minutes.', '1500'), ('Kod OTP anda 2024 hanya sah selama lima minit.', '2024'),
    ('Your one-time password is 2000.', '2000'), ('The price for order number 2000 is fixed.', '2000'),
    ('Your balance is RM50 and your code is 10000.', '10000'), ('Just to confirm your reference number is 10000, right?', '10000'),
    ('The code I sent you is 5000.', '5000'), ('Okay, so your new PIN is 2000, right?', '2000'), ('The refund for order number 2000 is done.', '2000'),
    ('Baik, jadi nombor akaun yang puan beri ialah 7000000?', '7000000'), ('Kod yang saya hantar tadi ialah 5000.', '5000'),
    ('10000 ialah kod pengesahan anda.', '10000'), ('OTP anda 100000 sah untuk 5 minit.', '100000'),
])
def test_a_labelled_number_is_a_code(prompt, text, code):
    codes = []
    assert dictation_words(text, (), codes, prompt) == text.replace(code, ' '.join(code)) and codes == [code]


@pytest.mark.parametrize('text', [
    'Your account has 10000 points.', 'Your order of 5000 units is on the way.', 'The report for 2024 is ready.',
    'Your account was opened in 2024.', 'There are 1500 tickets left.', 'The number of customers is 10000.',
    'Use the code to get 5000 points.', 'Enter the code within 300 seconds.', 'We sent the code to 2000 customers.',
    'The price after applying the promo code is 1500.', 'Diskaun bagi setiap kod ialah 100.', 'The discount with this code is 500.',
    'The number of customers who used this code is 300.', 'The time to enter your code is 120 to 180 seconds.',
    'Harga selepas guna kod promosi ialah 1500.', 'Masa untuk masukkan kod ialah 300.', 'The maximum length of the code is 100.',
    'Your last payment on this account number was 1500 on Monday.', 'The refund for this booking number is 1500.',
    'Tunggakan bagi nombor akaun ini ialah 1500.', 'Bayaran untuk nombor akaun ini ialah 1500.', 'Bayaran nombor akaun ini 1500.',
    'Your bill for this account number is 1500.', 'Pulangan tunai dengan kod ini ialah 100.', 'Baki nombor akaun anda 1500.',
    'The year you last changed your PIN was 2024.', 'The last time you changed your PIN was 2024.', 'On this account number, 1500 is due.',
    'Tahun terakhir anda menukar PIN ialah 2024.', 'The PIN you changed in 2024 is fine.', 'The payment of 1500 is your order number minimum.',
    'The ticket is 300.', 'Your order total is 1500.', 'The code is 300 characters long.', 'Your code costs 500.',
    'Laporan 2024 sudah siap.', 'Harga kod itu 300.', 'Bilangan kod ialah 300.', 'Kod itu 2000 aksara.',
    'Masukkan kod dalam masa 300 saat.', '2000 is the code limit.', 'Ada 1500 tiket lagi.', 'Baki akaun anda ialah 10000.',
])
def test_an_amount_next_to_such_a_word_is_not(text):
    codes = []
    assert dictation_words(text, (), codes, None) == text and codes == []


def test_codes_stay_in_the_order_of_the_text():
    codes = []
    dictation_words('Your account number is 6937 and your code is 10000.', (), codes, AGENT)
    assert codes == ['6937', '10000']


def test_a_prompt_that_says_otherwise_decides():
    assert dictation_words('Your code is 10000.', (), [], 'This is a price.') == 'Your code is 10000.'


@pytest.mark.parametrize('text, said, want', [
    ('Your account number is 1028834000 and your temporary PIN is 1-2-3-4.',
     'Your account number is one zero two eight eight three four zero zero zero and your temporary PIN is one two three four.', ['1028834000', '1234']),
    ('Your code is 10000 and your PIN is 1-2-3-4.', 'Your code is one zero zero zero zero and your PIN is one two three four.', ['10000', '1234']),
    ('Your PIN is 1-2-3-4 and your code is 1234000.', 'Your PIN is one two three four and your code is one two three four zero zero zero.', ['1234', '1234000']),
])
def test_codes_of_two_passes_stay_in_the_order_of_the_text(text, said, want):
    codes = []
    dictation_words(text, (), codes, AGENT)
    assert codes == want and not code_changed(codes, said)


@pytest.mark.parametrize('text', [
    '100 is the promo code discount.', '500 is the order number limit for today.', '1500 is your account number balance.',
    'Your outstanding amount for this account number is 1028834000.', 'Jumlah tunggakan untuk nombor akaun ini ialah 1028834000.',
    'The balance on your account number is 1028834000.'])
def test_an_amount_next_to_a_label_is_not_a_code(text):
    assert dictation_words(text) == text


@pytest.mark.parametrize('text, code', [
    ('1500 is your PIN.', '1500'), ('2024 is your verification code, okay?', '2024'), ('10000 ialah kod pengesahan anda.', '10000'),
    ('2024 is your verification code and it expires soon.', '2024'), ('1500 is your PIN which expires today.', '1500'),
    ('1028834000 is your account number with us.', '1028834000'), ('1028834000 ialah nombor rujukan anda untuk semakan.', '1028834000'),
    ('1500 is your PIN until you change it.', '1500'), ('2024 ialah kod pengesahan anda dan ia sah selama lima minit.', '2024'),
    ('The payment for which the reference number is 1028834000 has cleared.', '1028834000'),
    ('Untuk bayaran pada hari ini nombor rujukan anda ialah 1028834000.', '1028834000'),
    ('2027 ialah kod diskaun anda untuk pembelian seterusnya.', '2027'), ('Baik, 1500 ialah kod ganjaran anda.', '1500'),
    ('10000 adalah kod bonus anda.', '10000'),
    ('Your bill account number is 1028834000.', '1028834000'), ('The payment for account number 1028834000 is late.', '1028834000'),
    ('Nombor akaun bil anda 1028834000.', None)])
def test_a_label_still_makes_a_code(text, code):
    assert dictation_words(text) == (text.replace(code, ' '.join(code)) if code else text)
