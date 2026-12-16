from hypothesis import given
from hypothesis import strategies as st

from unwan.text.lexicon import arabizi_to_arabic, looks_like_arabizi
from unwan.text.normalize import is_arabic, match_key, normalize
from unwan.text.tokenize import tokenize


def toks(s: str) -> list[str]:
    return [t.text for t in tokenize(normalize(s).text)]


class TestNormalize:
    def test_alef_variants(self) -> None:
        assert normalize("أحمد إبراهيم آمنة").text == "احمد ابراهيم امنة"

    def test_alef_maqsura(self) -> None:
        assert normalize("مستشفى").text == "مستشفي"

    def test_diacritics_and_tatweel(self) -> None:
        assert normalize("شَارِعُ الـــملك").text == "شارع الملك"

    def test_eastern_digits(self) -> None:
        assert normalize("فيلا ١٢ و ۳۴").text == "فيلا 12 و 34"

    def test_digit_glued_to_arabic(self) -> None:
        assert normalize("فيلا12").text == "فيلا 12"

    def test_arabic_punctuation(self) -> None:
        assert normalize("الرياض، حي النرجس؟").text == "الرياض, حي النرجس?"

    def test_invisible_chars_removed(self) -> None:
        assert normalize("حي‏ النرجس​").text == "حي النرجس"

    def test_lam_alef_ligature(self) -> None:
        assert normalize("ﻻ").text == "لا"

    def test_lowercase_latin_and_spaces(self) -> None:
        assert normalize("  Behind   PANDA ").text == "behind panda"

    def test_offsets_map_back(self) -> None:
        raw = "  خلفَ  بنده "
        n = normalize(raw)
        start = n.text.index("بنده")
        a, b = n.to_original_span(start, start + 4)
        assert raw[a:b] == "بنده"

    @given(
        st.text(
            alphabet=st.sampled_from(list("ابتثجحخدذرزسشصضطظعغفقكلمنهوي أإآىة ًٌٍَُِّـ٠١٢abcXYZ 123،؟‏")),
            max_size=60,
        )
    )
    def test_offsets_always_valid(self, s: str) -> None:
        n = normalize(s)
        assert len(n.offsets) == len(n.text)
        assert all(0 <= o < len(s) for o in n.offsets)
        assert list(n.offsets) == sorted(n.offsets)

    @given(st.text(max_size=80))
    def test_idempotent(self, s: str) -> None:
        once = normalize(s).text
        assert normalize(once).text == once


class TestMatchKey:
    @given(st.text(max_size=40))
    def test_same_steps_as_normalize(self, s: str) -> None:
        # match_key skips normalize's offset bookkeeping; it must still start from its text
        assert match_key(s) == match_key(normalize(s).text)

    def test_article_and_ta_marbuta(self) -> None:
        assert match_key("مسجد الراجحي") == match_key("مسجد راجحى")
        assert match_key("مدرسة") == match_key("مدرسه")

    def test_punctuation_ignored(self) -> None:
        assert match_key("Al-Nakheel Mall!") == match_key("al nakheel mall")

    def test_is_arabic(self) -> None:
        assert is_arabic("Panda بنده")
        assert not is_arabic("Panda")


class TestTokenize:
    def test_proclitic_split(self) -> None:
        assert toks("وجنب مسجد") == ["و", "جنب", "مسجد"]
        assert toks("بشارع التخصصي") == ["ب", "شارع", "التخصصي"]

    def test_and_before_article(self) -> None:
        assert toks("هرفي والنهدي") == ["هرفي", "و", "النهدي"]

    def test_no_false_split(self) -> None:
        assert toks("بنده بعد ورا") == ["بنده", "بعد", "ورا"]
        assert toks("وادي الحال") == ["وادي", "الحال"]

    def test_punctuation_and_numbers(self) -> None:
        assert toks("فيلا 12, الدور 2") == ["فيلا", "12", ",", "الدور", "2"]

    def test_arabizi_token_kept_whole(self) -> None:
        assert toks("7ay al narjis share3 5") == ["7ay", "al", "narjis", "share3", "5"]

    def test_short_code(self) -> None:
        assert toks("RRRD2929") == ["rrrd2929"]

    def test_offsets(self) -> None:
        text = normalize("خلف بنده").text
        for t in tokenize(text):
            assert text[t.start : t.end] == t.text


class TestArabizi:
    def test_dictionary_words(self) -> None:
        assert arabizi_to_arabic("7ay") == "حي"
        assert arabizi_to_arabic("share3") == "شارع"

    def test_detection(self) -> None:
        assert looks_like_arabizi("ba3d")
        assert not looks_like_arabizi("behind")

    def test_article(self) -> None:
        assert arabizi_to_arabic("al3ulaya").startswith("الع")
