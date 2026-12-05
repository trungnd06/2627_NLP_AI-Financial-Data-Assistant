"""Spelling correction, chat abbreviations, lower-case tickers and the perturbation generator."""

import pytest

from financial_assistant.evaluation.perturb import PERTURBATIONS, perturb, strip_diacritics, typo, rng_for
from financial_assistant.nlp.schema_linking.catalog import Catalog
from financial_assistant.nlp.semantic_parser import parse
from financial_assistant.nlp.spelling import correct_folded, correct_word, expand_abbreviations, lexicon_words


@pytest.fixture(scope="module")
def catalog(synthetic):
    return Catalog.from_frames(synthetic["df"], synthetic["companies"])


def test_vocabulary_comes_from_source_literals():
    words = lexicon_words()
    assert {"doanh", "nhuan", "lien", "tiep", "quy"} <= words           # "quy" only occurs inside regexes


@pytest.mark.parametrize("typed,expected", [("nhaun", "nhuan"), ("donah", "doanh"), ("lein", "lien"), ("tnag", "tang")])
def test_transposition_is_corrected(typed, expected):
    assert correct_word(typed, lexicon_words()) == expected


@pytest.mark.parametrize("word", ["hpg", "minh", "biet", "doanh", "2024"])
def test_known_short_or_unrelated_words_are_kept(word):
    assert correct_word(word, lexicon_words()) is None


def test_ambiguous_edit_is_not_guessed():
    vocab = frozenset({"abcd", "abdc"})
    assert correct_word("bacd", vocab) == "abcd"
    assert correct_word("acbd", frozenset({"abcd", "acdb"})) is None   # two transpositions match -> no guess


def test_abbreviations():
    text, used = expand_abbreviations("so dn nganh thep la bn")
    assert text == "so doanh nghiep nganh thep la bao nhieu" and used == ["dn", "bn"]
    assert expand_abbreviations("bn oi cho hoi")[0] == "bn oi cho hoi"           # "bạn ơi", not "bao nhiêu"
    assert expand_abbreviations("hpg vs hsg")[0] == "hpg vs hsg"                 # versus stays
    assert expand_abbreviations("tang truong so vs nam truoc")[0] == "tang truong so voi nam truoc"


def test_parser_reads_typos_and_chat_style(catalog):
    frame = parse("cho minh hoi loi nhaun sau tuhe cua HPG quy 4/2024", catalog)
    assert frame.action == "execute" and frame.metrics == ["net_income"] and frame.tickers == ["HPG"]
    assert any("lỗi gõ" in a for a in frame.assumptions)
    frame = parse("3 cty nao co tong tai san lon nhat trg q4/2024", catalog)
    assert frame.intent == "rank" and frame.k == 3


def test_frequent_syllable_is_not_a_ticker(catalog):
    frame = parse("minh can biet doanh thu hpg nam 2024", catalog)
    assert "CAN" not in frame.tickers


def test_lowercase_unknown_ticker_is_no_data(catalog):
    frame = parse("doanh thu sbg nam 2024", catalog)
    assert frame.action == "no_data" and "SBG" in frame.message
    assert parse("doanh thu hpg nam 2024", catalog).tickers == ["HPG"]


def test_perturbations_keep_tickers_numbers_and_are_seeded():
    q = {"question_id": "dev_001", "question": "Lợi nhuận sau thuế của HPG quý 4/2024 là bao nhiêu?"}
    for name in PERTURBATIONS:
        text = perturb(q, name)
        assert "4" in text and "2024" in text and "hpg" in text.lower()
        assert perturb(q, name) == text                                          # deterministic
    assert strip_diacritics("Đồng Nai lợi nhuận") == "Dong Nai loi nhuan"
    draws = {perturb({**q, "question_id": f"dev_{i:03d}"}, "typo", salt) for i in range(5) for salt in ("v1", "v2")}
    assert len(draws) > 2                                                      # salts give different draws
    assert typo("HPG 2024 abc", rng_for("x", "typo")) == "HPG 2024 abc"          # nothing safe to alter
