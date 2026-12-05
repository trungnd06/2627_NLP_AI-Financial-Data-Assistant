import pytest

from financial_assistant.nlp import semantic_parser
from financial_assistant.nlp.ablation import lexicon_variant
from financial_assistant.nlp.schema_linking import catalog as catalog_module
from financial_assistant.nlp.schema_linking.catalog import Catalog


def test_variants_change_and_restore_lexicon(synthetic):
    full = Catalog.from_frames(synthetic["df"], synthetic["companies"])
    before = (len(semantic_parser.LEXICON), dict(catalog_module.INDUSTRY_ALIASES))
    assert semantic_parser.parse("lnst của HPG quý 2 năm 2024", full).metrics == ["net_income"]
    with lexicon_variant("no_lexicon"):
        reduced = Catalog.from_frames(synthetic["df"], synthetic["companies"])
        assert "net_income" not in semantic_parser.parse("lnst của HPG quý 2 năm 2024", reduced).metrics
        assert catalog_module.INDUSTRY_ALIASES == {}
    assert (len(semantic_parser.LEXICON), dict(catalog_module.INDUSTRY_ALIASES)) == before


def test_unknown_variant_rejected():
    with pytest.raises(ValueError):
        with lexicon_variant("nope"):
            pass
