import pytest

from impl_agents.tools import ToolBox, default_tools


def test_unknown_tool_raises(store):
    box = ToolBox(default_tools(store))
    with pytest.raises(KeyError):
        box.call("drop_database", {})


def test_search_docs_tool_returns_citations(store):
    box = ToolBox(default_tools(store))
    hits = box.call("search_docs", {"query": "health initial waiting period", "k": 2})
    assert len(hits) == 2
    assert hits[0]["citation"].startswith("[source:")
    assert hits[0]["score"] > 0


def test_calc_premium_tool(seeded_db, store):
    box = ToolBox(default_tools(store))
    out = box.call("calc_premium", {"product_code": "AEGIS-MOTOR-COMP", "idv": 1_000_000})
    assert out["total"] > 0
    assert "currency" in out


def test_openai_specs_have_required_fields(store):
    specs = ToolBox(default_tools(store)).openai_specs()
    names = {s["function"]["name"] for s in specs}
    assert {"search_docs", "get_product", "calc_premium"} <= names
    for s in specs:
        assert s["function"]["parameters"]["type"] == "object"
