import pytest

from impl_agents.store import calc_premium, get_product, get_riders


def test_search_finds_waiting_period_chunk(store):
    hits = store.search("motor own-damage waiting period", k=3)
    assert hits, "no hits"
    assert hits[0]["score"] > 0
    assert "source" in hits[0] and "citation" in hits[0]
    joined = " ".join(h["text"].lower() for h in hits)
    assert "waiting" in joined


def test_search_health_maternity(store):
    hits = store.search("maternity cover waiting period health", k=3)
    joined = " ".join(h["text"].lower() for h in hits)
    assert "maternity" in joined


def test_get_product_and_riders(seeded_db):
    product = get_product("AEGIS-MOTOR-COMP")
    assert product and product["line"] == "motor"
    riders = {r["rider_code"] for r in get_riders("AEGIS-MOTOR-COMP")}
    assert "ZERO_DEP" in riders


def test_calc_premium_math_and_bounds(seeded_db):
    # base 8500, idv 1_000_000, ncb year 1 = 0% → od = 8500
    out = calc_premium("AEGIS-MOTOR-COMP", idv=1_000_000, ncb_years=1)
    assert out["own_damage"] == pytest.approx(8500.0)
    assert out["ncb_pct"] == 0.0

    out2 = calc_premium("AEGIS-MOTOR-COMP", idv=1_000_000, ncb_years=2)
    assert out2["ncb_pct"] == pytest.approx(0.20)
    assert out2["own_damage"] == pytest.approx(8500.0 * 0.80)

    out3 = calc_premium(
        "AEGIS-MOTOR-COMP", idv=1_000_000, ncb_years=1, riders=["ZERO_DEP"]
    )
    assert out3["riders_extra"] == pytest.approx(3400.0)
    assert out3["total"] == pytest.approx(8500.0 + 3400.0)

    with pytest.raises(ValueError):
        calc_premium("AEGIS-MOTOR-COMP", idv=10)  # below min_idv
    with pytest.raises(ValueError):
        calc_premium("NOPE", idv=1_000_000)
    with pytest.raises(ValueError):
        calc_premium("AEGIS-HEALTH-IND", idv=1_000_000)  # health not supported
