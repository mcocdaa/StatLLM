import os
import tempfile

import pytest

from statllm.database import Database
from statllm.engine import LikelihoodEvaluator
from statllm.matrix import (
    clear_matrix_cache,
    get_probe_matrix,
    rank_probes_by_discrimination,
)
from statllm.seed_data import seed_database
from web.app import SingleProbeTestRequest, create_app


@pytest.fixture
def temp_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    db = Database(path)
    seed_database(db, samples_per_probe=20)
    yield db
    clear_matrix_cache()
    for suffix in ("", "-wal", "-shm"):
        p = path + suffix
        if os.path.exists(p):
            os.remove(p)


def test_get_probe_matrix(temp_db):
    evaluator = LikelihoodEvaluator(temp_db, positional_lambda=0.5)
    res = get_probe_matrix(temp_db, evaluator, "arr_int5")

    assert res["probe_id"] == "arr_int5"
    assert res["positional_lambda"] == pytest.approx(0.5)
    assert "matrix" in res
    assert "overall_avg_margin" in res
    assert "mdi" in res
    assert "pairwise_mdi_2class" in res
    assert "tier" in res
    assert 0.0 <= res["mdi"] <= 100.0
    assert 0.0 <= res["pairwise_mdi_2class"] <= 100.0
    assert res["tier"] in ["S", "A", "B", "C", "D"]
    assert "models" in res
    assert len(res["models"]) > 0

    # Verify true 95% [p025, p975] vs 90% [p05, p95] interval keys
    mA = res["models"][0]
    mB = res["models"][1]
    pair = res["matrix"][mA][mB]
    q = pair["quantiles"]
    assert "p025" in q and "p975" in q and "p05" in q and "p95" in q
    assert pair["ci_95"] == [q["p025"], q["p975"]]
    assert pair["p05_p95_range"] == [q["p05"], q["p95"]]
    assert pair["ci_95"][0] <= pair["p05_p95_range"][0]
    assert pair["ci_95"][1] >= pair["p05_p95_range"][1]
    assert "mean_margin_2class" in pair
    assert -1.0 <= pair["mean_margin_2class"] <= 1.0

    # Test ranking includes K-invariant pairwise_mdi_2class and is sorted descending
    ranking = rank_probes_by_discrimination(temp_db, evaluator)
    assert len(ranking) > 0
    assert "mdi" in ranking[0]
    assert "pairwise_mdi_2class" in ranking[0]
    assert ranking[0]["rank"] == 1
    mdis = [r["mdi"] for r in ranking]
    assert mdis == sorted(mdis, reverse=True)


def test_matrix_cache_scoping_across_different_dbs_and_lambdas():
    """
    Verifies _MATRIX_CACHE is scoped by (abs_db_path, probe_id, lam, db_sig),
    so distinct DB files and distinct positional_lambda values never collide.
    """
    clear_matrix_cache()
    fd1, p1 = tempfile.mkstemp(suffix=".db")
    fd2, p2 = tempfile.mkstemp(suffix=".db")
    os.close(fd1)
    os.close(fd2)

    try:
        db1 = Database(p1)
        db1.add_model("Alpha", "Alpha", "Test", "#111111")
        db1.add_model("Beta", "Beta", "Test", "#222222")
        for _ in range(5):
            db1.add_sample("Alpha", "arr_int5", "[1, 2, 3, 4, 5]", ["1", "2", "3", "4", "5"], {"has_duplicates": False, "is_sorted": True}, weight=1.0)
            db1.add_sample("Beta", "arr_int5", "[90, 80, 70, 60, 50]", ["90", "80", "70", "60", "50"], {"has_duplicates": False, "is_sorted": False}, weight=1.0)

        db2 = Database(p2)
        db2.add_model("Gamma", "Gamma", "Test", "#333333")
        db2.add_model("Delta", "Delta", "Test", "#444444")
        db2.add_model("Epsilon", "Epsilon", "Test", "#555555")
        for _ in range(5):
            db2.add_sample("Gamma", "arr_int5", "[11, 22, 33, 44, 55]", ["11", "22", "33", "44", "55"], {"has_duplicates": False, "is_sorted": True}, weight=0.2)
            db2.add_sample("Delta", "arr_int5", "[61, 62, 63, 64, 65]", ["61", "62", "63", "64", "65"], {"has_duplicates": False, "is_sorted": True}, weight=0.2)
            db2.add_sample("Epsilon", "arr_int5", "[99, 88, 77, 66, 55]", ["99", "88", "77", "66", "55"], {"has_duplicates": False, "is_sorted": False}, weight=0.2)

        ev1 = LikelihoodEvaluator(db1, positional_lambda=0.5)
        ev2 = LikelihoodEvaluator(db2, positional_lambda=0.5)
        ev1_lam0 = LikelihoodEvaluator(db1, positional_lambda=0.0)

        m1 = get_probe_matrix(db1, ev1, "arr_int5")
        m2 = get_probe_matrix(db2, ev2, "arr_int5")
        m1_lam0 = get_probe_matrix(db1, ev1_lam0, "arr_int5")

        assert m1["models"] == ["Alpha", "Beta"]
        assert m2["models"] == ["Delta", "Epsilon", "Gamma"]
        assert m1["positional_lambda"] == pytest.approx(0.5)
        assert m1_lam0["positional_lambda"] == pytest.approx(0.0)

        # Weight-aware LOO: db2 has weight=0.2 samples so subtracting weight=0.2 must keep valid non-zero scores
        assert m2["overall_win_rate"] > 0.5
    finally:
        clear_matrix_cache()
        for base in (p1, p2):
            for suffix in ("", "-wal", "-shm"):
                if os.path.exists(base + suffix):
                    os.remove(base + suffix)


def test_api_matrix_and_single_probe(temp_db):
    app = create_app(db_path=temp_db.db_path)

    matrix_func = None
    single_func = None
    for route in app.routes:
        if getattr(route, "path", None) == "/api/probes/{probe_id}/matrix":
            matrix_func = route.endpoint
        elif getattr(route, "path", None) == "/api/evaluate/single-probe":
            single_func = route.endpoint

    assert matrix_func is not None
    assert single_func is not None

    data = matrix_func("arr_int5")
    assert data["probe_id"] == "arr_int5"
    assert "overall_avg_margin" in data
    assert "pairwise_mdi_2class" in data
    assert "matrix" in data

    payload = SingleProbeTestRequest(
        probe_id="arr_int5",
        raw_text="[42, 17, 89, 5, 63]",
        model_A="Grok-4.7",
        model_B="GPT-5.6-Luna",
    )
    data2 = single_func(payload)
    assert data2["is_valid"] is True
    assert "pairwise_diagnostic" in data2
    assert data2["pairwise_diagnostic"]["model_A"] == "Grok-4.7"
    assert "instant_delta" in data2["pairwise_diagnostic"]
