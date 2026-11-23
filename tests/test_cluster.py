import os
import tempfile

import numpy as np
import pytest

from statllm.cluster import ClusterProjector
from statllm.database import Database
from statllm.seed_data import seed_database


@pytest.fixture
def temp_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    db = Database(path)
    seed_database(db, samples_per_probe=30)
    # Explicitly add distinct arr_pseudo_cvc5 & arr_int_big5 samples so Q1/Q4 variance is tested
    # both before and after seed_data.py includes Q1/Q4 natively
    for _ in range(15):
        db.add_sample(
            "Grok-4.7",
            "arr_pseudo_cvc5",
            '["bop", "mik", "zut", "kal", "ven"]',
            ["bop", "mik", "zut", "kal", "ven"],
            {"has_duplicates": False},
            weight=1.0,
        )
        db.add_sample(
            "GPT-5.6-Luna",
            "arr_pseudo_cvc5",
            '["dar", "fel", "gom", "pin", "sux"]',
            ["dar", "fel", "gom", "pin", "sux"],
            {"has_duplicates": False},
            weight=1.0,
        )
        db.add_sample(
            "Grok-4.7",
            "arr_int_big5",
            "[1234, 4567, 8910, 2345, 6789]",
            ["1234", "4567", "8910", "2345", "6789"],
            {"has_duplicates": False},
            weight=1.0,
        )
        db.add_sample(
            "GPT-5.6-Luna",
            "arr_int_big5",
            "[51234, 64567, 78910, 82345, 96789]",
            ["51234", "64567", "78910", "82345", "96789"],
            {"has_duplicates": False},
            weight=1.0,
        )
    yield db
    for suffix in ("", "-wal", "-shm"):
        p = path + suffix
        if os.path.exists(p):
            os.remove(p)


def test_cluster_projection_array(temp_db):
    projector = ClusterProjector(temp_db)
    projector.fit(n_points_per_model=15)

    cluster_data = projector.get_cluster_data()
    assert "clusters" in cluster_data
    assert len(cluster_data["clusters"]) >= 2
    assert "explained_variance_ratio" in cluster_data
    evr = cluster_data["explained_variance_ratio"]
    assert len(evr) == 2
    assert evr[0] > 0.0 and evr[1] >= 0.0
    assert sum(evr) <= 100.1

    parsed_submissions = [
        {"probe_id": "arr_int5", "parsed_tokens": ["27", "83", "5", "61", "44"], "traits": {"has_duplicates": False}},
        {"probe_id": "arr_color5", "parsed_tokens": ["黄", "青", "红", "紫", "橙"], "traits": {"has_duplicates": False}},
    ]
    user_pt = projector.project_user_submission(parsed_submissions)
    assert user_pt is not None
    assert len(user_pt) == 2


def test_cluster_q1_cvc_nonzero_variance_and_balanced_probe_blocks(temp_db):
    """
    Verifies:
    1. Q1 (arr_pseudo_cvc5) uses lowercase init:/vow:/coda: keys and has strictly positive PCA variance.
    2. Each probe block in every model's base vector has identical L2 norm (1/sqrt(P)),
       so arr_int_big5 is not 2.2x inflated.
    """
    projector = ClusterProjector(temp_db)
    projector.fit(n_points_per_model=15)

    q1_keys = [k[1] for k in projector.feature_keys if k[0] == "arr_pseudo_cvc5"]
    assert "init:b" in q1_keys and "vow:a" in q1_keys and "coda:k" in q1_keys
    assert "init:B" not in q1_keys and "vow:A" not in q1_keys

    st_q1, ed_q1 = projector.probe_slices["arr_pseudo_cvc5"]
    base_vecs = np.array(list(projector.model_base_vecs.values()))
    q1_slice_var = float(np.sum(np.var(base_vecs[:, st_q1:ed_q1], axis=0)))
    assert q1_slice_var > 1e-4, f"Expected non-zero Q1 variance, got {q1_slice_var}"

    # Every probe block must have exact equal L2 norm = 1/sqrt(num_probes)
    expected_block_norm = 1.0 / np.sqrt(len(projector.probe_slices))
    for m, vec in projector.model_base_vecs.items():
        for pid, (st, ed) in projector.probe_slices.items():
            block_norm = float(np.linalg.norm(vec[st:ed]))
            assert pytest.approx(block_norm, rel=1e-5) == expected_block_norm, (
                f"Model {m} probe {pid} block norm {block_norm} != {expected_block_norm}"
            )


def test_cluster_zero_circularity_and_exploratory_only_none(temp_db):
    """
    Verifies:
    1. project_user_submission() returns IDENTICAL 2D coordinates regardless of posteriors passed
       (completely eliminating circular posterior imputation & 75% shrinkage).
    2. Submitting 0 PCA-indexed probes returns None and populates user_point_notice.
    """
    projector = ClusterProjector(temp_db)
    projector.fit(n_points_per_model=15)

    subs = [
        {"probe_id": "arr_int5", "parsed_tokens": ["27", "83", "5", "61", "44"], "traits": {"has_duplicates": False}},
        {"probe_id": "arr_pseudo_cvc5", "parsed_tokens": ["bop", "mik", "zut", "kal", "ven"], "traits": {"has_duplicates": False}},
    ]
    models = list(projector.model_base_vecs.keys())
    pt_none = projector.project_user_submission(subs, posteriors=None)
    pt_m0 = projector.project_user_submission(subs, posteriors={models[0]: 0.99, models[1]: 0.01})
    pt_m1 = projector.project_user_submission(subs, posteriors={models[0]: 0.01, models[1]: 0.99})

    assert pt_none is not None
    assert pt_none == pt_m0 == pt_m1

    # Exploratory-only submission (not in PCA 5-core probes) must return None + notice
    pt_exp = projector.project_user_submission(
        [{"probe_id": "arr_coin10", "parsed_tokens": ["正"] * 10, "traits": {"has_duplicates": True}}],
        posteriors={models[0]: 0.99},
    )
    assert pt_exp is None
    cd = projector.get_cluster_data(user_point=pt_exp)
    assert cd["user_point"] is None
    assert cd["observed_pca_probes"] == []
    assert cd["user_point_notice"] is not None
    assert "en" in cd["user_point_notice"] and "zh" in cd["user_point_notice"]
