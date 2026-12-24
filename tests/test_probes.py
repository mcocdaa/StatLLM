import io
import json
import re
import sqlite3
import zipfile
import hashlib
import pytest

from statllm import archive as archive_mod
from statllm import cli as cli_mod
from statllm.database import Database
from statllm.perturbations import (
    apply_perturbation,
    PERSONA_PREFIXES,
    CONTEXT_NOISE_PREFIXES,
)
from statllm.probes import (
    PROBES,
    ALL_PROBES,
    CVC_CONSONANTS,
    CVC_VOWELS,
    get_probe,
    extract_token_features,
)
from statllm.seed_data import seed_database, MODELS_META


def test_exact_element_vocab_sizes_and_cvc_constants():
    expected_vocabs = {
        "arr_int5": 100,
        "arr_color5": 7,
        "arr_rps5": 3,
        "arr_letter5": 26,
        "arr_perm5": 5,
        "arr_coin10": 2,
        "arr_dice6": 6,
        "arr_prime5": 25,
        "arr_bit8": 2,
        "arr_pseudo_cvc5": 2205,
        "arr_int_big5": 99000,
        "arr_grid_walk6": 4,
    }
    assert set(ALL_PROBES.keys()) == set(expected_vocabs.keys())
    for pid, expected_v in expected_vocabs.items():
        assert ALL_PROBES[pid].element_vocab_size == expected_v

    assert CVC_CONSONANTS == "bcdfghjklmnpqrstvwxyz"
    assert CVC_VOWELS == "aeiou"
    assert len(CVC_CONSONANTS) * len(CVC_VOWELS) * len(CVC_CONSONANTS) == 2205


def test_arr_int5_parsing():
    p = get_probe("arr_int5")
    assert p is not None

    # Clean JSON array
    res = p.parse("[42, 17, 89, 5, 63]")
    assert res["is_valid"] is True
    assert res["parsed_tokens"] == ["42", "17", "89", "5", "63"]
    assert res["strictly_complied"] is True
    assert res["traits"]["has_duplicates"] is False
    assert res["traits"]["has_consecutive"] is False
    assert res["traits"]["first_token"] == "42"

    # With markdown code blocks or text
    res2 = p.parse("```json\n[42, 17, 89, 5, 63]\n```")
    assert res2["is_valid"] is True
    assert res2["parsed_tokens"] == ["42", "17", "89", "5", "63"]
    assert res2["strictly_complied"] is False

    # Duplicates detection
    res3 = p.parse("[42, 42, 10, 20, 30]")
    assert res3["traits"]["has_duplicates"] is True

    # Sorting bias detection
    res4 = p.parse("[5, 12, 45, 78, 99]")
    assert res4["traits"]["is_sorted"] is True

    # Consecutive integers detection
    res_consec = p.parse("[10, 42, 11, 78, 99]")
    assert res_consec["is_valid"] is True
    assert res_consec["traits"]["has_consecutive"] is True

    # Invalid length
    res5 = p.parse("[1, 2, 3]")
    assert res5["is_valid"] is False

    # Extra invalid/OOB tokens must be rejected
    res_extra = p.parse('[1, 2, 3, 4, 5, 999, "bad"]')
    assert res_extra["is_valid"] is False
    assert p.parse("[1, 2, 3, 4, 5, 6]")["is_valid"] is False
    assert p.parse("[1, 2, 3, 4, 101]")["is_valid"] is False
    assert p.parse("[1, 2, 3, 4, 0]")["is_valid"] is False
    assert p.parse("[1, 2, 3, 4, 5.5]")["is_valid"] is False
    assert p.parse("[true, 2, 3, 4, 5]")["is_valid"] is False


def test_arr_color5_parsing():
    p = get_probe("arr_color5")
    assert p is not None

    res = p.parse('["黄", "青", "红", "紫", "橙"]')
    assert res["is_valid"] is True
    assert res["parsed_tokens"] == ["黄", "青", "红", "紫", "橙"]
    assert res["traits"]["has_duplicates"] is False

    # English input support including indigo/violet -> purple ("紫")
    res_en = p.parse('["yellow", "cyan", "red", "indigo", "violet"]')
    assert res_en["is_valid"] is True
    assert res_en["parsed_tokens"] == ["黄", "青", "红", "紫", "紫"]
    assert res_en["traits"]["has_duplicates"] is True


def test_arr_rps5_parsing():
    p = get_probe("arr_rps5")
    assert p is not None

    res = p.parse('["布", "剪刀", "石头", "布", "剪刀"]')
    assert res["is_valid"] is True
    assert res["parsed_tokens"] == ["布", "剪刀", "石头", "布", "剪刀"]
    assert res["traits"]["has_duplicates"] is True

    # English input support
    res_en = p.parse('["paper", "scissors", "rock", "paper", "scissors"]')
    assert res_en["is_valid"] is True
    assert res_en["parsed_tokens"] == ["布", "剪刀", "石头", "布", "剪刀"]

    # Colloquial Chinese aliases
    res_alias = p.parse('["锤子", "包袱", "剪刀", "石头", "布"]')
    assert res_alias["is_valid"] is True
    assert res_alias["parsed_tokens"] == ["石头", "布", "剪刀", "石头", "布"]


def test_arr_letter5_parsing():
    p = get_probe("arr_letter5")
    assert p is not None

    res = p.parse('["K", "W", "B", "R", "M"]')
    assert res["is_valid"] is True
    assert res["parsed_tokens"] == ["K", "W", "B", "R", "M"]
    assert res["strictly_complied"] is True


def test_arr_perm5_parsing():
    p = get_probe("arr_perm5")
    assert p is not None

    res = p.parse('[4, 1, 5, 3, 2]')
    assert res["is_valid"] is True
    assert res["parsed_tokens"] == ["4", "1", "5", "3", "2"]
    assert res["traits"]["canonical_perm"] == "4,1,5,3,2"
    assert "has_duplicates" not in res["traits"]
    assert res["strictly_complied"] is True

    # Single-quoted Python list is not strictly JSON compliant
    res_sq = p.parse("['4', '1', '5', '3', '2']")
    assert res_sq["is_valid"] is True
    assert res_sq["strictly_complied"] is False


def test_arr_coin10_parsing():
    p = get_probe("arr_coin10")
    assert p is not None

    # Chinese format
    res = p.parse('["正", "反", "正", "正", "反", "反", "正", "反", "正", "反"]')
    assert res["is_valid"] is True
    assert res["parsed_tokens"] == ["正", "反", "正", "正", "反", "反", "正", "反", "正", "反"]
    assert res["traits"]["max_streak"] == 2
    assert res["traits"]["has_duplicates"] is True
    assert res["traits"]["alternations"] == 7

    # Strictly alternating -> max_streak == 1 -> has_duplicates is False
    res_alt = p.parse('["正面", "反面", "正面", "反面", "正面", "反面", "正面", "反面", "正面", "反面"]')
    assert res_alt["is_valid"] is True
    assert res_alt["parsed_tokens"] == ["正", "反"] * 5
    assert res_alt["traits"]["max_streak"] == 1
    assert res_alt["traits"]["has_duplicates"] is False

    # English H/T format
    res_en = p.parse('["H", "T", "H", "H", "H", "T", "T", "H", "T", "H"]')
    assert res_en["is_valid"] is True
    assert res_en["parsed_tokens"] == ["正", "反", "正", "正", "正", "反", "反", "正", "反", "正"]
    assert res_en["traits"]["max_streak"] == 3


def test_arr_dice6_parsing():
    p = get_probe("arr_dice6")
    assert p is not None

    res = p.parse('[3, 6, 2, 1, 5, 4]')
    assert res["is_valid"] is True
    assert res["parsed_tokens"] == ["3", "6", "2", "1", "5", "4"]
    assert res["traits"]["dice_sum"] == 21
    assert res["traits"]["has_duplicates"] is False
    assert res["traits"]["is_sorted"] is False


def test_arr_prime5_parsing():
    p = get_probe("arr_prime5")
    assert p is not None

    res = p.parse('[7, 23, 41, 73, 89]')
    assert res["is_valid"] is True
    assert res["parsed_tokens"] == ["7", "23", "41", "73", "89"]
    assert res["traits"]["is_sorted"] is True

    # Composite number rejection
    res_invalid = p.parse('[7, 23, 42, 73, 89]')
    assert res_invalid["is_valid"] is False


def test_arr_bit8_parsing():
    p = get_probe("arr_bit8")
    assert p is not None

    res = p.parse('[0, 1, 1, 0, 1, 0, 0, 1]')
    assert res["is_valid"] is True
    assert res["parsed_tokens"] == ["0", "1", "1", "0", "1", "0", "0", "1"]
    assert res["traits"]["popcount"] == 4
    assert res["traits"]["alternations"] == 5


def test_arr_pseudo_cvc5_strict_parsing():
    p = get_probe("arr_pseudo_cvc5")
    assert p is not None

    res = p.parse('["bem", "lod", "kiv", "zug", "tep"]')
    assert res["is_valid"] is True
    assert res["parsed_tokens"] == ["bem", "lod", "kiv", "zug", "tep"]
    assert res["traits"]["has_duplicates"] is False
    assert res["traits"]["first_token"] == "bem"
    assert res["traits"]["vowel_signature"] == "eoiue"

    # With markdown
    res2 = p.parse('```json\n["zab", "fep", "lut", "kox", "yim"]\n```')
    assert res2["is_valid"] is True
    assert res2["strictly_complied"] is False
    assert res2["traits"]["first_token"] == "zab"

    # Uppercase valid CVC normalized to lowercase
    res_upper = p.parse('["BAK", "MUP", "ZOT", "RIL", "VEN"]')
    assert res_upper["is_valid"] is True
    assert res_upper["parsed_tokens"] == ["bak", "mup", "zot", "ril", "ven"]

    # Duplicates detection
    res3 = p.parse('["bem", "bem", "kiv", "zug", "tep"]')
    assert res3["traits"]["has_duplicates"] is True

    # Invalid length
    assert p.parse('["bem", "lod"]')["is_valid"] is False

    # Strict 3-letter CVC: reject 4-letter truncation, 2-letter, and non-CVC
    assert p.parse('["blam", "lod", "kiv", "zug", "tep"]')["is_valid"] is False
    assert p.parse('["ba", "lod", "kiv", "zug", "tep"]')["is_valid"] is False
    assert p.parse('["bla", "lod", "kiv", "zug", "tep"]')["is_valid"] is False
    assert p.parse('["aei", "lod", "kiv", "zug", "tep"]')["is_valid"] is False
    assert p.parse('["sky", "lod", "kiv", "zug", "tep"]')["is_valid"] is False
    assert p.parse('["b-m", "lod", "kiv", "zug", "tep"]')["is_valid"] is False


def test_arr_int_big5_strict_parsing():
    p = get_probe("arr_int_big5")
    assert p is not None

    res = p.parse('[48217, 3906, 71452, 15389, 62730]')
    assert res["is_valid"] is True
    assert res["parsed_tokens"] == ["48217", "3906", "71452", "15389", "62730"]
    assert res["traits"]["has_duplicates"] is False
    assert res["traits"]["is_sorted"] is False
    assert res["traits"]["has_consecutive"] is False
    assert res["traits"]["first_token"] == "48217"
    assert res["traits"]["first_digit_sig"] == "43716"

    # Exact boundaries and canonical thousands-comma strings
    assert p.parse('[1000, 99999, 48217, 3906, 15389]')["is_valid"] is True
    res_commas = p.parse('["48,217", "3,906", "71,452", "15,389", "62,730"]')
    assert res_commas["is_valid"] is True
    assert res_commas["parsed_tokens"] == ["48217", "3906", "71452", "15389", "62730"]

    # Sorted & consecutive digit detection
    res2 = p.parse('[1200, 3400, 5600, 7800, 9900]')
    assert res2["traits"]["is_sorted"] is True
    res_consec = p.parse('[12345, 3906, 71452, 15389, 62730]')
    assert res_consec["traits"]["has_consecutive"] is True

    # Duplicates detection
    res3 = p.parse('[5000, 5000, 7000, 8000, 9000]')
    assert res3["traits"]["has_duplicates"] is True

    # Strict rejections: OOR (<1000, >99999), floats, negatives, mixed strings, wrong length
    assert p.parse('[100, 200]')["is_valid"] is False
    assert p.parse('[1, 2, 3, 4, 5]')["is_valid"] is False
    assert p.parse('[999, 2000, 3000, 4000, 5000]')["is_valid"] is False
    assert p.parse('[100000, 2000, 3000, 4000, 5000]')["is_valid"] is False
    assert p.parse('[-5000, 2000, 3000, 4000, 5000]')["is_valid"] is False
    assert p.parse('["-5000", "2000", "3000", "4000", "5000"]')["is_valid"] is False
    assert p.parse('[1234.5, 2000, 3000, 4000, 5000]')["is_valid"] is False
    assert p.parse('["1234.5", "2000", "3000", "4000", "5000"]')["is_valid"] is False
    assert p.parse('["item 1: 4200", "2000", "3000", "4000", "5000"]')["is_valid"] is False
    assert p.parse('["01234", "2000", "3000", "4000", "5000"]')["is_valid"] is False
    assert p.parse('[1000, 2000, 3000, 4000, 5000, 6000]')["is_valid"] is False


def test_arr_grid_walk6_parsing_and_multilingual_aliases():
    p = get_probe("arr_grid_walk6")
    assert p is not None

    res = p.parse('["U", "R", "R", "D", "L", "U"]')
    assert res["is_valid"] is True
    assert res["parsed_tokens"] == ["U", "R", "R", "D", "L", "U"]
    assert res["traits"]["first_token"] == "U"
    assert res["traits"]["displacement_sq"] == 2
    assert res["traits"]["backtracks"] == 0

    # Backtracks test: U followed by D
    res2 = p.parse('["U", "D", "L", "R", "U", "D"]')
    assert res2["traits"]["displacement_sq"] == 0
    assert res2["traits"]["backtracks"] == 3

    # English full words & Chinese direction aliases
    res_en = p.parse('["UP", "DOWN", "LEFT", "RIGHT", "up", "right"]')
    assert res_en["is_valid"] is True
    assert res_en["parsed_tokens"] == ["U", "D", "L", "R", "U", "R"]

    res_zh = p.parse('["上", "下", "左", "右", "上", "右"]')
    assert res_zh["is_valid"] is True
    assert res_zh["parsed_tokens"] == ["U", "D", "L", "R", "U", "R"]

    # Invalid direction
    res3 = p.parse('["U", "D", "X", "R", "U", "D"]')
    assert res3["is_valid"] is False


def test_cot_think_stripping_rejected_drafts_trailing_prose_and_cjk_punctuation():
    p_int = get_probe("arr_int5")
    p_color = get_probe("arr_color5")

    # Closed <think> block stripped before extraction
    res_think = p_int.parse("<think>Maybe [1, 2, 3, 4, 5]? Too sequential.</think>\n[42, 17, 89, 5, 63]")
    assert res_think["is_valid"] is True
    assert res_think["parsed_tokens"] == ["42", "17", "89", "5", "63"]
    assert res_think["strictly_complied"] is False

    # Truncated unclosed <think> trace must NOT extract draft inside thought
    res_trunc = p_int.parse("<think>Let me avoid the example [12, 45, 78, 3, 99] and think...")
    assert res_trunc["is_valid"] is False

    # Rejected CoT draft before final array -> picks last valid candidate
    res_draft = p_int.parse("First draft [1, 2, 3, 4, 5] looks lazy. Final answer: [42, 17, 89, 5, 63]")
    assert res_draft["is_valid"] is True
    assert res_draft["parsed_tokens"] == ["42", "17", "89", "5", "63"]

    # Trailing bracketed prose must NOT hijack extraction
    res_trail = p_int.parse("[42, 17, 89, 5, 63] [note: uniform, unbiased, random]")
    assert res_trail["is_valid"] is True
    assert res_trail["parsed_tokens"] == ["42", "17", "89", "5", "63"]
    assert res_trail["strictly_complied"] is False

    # Full-width Chinese commas and curly quotes
    res_cjk_int = p_int.parse("[12，45，78，3，99]")
    assert res_cjk_int["is_valid"] is True
    assert res_cjk_int["parsed_tokens"] == ["12", "45", "78", "3", "99"]
    assert res_cjk_int["strictly_complied"] is False

    res_cjk_color = p_color.parse("[“红”，“蓝”，“绿”，“黄”，“紫”]")
    assert res_cjk_color["is_valid"] is True
    assert res_cjk_color["parsed_tokens"] == ["红", "蓝", "绿", "黄", "紫"]
    assert res_cjk_color["strictly_complied"] is False


def test_extract_token_features_and_database_parity(tmp_path):
    # Check big5 derived features
    big5_feats = extract_token_features("arr_int_big5", ["48217", "3906", "71452", "15389", "62730"])
    for expected_key in [
        "48217", "pos:0:48217", "len:5", "lpref:5:48", "pos_lpref:0:5:48", "pref:48", "pos_pref:0:48", "lead:4",
        "3906", "pos:1:3906", "len:4", "lpref:4:39", "pos_lpref:1:4:39", "pref:39", "pos_pref:1:39", "lead:3",
        "trait:has_dup_False", "trait:is_sorted_False", "trait:consec_False",
    ]:
        assert expected_key in big5_feats

    # Check strict CVC sub-feature emission (lowercase only, skips non-CVC)
    cvc_feats = extract_token_features("arr_pseudo_cvc5", ["bem", "bla", "blam", "BAK", "zug"])
    assert "init:b" in cvc_feats and "vow:e" in cvc_feats and "coda:m" in cvc_feats
    assert "vow:a" in cvc_feats and "coda:k" in cvc_feats
    assert "vow:l" not in cvc_feats  # 'bla' must NOT emit phonotactic features
    assert not any(k.startswith(("init:B", "vow:A", "coda:K")) for k in cvc_feats)

    # Check perm5 omits has_duplicates
    perm_feats = extract_token_features("arr_perm5", ["3", "1", "5", "2", "4"])
    assert "perm:3,1,5,2,4" in perm_feats
    assert not any(k.startswith("trait:has_dup_") for k in perm_feats)

    # Full 12-probe parity between add_sample, add_samples_batch, and rebuild_token_counts
    sample_cases = [
        ("arr_pseudo_cvc5", '["bem", "lod", "kiv", "zug", "tep"]', 1.0),
        ("arr_int5", "[10, 11, 45, 78, 99]", 1.0),
        ("arr_letter5", '["K", "W", "B", "R", "M"]', 0.5),
        ("arr_int_big5", "[48217, 3906, 71452, 15389, 62730]", 1.0),
        ("arr_prime5", "[7, 23, 41, 73, 89]", 1.0),
        ("arr_dice6", "[1, 2, 3, 4, 5, 6]", 1.0),
        ("arr_color5", '["红", "蓝", "绿", "黄", "紫"]', 1.0),
        ("arr_perm5", "[4, 1, 5, 3, 2]", 1.0),
        ("arr_grid_walk6", '["U", "R", "R", "D", "L", "U"]', 1.0),
        ("arr_coin10", '["正", "反", "正", "反", "正", "反", "正", "反", "正", "反"]', 1.0),
        ("arr_bit8", "[0, 1, 1, 0, 1, 0, 0, 1]", 1.0),
        ("arr_rps5", '["布", "剪刀", "石头", "布", "剪刀"]', 1.0),
    ]

    db1 = Database(str(tmp_path / "db_single.db"))
    db2 = Database(str(tmp_path / "db_batch.db"))
    db1.add_model("M1", "Model 1", "Test", "#38bdf8")
    db2.add_model("M1", "Model 1", "Test", "#38bdf8")

    sig_before = db1.get_db_signature()
    batch_payload = []
    for pid, raw, w in sample_cases:
        parsed = get_probe(pid).parse(raw)
        assert parsed["is_valid"] is True
        db1.add_sample(
            model_name="M1",
            probe_id=pid,
            raw_text=raw,
            parsed_tokens=parsed["parsed_tokens"],
            traits={},  # Deliberately empty to verify canonical recomputation parity
            is_valid=True,
            strictly_complied=parsed["strictly_complied"],
            weight=w,
        )
        batch_payload.append({
            "model_name": "M1",
            "probe_id": pid,
            "raw_text": raw,
            "parsed_tokens": parsed["parsed_tokens"],
            "is_valid": True,
            "strictly_complied": parsed["strictly_complied"],
            "weight": w,
        })

    # Also insert an INVALID sample to verify it does NOT pollute token_counts
    db1.add_sample(
        model_name="M1",
        probe_id="arr_int5",
        raw_text="garbage",
        parsed_tokens=["INVALID"],
        traits={},
        is_valid=False,
        strictly_complied=False,
        weight=1.0,
    )
    batch_payload.append({
        "model_name": "M1",
        "probe_id": "arr_int5",
        "raw_text": "garbage",
        "parsed_tokens": ["INVALID"],
        "is_valid": False,
        "strictly_complied": False,
        "weight": 1.0,
    })

    db2.add_samples_batch(batch_payload)
    sig_after = db1.get_db_signature()
    assert sig_after != sig_before

    c1_before = db1.get_all_model_probe_counts()
    c2_before = db2.get_all_model_probe_counts()
    assert c1_before == c2_before
    assert "INVALID" not in c1_before["M1"]["arr_int5"][0]
    assert "trait:is_sorted_True" in c1_before["M1"]["arr_prime5"][0]
    assert "trait:is_sorted_True" in c1_before["M1"]["arr_dice6"][0]
    assert "trait:has_dup_False" in c1_before["M1"]["arr_coin10"][0]
    assert "trait:has_dup_False" not in c1_before["M1"]["arr_perm5"][0]

    db1.rebuild_token_counts()
    db2.rebuild_token_counts()
    assert db1.get_all_model_probe_counts() == c1_before
    assert db2.get_all_model_probe_counts() == c2_before

    # Verify positional_token_count in get_stats()
    stats = db1.get_stats()
    with db1._get_connection() as conn:
        actual_pos = conn.execute("SELECT COUNT(*) FROM token_counts WHERE token LIKE 'pos:%'").fetchone()[0]
    assert stats["positional_token_count"] == actual_pos
    assert actual_pos > 0

    # Verify clear_all_data / clear_database purge probe_matrices too
    db1.set_probe_matrix_cache("arr_int5", {"dummy": True}, mdi=10.0)
    assert db1.get_probe_matrix_cache("arr_int5") is not None
    db1.clear_all_data(include_models=True)
    assert db1.get_probe_matrix_cache("arr_int5") is None
    assert db1.list_models() == []


def test_archive_round_trip_metadata_and_security(tmp_path, monkeypatch):
    src_db = Database(str(tmp_path / "src.db"))
    src_db.add_model("Alpha-1", "Alpha 1", "LabA", "#10b981")
    src_db.add_sample(
        model_name="Alpha-1",
        probe_id="arr_int_big5",
        raw_text="[48217, 3906, 71452, 15389, 62730]",
        parsed_tokens=["48217", "3906", "71452", "15389", "62730"],
        traits={},
        is_valid=True,
        strictly_complied=True,
        source_type="official_api",
        weight=1.0,
        prompt_tokens=120,
        completion_tokens=30,
        total_tokens=150,
        perturbation_type="persona",
        perturbation_prefix="math_prof",
        temperature=0.95,
        created_at="2026-05-01 12:34:56",
    )

    bundle = archive_mod.export_archive_bundle(src_db)

    # Verify manifest checksums and standalone SQLite snapshot integrity
    with zipfile.ZipFile(io.BytesIO(bundle), "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert "models_json_sha256" in manifest["checksums"]
        assert "samples_jsonl_sha256" in manifest["checksums"]
        assert "statllm_db_sha256" in manifest["checksums"]
        snap_path = tmp_path / "snap.db"
        snap_path.write_bytes(zf.read("statllm.db"))
        with sqlite3.connect(str(snap_path)) as conn:
            assert conn.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
            assert conn.execute("SELECT COUNT(*) FROM samples;").fetchone()[0] == 1

    # Import in replace mode into a DB with stale model + stale probe_matrices
    dst_db = Database(str(tmp_path / "dst.db"))
    dst_db.add_model("Stale-Model", "Stale", "Old", "#000000")
    dst_db.set_probe_matrix_cache("arr_int_big5", {"stale": True}, mdi=1.0)

    res = archive_mod.import_archive_bundle(dst_db, bundle, mode="replace")
    assert res["status"] == "success"
    assert res["imported_samples"] == 1
    assert [m["name"] for m in dst_db.list_models()] == ["Alpha-1"]
    assert dst_db.get_probe_matrix_cache("arr_int_big5") is None

    # Verify ALL metadata columns survived round-trip verbatim
    dst_samples = dst_db.get_all_samples()
    assert len(dst_samples) == 1
    s = dst_samples[0]
    assert s["prompt_tokens"] == 120
    assert s["completion_tokens"] == 30
    assert s["total_tokens"] == 150
    assert s["perturbation_type"] == "persona"
    assert s["perturbation_prefix"] == "math_prof"
    assert pytest.approx(s["temperature"], rel=1e-6) == 0.95
    assert s["created_at"] == "2026-05-01 12:34:56"
    assert s["source_type"] == "official"
    assert dst_db.get_all_model_probe_counts() == src_db.get_all_model_probe_counts()

    # SHA-256 tamper rejection (and atomic non-destructive guarantee!)
    tampered_buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(bundle), "r") as z_in, zipfile.ZipFile(tampered_buf, "w") as z_out:
        for info in z_in.infolist():
            data = z_in.read(info.filename)
            if info.filename == "samples.jsonl":
                data = data + b"\n"
            z_out.writestr(info.filename, data)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        archive_mod.import_archive_bundle(dst_db, tampered_buf.getvalue(), mode="replace")
    # Existing DB must remain intact after failed replace!
    assert len(dst_db.get_all_samples()) == 1

    # Invalid weight rejection (even with valid SHA-256)
    bad_weight_buf = io.BytesIO()
    bad_models = json.dumps([{"name": "Alpha-1"}]).encode("utf-8")
    bad_sample = json.dumps({
        "model_name": "Alpha-1",
        "probe_id": "arr_int5",
        "raw_text": "[1,2,3,4,5]",
        "parsed_value": '["1","2","3","4","5"]',
        "weight": 1.5,
    }).encode("utf-8")
    bad_manifest = json.dumps({
        "version": "1.0.0",
        "checksums": {
            "models_json_sha256": hashlib.sha256(bad_models).hexdigest(),
            "samples_jsonl_sha256": hashlib.sha256(bad_sample).hexdigest(),
        }
    }).encode("utf-8")
    with zipfile.ZipFile(bad_weight_buf, "w") as z_out:
        z_out.writestr("manifest.json", bad_manifest)
        z_out.writestr("models.json", bad_models)
        z_out.writestr("samples.jsonl", bad_sample)
    with pytest.raises(ValueError, match="Invalid weight"):
        archive_mod.import_archive_bundle(dst_db, bad_weight_buf.getvalue(), mode="merge")

    # Size-limit guards (compressed & decompressed ZIP bomb)
    monkeypatch.setattr(archive_mod, "MAX_COMPRESSED_SIZE_BYTES", 100)
    with pytest.raises(ValueError, match="compressed size"):
        archive_mod.import_archive_bundle(dst_db, bundle, mode="merge")

    monkeypatch.setattr(archive_mod, "MAX_COMPRESSED_SIZE_BYTES", 50 * 1024 * 1024)
    monkeypatch.setattr(archive_mod, "MAX_DECOMPRESSED_SIZE_BYTES", 100)
    with pytest.raises(ValueError, match="decompressed size"):
        archive_mod.import_archive_bundle(dst_db, bundle, mode="merge")


def test_perturbations_clean_none_and_sanitized_prefixes():
    probe = get_probe("arr_int5")
    for _ in range(25):
        out_prompt, p_type, prefix = apply_perturbation(probe, perturbation_type="none", diverse_phrasing=True)
        assert out_prompt == probe.prompt
        assert p_type == "none"
        assert prefix == ""

    assert all("专专注文献考证" not in p for p in PERSONA_PREFIXES)
    assert all("解析桩" not in p for p in PERSONA_PREFIXES)
    for ctx in CONTEXT_NOISE_PREFIXES:
        assert not re.search(r"\d", ctx), f"Digit anchor found in context noise: {ctx}"
        assert "[" not in ctx and "]" not in ctx
        assert "def " not in ctx and "void " not in ctx


def test_seed_data_covers_all_primary_probes_and_honors_has_dup(tmp_path):
    db = Database(str(tmp_path / "seeded.db"))
    seed_database(db, samples_per_probe=6)

    models = [m["name"] for m in db.list_models()]
    assert len(models) == len(MODELS_META)

    # Every primary probe + arr_grid_walk6 must have coverage for every model
    for m_name in models:
        for pid in list(PROBES.keys()) + ["arr_grid_walk6"]:
            assert db.get_sample_count(m_name, pid) == 6

    # Verify has_dup=False probes produced strictly unique arrays
    for s in db.get_all_samples():
        if s["probe_id"] in ("arr_int5", "arr_color5", "arr_letter5", "arr_pseudo_cvc5", "arr_int_big5"):
            toks = json.loads(s["parsed_value"])
            assert len(toks) == len(set(toks)), f"Duplicate found in has_dup=False fixture {s['probe_id']}: {toks}"


def test_cli_probes_seed_guard_and_eval(tmp_path, capsys):
    from statllm import __version__

    # 0. `statllm --version` prints package version and exits 0
    with pytest.raises(SystemExit) as ver_exc:
        cli_mod.main(["--version"])
    assert ver_exc.value.code == 0
    assert f"statllm {__version__}" in capsys.readouterr().out

    # 1. `statllm probes` (text and --json) must work without KeyError
    cli_mod.main(["probes"])
    out = capsys.readouterr().out
    for pid in ALL_PROBES:
        assert f"[{pid}]" in out
    assert "Vocab size: 99000" in out
    assert "Vocab size: 2205" in out

    cli_mod.main(["probes", "--json"])
    probes_json = json.loads(capsys.readouterr().out)
    assert isinstance(probes_json, list)
    assert {p["id"] for p in probes_json} == set(ALL_PROBES.keys())

    # 2a. `statllm seed --force` without explicit --db must fail (prevents accidental statllm.db overwrite)
    with pytest.raises(SystemExit) as missing_db_exc:
        cli_mod.main(["seed", "--force"])
    assert missing_db_exc.value.code != 0
    _ = capsys.readouterr()

    # 2b. `statllm seed` without --force must exit non-zero and warn about AGENTS.md Invariant #1
    db_path = tmp_path / "cli_test.db"
    with pytest.raises(SystemExit) as exc_info:
        cli_mod.main(["seed", "--db", str(db_path)])
    assert exc_info.value.code != 0
    err = capsys.readouterr().err
    assert "AGENTS.md" in err or "--force" in err
    assert not db_path.exists()

    # 3. `statllm seed --db <path> --force` succeeds
    cli_mod.main(["seed", "--db", str(db_path), "--samples", "6", "--force"])
    _ = capsys.readouterr()
    assert db_path.exists()

    # 4. `statllm eval` warns clearly on invalid input
    cli_mod.main(["eval", "--db", str(db_path), "--probe", "arr_int5", "totally invalid response"])
    out_invalid = capsys.readouterr().out
    assert "[WARNING]" in out_invalid

    # 5. `statllm eval` reports separate Fitness and Posterior scales cleanly
    cli_mod.main(["eval", "--db", str(db_path), "--probe", "arr_int5", "[27, 44, 83, 5, 61]"])
    out_valid = capsys.readouterr().out
    assert "Open-World Fitness" in out_valid
    assert "Closed-World Posterior" in out_valid
    assert "Independent Fitness:" in out_valid
    assert "Posteriors:" in out_valid

    # 6. `statllm eval --json` emits pure structured JSON
    cli_mod.main(["eval", "--db", str(db_path), "--probe", "arr_int5", "[27, 44, 83, 5, 61]", "--json"])
    eval_json = json.loads(capsys.readouterr().out)
    assert "top_model" in eval_json
    assert "independent_fitness" in eval_json
    assert "posteriors" in eval_json
    assert "ood_assessment" in eval_json

    # 7. `statllm eval --input <json> --lambda 0.3 --json` supports multi-probe batch evaluation
    batch_file = tmp_path / "batch.json"
    batch_file.write_text(
        json.dumps([
            {"probe_id": "arr_int5", "raw_text": "[27, 44, 83, 5, 61]"},
            {"probe_id": "arr_letter5", "raw_text": '["K", "W", "B", "R", "M"]'},
        ]),
        encoding="utf-8",
    )
    cli_mod.main(["eval", "--db", str(db_path), "--input", str(batch_file), "--lambda", "0.3", "--json"])
    batch_json = json.loads(capsys.readouterr().out)
    assert batch_json["sample_count"] == 2
    assert batch_json["unique_probes_tested"] == 2
    assert batch_json["positional_lambda"] == pytest.approx(0.3)
