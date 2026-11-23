"""
StatLLM Dimension Reduction & Clustering Visualizer for Array Probes.

Embeds multi-probe model fingerprints onto the Hellinger sphere (v_i = sqrt(p_i))
with strict per-feature-group simplex normalization, unit-balanced probe blocks,
weighted empirical bootstrap clouds, and non-circular neutral-mean user projection.
"""

from collections import defaultdict
import json
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.decomposition import PCA

from statllm.database import Database
from statllm.probes import PROBES


CVC_CONSONANTS = "bcdfghjklmnpqrstvwxyz"
CVC_VOWELS = "aeiou"
_CVC_C_SET = frozenset(CVC_CONSONANTS)
_CVC_V_SET = frozenset(CVC_VOWELS)


def _is_valid_cvc(tok: str) -> bool:
    return len(tok) == 3 and tok[0] in _CVC_C_SET and tok[1] in _CVC_V_SET and tok[2] in _CVC_C_SET


def _is_valid_big5(tok: str) -> bool:
    return len(tok) in (4, 5) and tok.isdigit() and 1000 <= int(tok) <= 99999


class ClusterProjector:
    def __init__(self, db: Database):
        self.db = db
        self.pca: Optional[PCA] = None
        self.feature_keys: List[Tuple[str, str]] = []
        self.probe_slices: Dict[str, Tuple[int, int]] = {}
        # Each probe maps to a list of (group_start, group_end, group_weight) simplex blocks
        self.probe_feature_groups: Dict[str, List[Tuple[int, int, float]]] = {}
        self.mean_vec: Optional[np.ndarray] = None
        self.explained_variance_ratio: List[float] = [0.0, 0.0]
        self.model_centers_2d: Dict[str, List[float]] = {}
        self.model_clouds_2d: Dict[str, List[List[float]]] = {}
        self.model_base_vecs: Dict[str, np.ndarray] = {}
        self._last_observed_pca_probes: Optional[List[str]] = None
        self.is_fitted = False

    def _build_feature_vocabulary(self) -> None:
        self.feature_keys = []
        self.probe_slices = {}
        self.probe_feature_groups = {}
        cur_idx = 0

        for pid, probe in PROBES.items():
            st = cur_idx
            groups: List[Tuple[int, int, float]] = []

            if probe.allowed_elements:
                g_st = cur_idx
                for val in probe.allowed_elements:
                    self.feature_keys.append((pid, val))
                    cur_idx += 1
                groups.append((g_st, cur_idx, 1.0))
            elif pid == "arr_pseudo_cvc5":
                # Lowercase CVC phonotactic simplexes matching probes.py & database.py
                g_st = cur_idx
                for c in CVC_CONSONANTS:
                    self.feature_keys.append((pid, f"init:{c}"))
                    cur_idx += 1
                groups.append((g_st, cur_idx, 1.0))

                g_st = cur_idx
                for v in CVC_VOWELS:
                    self.feature_keys.append((pid, f"vow:{v}"))
                    cur_idx += 1
                groups.append((g_st, cur_idx, 1.0))

                g_st = cur_idx
                for c in CVC_CONSONANTS:
                    self.feature_keys.append((pid, f"coda:{c}"))
                    cur_idx += 1
                groups.append((g_st, cur_idx, 1.0))
            elif pid == "arr_int_big5":
                # Distinct simplexes: digit-length, leading digit, 2-digit prefix
                g_st = cur_idx
                self.feature_keys.append((pid, "len:4"))
                self.feature_keys.append((pid, "len:5"))
                cur_idx += 2
                groups.append((g_st, cur_idx, 0.5))

                g_st = cur_idx
                for d in range(1, 10):
                    self.feature_keys.append((pid, f"lead:{d}"))
                    cur_idx += 1
                groups.append((g_st, cur_idx, 0.5))

                g_st = cur_idx
                for p in range(10, 100):
                    self.feature_keys.append((pid, f"pref:{p}"))
                    cur_idx += 1
                groups.append((g_st, cur_idx, 1.0))

            # Behavioral trait simplex (small balanced weight so 2 binary dims never overpower token dims)
            g_st = cur_idx
            self.feature_keys.append((pid, "trait:has_dup_True"))
            self.feature_keys.append((pid, "trait:has_dup_False"))
            cur_idx += 2
            groups.append((g_st, cur_idx, 0.15))

            self.probe_slices[pid] = (st, cur_idx)
            self.probe_feature_groups[pid] = groups

    @staticmethod
    def _accumulate_sample_tokens(
        pid: str,
        toks: List[Any],
        cnt: Dict[str, float],
        weight: float = 1.0,
    ) -> None:
        w = max(0.0, float(weight))
        for tok in toks:
            tok_str = str(tok).strip().lower() if pid == "arr_pseudo_cvc5" else str(tok)
            cnt[tok_str] += w
            if pid == "arr_pseudo_cvc5" and _is_valid_cvc(tok_str):
                cnt[f"init:{tok_str[0]}"] += w
                cnt[f"vow:{tok_str[1]}"] += w
                cnt[f"coda:{tok_str[2]}"] += w
            elif pid == "arr_int_big5":
                if _is_valid_big5(tok_str):
                    cnt[f"len:{len(tok_str)}"] += w
                if len(tok_str) >= 1 and tok_str[0].isdigit():
                    cnt[f"lead:{tok_str[0]}"] += w
                if len(tok_str) >= 2 and tok_str[:2].isdigit():
                    cnt[f"pref:{tok_str[:2]}"] += w

    def _vectorize_probe_profile(
        self,
        counts_by_probe: Dict[str, Tuple[Dict[str, float], float]],
        adaptive_smoothing: bool = False,
    ) -> np.ndarray:
        """
        Builds a multi-probe fingerprint vector using Hellinger / square-root embedding.
        Each distinct feature group (primary tokens, CVC sub-features, big-int length/lead/prefix,
        behavioral traits) is strictly normalized onto its own probability simplex before sqrt(),
        and each probe block is normalized to unit L2 norm so every probe carries equal geometry weight.
        """
        d = len(self.feature_keys)
        vec = np.zeros(d, dtype=np.float64)

        for pid, (st, ed) in self.probe_slices.items():
            sub_vec = np.zeros(ed - st, dtype=np.float64)
            c_dict, _ = counts_by_probe.get(pid, ({}, 0.0))

            # Pre-rebuild fallback: derive len:4 / len:5 counts from primary big5 keys if absent
            synthesized_len: Optional[Dict[str, float]] = None
            if (
                pid == "arr_int_big5"
                and c_dict
                and c_dict.get("len:4", 0.0) <= 0.0
                and c_dict.get("len:5", 0.0) <= 0.0
            ):
                l4, l5 = 0.0, 0.0
                for k, w in c_dict.items():
                    if w > 0.0 and ":" not in k and _is_valid_big5(k):
                        if len(k) == 4:
                            l4 += w
                        else:
                            l5 += w
                if l4 > 0.0 or l5 > 0.0:
                    synthesized_len = {"len:4": l4, "len:5": l5}

            for g_st, g_ed, g_weight in self.probe_feature_groups[pid]:
                g_size = max(1, g_ed - g_st)
                g_counts = []
                g_tot = 0.0
                for idx in range(g_st, g_ed):
                    val = self.feature_keys[idx][1]
                    if synthesized_len is not None and val in synthesized_len:
                        c = synthesized_len[val]
                    else:
                        c = max(0.0, float(c_dict.get(val, 0.0)))
                    g_counts.append(c)
                    g_tot += c

                alpha = (0.25 * min(1.0, max(0.02, g_tot / 40.0))) if adaptive_smoothing else 0.25
                denom = g_tot + alpha * g_size
                scale = math.sqrt(g_weight)
                for offset, c in enumerate(g_counts):
                    prob = (c + alpha) / denom if denom > 0.0 else (1.0 / g_size)
                    sub_vec[(g_st - st) + offset] = math.sqrt(max(1e-12, prob)) * scale

            sub_norm = float(np.linalg.norm(sub_vec))
            if sub_norm > 0.0:
                vec[st:ed] = sub_vec / sub_norm

        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0.0 else vec

    def fit(self, n_points_per_model: Optional[int] = None):
        self._build_feature_vocabulary()
        matrix = self.db.get_all_model_probe_counts()
        models = self.db.list_models()
        model_names = [m["name"] for m in models] if models else list(matrix.keys())

        if len(model_names) < 2:
            self.is_fitted = False
            return

        all_samples = self.db.get_all_samples()
        pts_count = n_points_per_model if n_points_per_model is not None else 35

        model_probe_samples = defaultdict(lambda: defaultdict(list))
        for s in all_samples:
            if s.get("is_valid", 1):
                model_probe_samples[s["model_name"]][s["probe_id"]].append(s)

        has_empirical_samples = any(len(p_map) > 0 for p_map in model_probe_samples.values())

        rng = np.random.default_rng(2026)
        all_fit_vecs = []
        self.model_base_vecs = {}

        if has_empirical_samples:
            for m in model_names:
                base_vec = self._vectorize_probe_profile(matrix.get(m, {}))
                self.model_base_vecs[m] = base_vec
                all_fit_vecs.append(base_vec)

                p_samples_dict = model_probe_samples[m]
                for _ in range(pts_count):
                    b_cnts = {}
                    for pid in self.probe_slices.keys():
                        s_list = p_samples_dict.get(pid, [])
                        if not s_list:
                            continue
                        n_s = len(s_list)
                        sample_weights = np.array(
                            [max(1e-6, float(s.get("weight", 1.0))) for s in s_list],
                            dtype=np.float64,
                        )
                        probs = sample_weights / np.sum(sample_weights)
                        idxs = rng.choice(n_s, size=n_s, replace=True, p=probs)
                        cnt: Dict[str, float] = defaultdict(float)
                        tok_tot = 0.0
                        for idx_s in idxs:
                            s = s_list[int(idx_s)]
                            w = max(0.0, float(s.get("weight", 1.0)))
                            try:
                                toks = json.loads(s["parsed_value"])
                            except Exception:
                                toks = []
                            self._accumulate_sample_tokens(pid, toks, cnt, weight=w)
                            tok_tot += w * len(toks)
                            has_dup = len(toks) != len(set(toks))
                            cnt[f"trait:has_dup_{has_dup}"] += w
                        b_cnts[pid] = (cnt, tok_tot)
                    all_fit_vecs.append(self._vectorize_probe_profile(b_cnts))
        else:
            # Synthetic jitter fallback for minimal test fixtures without raw samples
            for m in model_names:
                base_vec = self._vectorize_probe_profile(matrix.get(m, {}))
                self.model_base_vecs[m] = base_vec
                all_fit_vecs.append(base_vec)
                d = len(self.feature_keys)
                for _ in range(pts_count):
                    noise = rng.normal(0, 0.03, size=d)
                    sample_vec = np.clip(base_vec + noise, 0.001, 1.0)
                    norm = float(np.linalg.norm(sample_vec))
                    all_fit_vecs.append(sample_vec / norm if norm > 0.0 else sample_vec)

        fit_arr = np.array(all_fit_vecs, dtype=np.float64)
        self.pca = PCA(n_components=2, random_state=2026)
        self.pca.fit(fit_arr)
        self.mean_vec = self.pca.mean_.copy()
        evr = getattr(self.pca, "explained_variance_ratio_", np.array([0.0, 0.0]))
        self.explained_variance_ratio = [
            round(float(evr[0]) * 100.0, 1) if len(evr) > 0 else 0.0,
            round(float(evr[1]) * 100.0, 1) if len(evr) > 1 else 0.0,
        ]

        # Compute distinct cluster centroids and 2D scatter clouds
        self.model_centers_2d = {}
        self.model_clouds_2d = {}

        block_size = pts_count + 1
        for i, m in enumerate(model_names):
            block = self.pca.transform(fit_arr[i * block_size : (i + 1) * block_size])
            center = block[0]
            cloud = block[1:]
            self.model_centers_2d[m] = [round(float(center[0]), 3), round(float(center[1]), 3)]
            self.model_clouds_2d[m] = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in cloud]

        self.is_fitted = True
        self._cached_base_clusters = self._build_clusters_payload()

    def _build_clusters_payload(self) -> List[Dict[str, Any]]:
        models_meta = {m["name"]: m for m in self.db.list_models()}
        clusters = []
        for m_name, points in self.model_clouds_2d.items():
            meta = models_meta.get(m_name, {})
            clusters.append({
                "model_name": m_name,
                "display_name": meta.get("display_name", m_name),
                "color": meta.get("color", "#3b82f6"),
                "center": self.model_centers_2d.get(m_name, [0.0, 0.0]),
                "sample_count": self.db.get_sample_count(m_name),
                "points": points,
            })
        return clusters

    def project_user_submission(
        self,
        parsed_submissions: List[Dict[str, Any]],
        posteriors: Optional[Dict[str, float]] = None,
    ) -> Optional[List[float]]:
        """
        Projects user submissions into 2D PCA space without circular posterior bias.

        - `posteriors` is accepted solely for backward API compatibility and is NEVER used
          to impute unobserved probes or shrink observed probes toward predicted models.
        - Observed probe slices use the query's pure empirical Hellinger embedding.
        - Unobserved probe slices are imputed with the neutral grand mean `self.mean_vec[st:ed]`
          (contributing exact 0 centered residual and zero directional bias toward any model).
        - Returns None when 0 PCA-indexed core probes are present in `parsed_submissions`.
        """
        _ = posteriors  # Intentionally unused: prevents circular visual confirmation bias.

        if not self.is_fitted or self.pca is None or self.mean_vec is None or not self.feature_keys:
            self.fit()
            if not self.is_fitted or self.pca is None or self.mean_vec is None:
                self._last_observed_pca_probes = []
                return None

        user_counts: Dict[str, Tuple[Dict[str, float], float]] = {}
        for s in parsed_submissions:
            pid = s.get("probe_id")
            if not pid or pid not in self.probe_slices:
                continue
            if s.get("is_valid") is False:
                continue
            toks = s.get("parsed_tokens", [])
            if not toks or toks == ["INVALID"]:
                continue

            if pid not in user_counts:
                user_counts[pid] = (defaultdict(float), 0.0)
            cnt, tot = user_counts[pid]
            self._accumulate_sample_tokens(pid, toks, cnt, weight=1.0)
            traits = s.get("traits", {})
            if "has_duplicates" in traits:
                cnt[f"trait:has_dup_{traits['has_duplicates']}"] += 1.0
            else:
                cnt[f"trait:has_dup_{len(toks) != len(set(toks))}"] += 1.0
            user_counts[pid] = (cnt, tot + len(toks))

        observed_pids = [pid for pid in self.probe_slices if user_counts.get(pid, ({}, 0.0))[1] > 0.0]
        self._last_observed_pca_probes = observed_pids

        if not observed_pids:
            return None

        raw_user_vec = self._vectorize_probe_profile(user_counts, adaptive_smoothing=True)

        # Initialize all slices to neutral grand mean (zero centered residual on unobserved probes)
        user_vec = self.mean_vec.copy()
        for pid in observed_pids:
            st, ed = self.probe_slices[pid]
            user_vec[st:ed] = raw_user_vec[st:ed]

        pt_2d = self.pca.transform(user_vec.reshape(1, -1))[0]
        return [round(float(pt_2d[0]), 3), round(float(pt_2d[1]), 3)]

    def get_cluster_data(
        self,
        user_point: Optional[List[float]] = None,
        observed_pca_probes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if not self.is_fitted or not hasattr(self, "_cached_base_clusters"):
            self.fit()

        clusters = getattr(self, "_cached_base_clusters", None)
        if clusters is None:
            clusters = self._build_clusters_payload()

        if observed_pca_probes is None:
            obs = list(self._last_observed_pca_probes) if self._last_observed_pca_probes is not None else []
        else:
            obs = list(observed_pca_probes)

        notice = None
        if user_point is None and self._last_observed_pca_probes is not None and len(obs) == 0:
            notice = {
                "en": "2D PCA maps the 5 core probes (Q1–Q5). No core probe responses were submitted, so the query star is omitted rather than fabricating a posterior-weighted position.",
                "zh": "2D PCA 空间基于 5 道核心主探针（Q1–Q5）构建。当前提交未包含核心主探针回答，为避免循环偏置，系统不合成伪定位星标。",
            }

        return {
            "clusters": clusters,
            "user_point": user_point,
            "explained_variance_ratio": list(self.explained_variance_ratio),
            "pca_probes": list(self.probe_slices.keys()),
            "observed_pca_probes": obs,
            "user_point_notice": notice,
        }
