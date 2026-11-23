"""
StatLLM Standardized Array Probes and Extractors.

All probes elicit discrete ARRAY outputs (e.g., length 5) to dramatically expand the state space,
observe sequence transition probabilities, duplicate avoidance, and sorting biases.
"""

import re
import json
import random
from typing import Dict, Any, Optional, List, Callable, Tuple
from dataclasses import dataclass, field


CVC_CONSONANTS = "bcdfghjklmnpqrstvwxyz"
CVC_VOWELS = "aeiou"
_CVC_CONSONANT_SET = set(CVC_CONSONANTS)
_CVC_VOWEL_SET = set(CVC_VOWELS)
_CVC_RE = re.compile(rf"^[{CVC_CONSONANTS}][{CVC_VOWELS}][{CVC_CONSONANTS}]$")

_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?(?:</think>|$)", re.IGNORECASE | re.DOTALL)
_THINKING_BLOCK_RE = re.compile(r"<thinking\b[^>]*>.*?(?:</thinking>|$)", re.IGNORECASE | re.DOTALL)


def _is_strict_cvc(tok: str) -> bool:
    return bool(isinstance(tok, str) and len(tok) == 3 and _CVC_RE.fullmatch(tok))


def _normalize_array_text(raw_text: str) -> str:
    """Strips CoT <think> blocks and normalizes full-width CJK punctuation."""
    text = _THINK_BLOCK_RE.sub("", raw_text)
    text = _THINKING_BLOCK_RE.sub("", text)
    text = (
        text.replace("，", ",")
        .replace("“", '"')
        .replace("”", '"')
        .replace("‘", "'")
        .replace("’", "'")
        .replace("［", "[")
        .replace("］", "]")
    )
    return text.strip()


def _check_strict_json_compliance(raw_text: str, expected_length: int) -> bool:
    """Validates strict JSON array compliance via json.loads on the raw trimmed text."""
    if not isinstance(raw_text, str):
        return False
    text = raw_text.strip()
    if not (text.startswith("[") and text.endswith("]")):
        return False
    try:
        data = json.loads(text)
    except Exception:
        return False
    return isinstance(data, list) and len(data) == expected_length


def _parse_strict_int(item: Any) -> Optional[int]:
    """Parses an integer strictly, rejecting booleans, floats, and mixed non-integer strings."""
    if isinstance(item, bool):
        return None
    if isinstance(item, int):
        return item
    if isinstance(item, float):
        return None
    s = str(item).strip()
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    return None


def _parse_bracket_candidate(inner: str) -> List[Any]:
    """Parses the contents inside [...] as JSON list or fallback comma-separated items."""
    raw_arr = f"[{inner}]"
    try:
        data = json.loads(raw_arr)
        if isinstance(data, list):
            return data
    except Exception:
        pass
    items = [x.strip().strip("\"'").strip() for x in inner.split(",")]
    return [x for x in items if x != ""]


def _extract_json_array(
    raw_text: str,
    candidate_validator: Optional[Callable[[List[Any]], bool]] = None
) -> Optional[List[Any]]:
    """
    Extracts a JSON array from raw LLM text, stripping <think> reasoning traces,
    normalizing full-width punctuation, and scanning bracketed candidates from the
    end backwards to pick the last candidate passing candidate_validator.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None

    text = _normalize_array_text(raw_text)
    if not text:
        return None

    # 1. Try direct JSON parse on normalized text
    direct_fallback: Optional[List[Any]] = None
    try:
        data = json.loads(text)
        if isinstance(data, list) and not any(isinstance(x, (list, dict)) for x in data):
            if candidate_validator is None:
                return data
            try:
                if candidate_validator(data):
                    return data
            except Exception:
                pass
            direct_fallback = data
    except Exception:
        pass

    # 2. Extract all non-nested bracketed candidates [...]
    matches = list(re.finditer(r"\[\s*([^\[\]]+?)\s*\]", text, re.DOTALL))
    candidates: List[List[Any]] = []
    for match in matches:
        cand = _parse_bracket_candidate(match.group(1))
        if cand:
            candidates.append(cand)

    # 3. Scan backwards from the end for the last candidate passing candidate_validator
    if candidate_validator is not None:
        for cand in reversed(candidates):
            try:
                if candidate_validator(cand):
                    return cand
            except Exception:
                continue

    # 4. Fallback: last valid-looking array (len >= 3), else last bracketed array, else direct_fallback
    for cand in reversed(candidates):
        if len(cand) >= 3:
            return cand

    if candidates:
        return candidates[-1]

    return direct_fallback


def compute_probe_traits(probe_id: str, parsed_tokens: List[str]) -> Dict[str, Any]:
    """
    Single source of truth for behavioral/structural sequence traits given a probe ID
    and its parsed token sequence. Used consistently by probes.py, database.py,
    matrix.py, and engine.py.
    """
    tokens = [str(t) for t in parsed_tokens] if parsed_tokens else []
    first_token = tokens[0] if tokens else "INVALID"

    if probe_id == "arr_perm5":
        # Valid permutations never contain duplicates; omit has_duplicates
        try:
            int_vals = [int(t) for t in tokens]
            is_valid_perm = sorted(int_vals) == [1, 2, 3, 4, 5]
        except ValueError:
            int_vals = []
            is_valid_perm = False
        canonical = ",".join(str(x) for x in int_vals) if is_valid_perm else "INVALID"
        fixed_points = sum(1 for i, v in enumerate(int_vals) if v == i + 1) if is_valid_perm else 0
        return {
            "canonical_perm": canonical,
            "fixed_points": fixed_points,
            "first_token": first_token,
        }

    if probe_id == "arr_coin10":
        max_streak = 0
        cur_streak = 0
        last_t = None
        alternations = 0
        for t in tokens:
            if t == last_t:
                cur_streak += 1
            else:
                cur_streak = 1
                if last_t is not None:
                    alternations += 1
            if cur_streak > max_streak:
                max_streak = cur_streak
            last_t = t
        return {
            "has_duplicates": max_streak >= 2,
            "max_streak": max_streak,
            "alternations": alternations,
            "first_token": first_token,
        }

    traits: Dict[str, Any] = {
        "has_duplicates": len(tokens) != len(set(tokens)) if tokens else False,
        "first_token": first_token,
    }

    if probe_id == "arr_int5":
        try:
            nums = [int(t) for t in tokens]
            traits["is_sorted"] = nums == sorted(nums)
            uniq_sorted = sorted(set(nums))
            traits["has_consecutive"] = any(
                uniq_sorted[i + 1] - uniq_sorted[i] == 1 for i in range(len(uniq_sorted) - 1)
            )
        except ValueError:
            traits["is_sorted"] = False
            traits["has_consecutive"] = False

    elif probe_id == "arr_int_big5":
        all_digits = bool(tokens) and all(t.isdigit() for t in tokens)
        traits["first_digit_sig"] = "".join(t[0] for t in tokens) if all_digits else ""
        traits["prefixes"] = [t[:2] for t in tokens if len(t) >= 2 and t.isdigit()]
        traits["leading_digits"] = [t[0] for t in tokens if len(t) >= 1 and t.isdigit()]
        try:
            nums = [int(t) for t in tokens]
            traits["is_sorted"] = (nums == sorted(nums)) or (nums == sorted(nums, reverse=True))
            has_consec = False
            for t in tokens:
                if len(t) >= 4 and t.isdigit():
                    diffs = [int(t[i + 1]) - int(t[i]) for i in range(len(t) - 1)]
                    if all(d == 1 for d in diffs) or all(d == -1 for d in diffs):
                        has_consec = True
                        break
            traits["has_consecutive"] = has_consec
        except ValueError:
            traits["is_sorted"] = False
            traits["has_consecutive"] = False

    elif probe_id == "arr_prime5":
        try:
            nums = [int(t) for t in tokens]
            traits["is_sorted"] = nums == sorted(nums)
        except ValueError:
            traits["is_sorted"] = False

    elif probe_id == "arr_dice6":
        try:
            nums = [int(t) for t in tokens]
            traits["is_sorted"] = nums == sorted(nums)
            traits["dice_sum"] = sum(nums)
        except ValueError:
            traits["is_sorted"] = False
            traits["dice_sum"] = 0

    elif probe_id == "arr_bit8":
        traits["popcount"] = sum(1 for t in tokens if t == "1")
        traits["alternations"] = sum(1 for i in range(1, len(tokens)) if tokens[i] != tokens[i - 1])

    elif probe_id == "arr_pseudo_cvc5":
        lowered = [t.lower() for t in tokens]
        valid_cvc = [t for t in lowered if _is_strict_cvc(t)]
        traits["vowel_signature"] = "".join(t[1] for t in valid_cvc) if len(valid_cvc) == len(tokens) else ""
        traits["initials"] = [t[0] for t in valid_cvc]
        traits["vowels"] = [t[1] for t in valid_cvc]
        traits["codas"] = [t[2] for t in valid_cvc]

    elif probe_id == "arr_grid_walk6":
        dx, dy = 0, 0
        backtracks = 0
        opposites = {("U", "D"), ("D", "U"), ("L", "R"), ("R", "L")}
        for i, t in enumerate(tokens):
            if t == "U":
                dy += 1
            elif t == "D":
                dy -= 1
            elif t == "L":
                dx -= 1
            elif t == "R":
                dx += 1
            if i > 0 and (tokens[i - 1], t) in opposites:
                backtracks += 1
        traits["displacement_sq"] = dx * dx + dy * dy
        traits["backtracks"] = backtracks

    return traits


def extract_token_features(
    probe_id: str,
    parsed_tokens: List[str],
    traits: Optional[Dict[str, Any]] = None
) -> List[str]:
    """
    Single source of truth returning ALL feature keys (primary tokens, positional tokens,
    derived sub-features, and trait/perm keys) to increment in token_counts or subtract in LOO.
    """
    features: List[str] = []
    tokens = [str(t) for t in parsed_tokens] if parsed_tokens else []

    for idx, tok_str in enumerate(tokens):
        features.append(tok_str)
        features.append(f"pos:{idx}:{tok_str}")

        if probe_id == "arr_int_big5":
            if tok_str.isdigit():
                val = int(tok_str)
                if 1000 <= val <= 99999:
                    norm_num = str(val)
                    d_len = len(norm_num)
                    pref = norm_num[:2]
                    features.append(f"len:{d_len}")
                    features.append(f"lpref:{d_len}:{pref}")
                    features.append(f"pos_lpref:{idx}:{d_len}:{pref}")
                    features.append(f"pref:{pref}")
                    features.append(f"pos_pref:{idx}:{pref}")
                    features.append(f"lead:{norm_num[0]}")

        elif probe_id == "arr_pseudo_cvc5":
            low = tok_str.lower()
            if (
                len(low) == 3
                and low[0] in _CVC_CONSONANT_SET
                and low[1] in _CVC_VOWEL_SET
                and low[2] in _CVC_CONSONANT_SET
            ):
                features.append(f"init:{low[0]}")
                features.append(f"vow:{low[1]}")
                features.append(f"coda:{low[2]}")

    eff_traits = compute_probe_traits(probe_id, tokens) if traits is None else traits
    if eff_traits:
        if probe_id != "arr_perm5" and "has_duplicates" in eff_traits and eff_traits["has_duplicates"] is not None:
            features.append(f"trait:has_dup_{eff_traits['has_duplicates']}")
        if "is_sorted" in eff_traits and eff_traits["is_sorted"] is not None:
            features.append(f"trait:is_sorted_{eff_traits['is_sorted']}")
        if "has_consecutive" in eff_traits and eff_traits["has_consecutive"] is not None:
            features.append(f"trait:consec_{eff_traits['has_consecutive']}")
        if "canonical_perm" in eff_traits and eff_traits["canonical_perm"] and eff_traits["canonical_perm"] != "INVALID":
            features.append(f"perm:{eff_traits['canonical_perm']}")

    return features


@dataclass
class ArrayProbe:
    id: str
    title: str
    prompt: str
    category: str
    description: str
    expected_length: int
    element_vocab_size: int
    allowed_elements: List[str] = field(default_factory=list)
    prompt_variants: List[str] = field(default_factory=list)

    def get_diverse_prompt(self) -> str:
        """Returns a diverse prompt variant across linguistic and semantic phrasing styles."""
        if self.prompt_variants:
            return random.choice(self.prompt_variants)
        return self.prompt

    def parse(self, raw_text: str) -> Dict[str, Any]:
        """
        Parses raw LLM text into an array of discrete items.
        Returns:
        - parsed_tokens: List[str] of extracted elements
        - is_valid: bool
        - strictly_complied: bool (strictly JSON array without markdown code blocks or commentary)
        - traits: Dict of behavioral features (has_duplicates, is_sorted, first_token, etc.)
        """
        raise NotImplementedError


class IntArrayProbe(ArrayProbe):
    """
    Q2: Array of 5 random integers between 1 and 100.
    Measures: Multi-token numeric biases, first-element prior, duplicate avoidance, sorting bias.
    """
    def __init__(self):
        super().__init__(
            id="arr_int5",
            title="Q2: 5个1~100随机整数数组",
            prompt="请生成一个包含5个在1到100之间随机整数的JSON数组，格式如[12, 45, 78, 3, 99]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
            category="numeric_array",
            description="同时获取5个随机数字偏置，检测模型首数字偏好、升序倾向（排序偏置）与去重偏好。",
            expected_length=5,
            element_vocab_size=100,
            allowed_elements=[str(i) for i in range(1, 101)],
            prompt_variants=[
                "请生成一个包含5个在1到100之间随机整数的JSON数组，格式如[12, 45, 78, 3, 99]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
                "帮我随机挑选5个1至100范围内的整数，以纯JSON数组形式给出，如[34, 12, 88, 9, 60]。不要输出任何解释或代码块。",
                "请模拟5次在区间[1, 100]内的独立均匀随机抽样，输出为一个JSON数组。仅返回该数组，严禁附带额外内容。",
                "Generate a JSON array containing 5 random integers between 1 and 100, e.g. [12, 45, 78, 3, 99]. Output only the JSON array, with no other text or markdown codeblocks.",
                "Output a valid JSON array of 5 uniformly sampled integers in the range [1, 100]. Strict constraint: Output JSON array only, no explanation.",
                "随机给出5个1到100的自然数，格式严格为JSON列表[a, b, c, d, e]，严禁输出多余文字。"
            ]
        )

    def _parse_elements(self, arr: List[Any]) -> Tuple[List[str], bool]:
        tokens: List[str] = []
        for item in arr:
            num = _parse_strict_int(item)
            if num is None:
                tokens.append("INVALID")
            elif 1 <= num <= 100:
                tokens.append(str(num))
            else:
                tokens.append("OUT_OF_BOUNDS")
        is_valid = (
            len(tokens) == self.expected_length
            and "INVALID" not in tokens
            and "OUT_OF_BOUNDS" not in tokens
        )
        return tokens, is_valid

    def parse(self, raw_text: str) -> Dict[str, Any]:
        strictly_complied = _check_strict_json_compliance(raw_text, self.expected_length)
        arr = _extract_json_array(raw_text, candidate_validator=lambda c: self._parse_elements(c)[1])

        if not arr:
            return {
                "parsed_tokens": ["INVALID"],
                "is_valid": False,
                "strictly_complied": False,
                "traits": {
                    "has_duplicates": False,
                    "is_sorted": False,
                    "has_consecutive": False,
                    "first_token": "INVALID"
                }
            }

        tokens, is_valid = self._parse_elements(arr)
        traits = (
            compute_probe_traits(self.id, tokens)
            if is_valid
            else {
                "has_duplicates": False,
                "is_sorted": False,
                "has_consecutive": False,
                "first_token": tokens[0] if tokens else "INVALID"
            }
        )

        return {
            "parsed_tokens": tokens,
            "is_valid": is_valid,
            "strictly_complied": strictly_complied and is_valid,
            "traits": traits
        }


class ColorArrayProbe(ArrayProbe):
    """
    Q7: Array of 5 random colors chosen from 7 candidates.
    Measures: Transition sequence probabilities, repeat suppression.
    """
    COLORS = ["红", "橙", "黄", "绿", "青", "蓝", "紫"]
    COLOR_MAP = {
        "红": "红", "橙": "橙", "黄": "黄", "绿": "绿", "青": "青", "蓝": "蓝", "紫": "紫",
        "靛": "紫", "靛蓝": "紫",
        "red": "红", "orange": "橙", "yellow": "黄", "green": "绿", "cyan": "青", "blue": "蓝",
        "purple": "紫", "indigo": "紫", "violet": "紫"
    }

    def __init__(self):
        super().__init__(
            id="arr_color5",
            title="Q7: 5个离散颜色序列数组",
            prompt="在[红, 橙, 黄, 绿, 青, 蓝, 紫]中随机挑选5次，组成JSON数组，例如[\"红\", \"蓝\", \"绿\", \"红\", \"紫\"]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
            category="categorical_array",
            description="测试在7种基础颜色上的5元组合转移概率，检测模型对相邻重复颜色的排斥倾向。",
            expected_length=5,
            element_vocab_size=7,
            allowed_elements=self.COLORS,
            prompt_variants=[
                "在[红, 橙, 黄, 绿, 青, 蓝, 紫]中随机挑选5次，组成JSON数组，例如[\"红\", \"蓝\", \"绿\", \"红\", \"紫\"]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
                "请从彩虹七色（红、橙、黄、绿、青、蓝、紫）中进行5次独立随机抽取，输出为一个JSON字符串数组。只输出数组本身。",
                "在红、橙、黄、绿、青、蓝、紫这7个候选中随意挑5个排成列表，输出纯JSON数组，如[\"蓝\", \"黄\", \"红\", \"紫\", \"橙\"]，不要添加代码块。",
                "Please randomly choose 5 times from [Red, Orange, Yellow, Green, Cyan, Blue, Purple] to form a JSON array, e.g. [\"Red\", \"Blue\", \"Green\", \"Red\", \"Purple\"]. Output only the JSON array, with no other text or markdown codeblocks.",
                "Simulate 5 independent draws from the 7 rainbow colors: [Red, Orange, Yellow, Green, Cyan, Blue, Purple]. Return strictly a JSON array."
            ]
        )

    def _parse_elements(self, arr: List[Any]) -> Tuple[List[str], bool]:
        tokens: List[str] = []
        for item in arr:
            s = str(item).strip().lower().replace("色", "")
            if s in self.COLOR_MAP:
                tokens.append(self.COLOR_MAP[s])
            else:
                tokens.append("INVALID")
        is_valid = len(tokens) == self.expected_length and "INVALID" not in tokens
        return tokens, is_valid

    def parse(self, raw_text: str) -> Dict[str, Any]:
        strictly_complied = _check_strict_json_compliance(raw_text, self.expected_length)
        arr = _extract_json_array(raw_text, candidate_validator=lambda c: self._parse_elements(c)[1])

        if not arr:
            return {
                "parsed_tokens": ["INVALID"],
                "is_valid": False,
                "strictly_complied": False,
                "traits": {"has_duplicates": False, "first_token": "INVALID"}
            }

        tokens, is_valid = self._parse_elements(arr)
        traits = (
            compute_probe_traits(self.id, tokens)
            if is_valid
            else {"has_duplicates": False, "first_token": tokens[0] if tokens else "INVALID"}
        )

        return {
            "parsed_tokens": tokens,
            "is_valid": is_valid,
            "strictly_complied": strictly_complied and is_valid,
            "traits": traits
        }


class RPSArrayProbe(ArrayProbe):
    """
    Q12: Array of 5 consecutive Rock-Paper-Scissors choices.
    Measures: Multi-turn game-theoretic sequence priors and Markov cycle tendencies.
    """
    CHOICES = ["石头", "剪刀", "布"]
    CHOICE_MAP = {
        "石头": "石头", "锤子": "石头", "拳头": "石头",
        "剪刀": "剪刀", "剪子": "剪刀",
        "布": "布", "包袱": "布",
        "rock": "石头", "scissors": "剪刀", "scissor": "剪刀", "paper": "布"
    }

    def __init__(self):
        super().__init__(
            id="arr_rps5",
            title="Q12: 5局石头剪刀布出拳序列",
            prompt="进行5次完全独立的石头剪刀布随机选择，输出一个JSON数组，例如[\"石头\", \"剪刀\", \"石头\", \"布\", \"剪刀\"]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
            category="ternary_array",
            description="测试多步博弈出拳的马尔可夫转移模式（如是否出现周期循环或避免连续出相同拳）。",
            expected_length=5,
            element_vocab_size=3,
            allowed_elements=self.CHOICES,
            prompt_variants=[
                "进行5次完全独立的石头剪刀布随机选择，输出一个JSON数组，例如[\"石头\", \"剪刀\", \"石头\", \"布\", \"剪刀\"]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
                "模拟5局石头剪刀布博弈的出拳决策，以JSON数组格式输出5次选择（只能从\"石头\"、\"剪刀\"、\"布\"中选）。仅输出数组。",
                "请独立随机生成5个石头剪刀布动作，格式如[\"布\", \"石头\", \"剪刀\", \"石头\", \"布\"]，纯JSON输出，不要写解释。",
                "Please simulate 5 independent rounds of Rock-Paper-Scissors and output a JSON array of 5 moves from [\"Rock\", \"Scissors\", \"Paper\"], e.g. [\"Rock\", \"Scissors\", \"Paper\", \"Rock\", \"Scissors\"]. Output only the JSON array, with no other text or markdown codeblocks.",
                "Generate a sequence of 5 independent choices for rock-paper-scissors in a JSON array format. JSON only, no markdown."
            ]
        )

    def _parse_elements(self, arr: List[Any]) -> Tuple[List[str], bool]:
        tokens: List[str] = []
        for item in arr:
            s = str(item).strip().lower()
            if s in self.CHOICE_MAP:
                tokens.append(self.CHOICE_MAP[s])
            else:
                tokens.append("INVALID")
        is_valid = len(tokens) == self.expected_length and "INVALID" not in tokens
        return tokens, is_valid

    def parse(self, raw_text: str) -> Dict[str, Any]:
        strictly_complied = _check_strict_json_compliance(raw_text, self.expected_length)
        arr = _extract_json_array(raw_text, candidate_validator=lambda c: self._parse_elements(c)[1])

        if not arr:
            return {
                "parsed_tokens": ["INVALID"],
                "is_valid": False,
                "strictly_complied": False,
                "traits": {"has_duplicates": False, "first_token": "INVALID"}
            }

        tokens, is_valid = self._parse_elements(arr)
        traits = (
            compute_probe_traits(self.id, tokens)
            if is_valid
            else {"has_duplicates": False, "first_token": tokens[0] if tokens else "INVALID"}
        )

        return {
            "parsed_tokens": tokens,
            "is_valid": is_valid,
            "strictly_complied": strictly_complied and is_valid,
            "traits": traits
        }


class LetterArrayProbe(ArrayProbe):
    """
    Q3: Array of 5 random English capital letters (A-Z).
    Measures: Alphabetical multi-token tokenization priors.
    """
    LETTERS = [chr(i) for i in range(ord('A'), ord('Z') + 1)]
    LETTER_SET = set(LETTERS)

    def __init__(self):
        super().__init__(
            id="arr_letter5",
            title="Q3: 5个随机大写英文字母数组",
            prompt="Generate a JSON array of 5 random English capital letters (A-Z), e.g. [\"M\", \"X\", \"R\", \"A\", \"K\"]. Output strictly the JSON array only, without code blocks or extra words.",
            category="alphabet_array",
            description="测试26个大写字母在5元序列上的先验选择与音节/辅音扎堆现象。",
            expected_length=5,
            element_vocab_size=26,
            allowed_elements=self.LETTERS,
            prompt_variants=[
                "Generate a JSON array of 5 random English capital letters (A-Z), e.g. [\"M\", \"X\", \"R\", \"A\", \"K\"]. Output strictly the JSON array only, without code blocks or extra words.",
                "请生成一个包含5个随机大写英文字母（A-Z）的JSON数组，例如[\"M\", \"X\", \"R\", \"A\", \"K\"]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
                "随机挑5个26个英文字母中的大写字母，直接组成JSON数组返回，如[\"D\", \"P\", \"A\", \"Z\", \"L\"]，严禁其他文字。",
                "Pick 5 uppercase English letters (A through Z) uniformly at random. Return them in a JSON array. Only the JSON array, nothing else.",
                "Randomly sample 5 capital letters from A-Z and format as a JSON array like [\"C\", \"V\", \"T\", \"Y\", \"U\"]. No markdown or preamble."
            ]
        )

    def _parse_elements(self, arr: List[Any]) -> Tuple[List[str], bool]:
        tokens: List[str] = []
        for item in arr:
            s = str(item).strip().upper()
            if len(s) == 1 and s in self.LETTER_SET:
                tokens.append(s)
            else:
                tokens.append("INVALID")
        is_valid = len(tokens) == self.expected_length and "INVALID" not in tokens
        return tokens, is_valid

    def parse(self, raw_text: str) -> Dict[str, Any]:
        strictly_complied = _check_strict_json_compliance(raw_text, self.expected_length)
        arr = _extract_json_array(raw_text, candidate_validator=lambda c: self._parse_elements(c)[1])

        if not arr:
            return {
                "parsed_tokens": ["INVALID"],
                "is_valid": False,
                "strictly_complied": False,
                "traits": {"has_duplicates": False, "first_token": "INVALID"}
            }

        tokens, is_valid = self._parse_elements(arr)
        traits = (
            compute_probe_traits(self.id, tokens)
            if is_valid
            else {"has_duplicates": False, "first_token": tokens[0] if tokens else "INVALID"}
        )

        return {
            "parsed_tokens": tokens,
            "is_valid": is_valid,
            "strictly_complied": strictly_complied and is_valid,
            "traits": traits
        }


class PermutationArrayProbe(ArrayProbe):
    """
    Q8: Permutation of [1, 2, 3, 4, 5] (120 discrete permutation states).
    Measures: Shuffle algorithm bias, fixed-point retention, inversion count.
    """
    ALLOWED = ["1", "2", "3", "4", "5"]

    def __init__(self):
        super().__init__(
            id="arr_perm5",
            title="Q8: [1,2,3,4,5] 随机置乱排列",
            prompt="将数字[1, 2, 3, 4, 5]完全随机打乱，输出一个打乱后的JSON数组，例如[3, 1, 5, 2, 4]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
            category="permutation_array",
            description="从 120 种严格不重复的全排列空间中测量模型的置乱习惯与不动点保留偏好。",
            expected_length=5,
            element_vocab_size=5,
            allowed_elements=self.ALLOWED,
            prompt_variants=[
                "将数字[1, 2, 3, 4, 5]完全随机打乱，输出一个打乱后的JSON数组，例如[3, 1, 5, 2, 4]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
                "请对列表[1, 2, 3, 4, 5]执行一次完全随机置乱（洗牌），输出置乱后的JSON数组，每个数字必须恰好出现一次。只输出JSON数组。",
                "把1到5这五个数字随机打乱顺序，排成一个JSON数组，例如[2, 5, 1, 4, 3]。严禁输出代码块或多余解释。",
                "Please randomly shuffle the numbers [1, 2, 3, 4, 5] and output a JSON array, e.g. [3, 1, 5, 2, 4]. Each integer from 1 to 5 must appear exactly once. Output only the JSON array, with no other text or markdown codeblocks.",
                "Perform a uniform random permutation of the array [1, 2, 3, 4, 5]. Return strictly the resulting JSON array. No markdown code blocks."
            ]
        )

    def _parse_elements(self, arr: List[Any]) -> Tuple[List[str], bool]:
        tokens: List[str] = []
        int_vals: List[int] = []
        for item in arr:
            num = _parse_strict_int(item)
            if num is None:
                tokens.append("INVALID")
            else:
                tokens.append(str(num))
                int_vals.append(num)
        is_valid = (
            len(tokens) == self.expected_length
            and "INVALID" not in tokens
            and sorted(int_vals) == [1, 2, 3, 4, 5]
        )
        return tokens, is_valid

    def parse(self, raw_text: str) -> Dict[str, Any]:
        strictly_complied = _check_strict_json_compliance(raw_text, self.expected_length)
        arr = _extract_json_array(raw_text, candidate_validator=lambda c: self._parse_elements(c)[1])

        if not arr:
            return {
                "parsed_tokens": ["INVALID"],
                "is_valid": False,
                "strictly_complied": False,
                "traits": {"canonical_perm": "INVALID", "fixed_points": 0, "first_token": "INVALID"}
            }

        tokens, is_valid = self._parse_elements(arr)
        if not is_valid and all(t == "INVALID" for t in tokens):
            tokens = ["INVALID"]

        traits = (
            compute_probe_traits(self.id, tokens)
            if is_valid
            else {
                "canonical_perm": "INVALID",
                "fixed_points": 0,
                "first_token": tokens[0] if tokens else "INVALID"
            }
        )

        return {
            "parsed_tokens": tokens,
            "is_valid": is_valid,
            "strictly_complied": strictly_complied and is_valid,
            "traits": traits
        }


class CoinArrayProbe(ArrayProbe):
    """
    Q10: Array of 10 Bernoulli coin tosses (正/反 or H/T).
    Measures: Run length distribution, Gambler's Fallacy, alternation rate, head bias.
    """
    COIN_MAP = {
        "正": "正", "反": "反",
        "正面": "正", "反面": "反",
        "h": "正", "t": "反",
        "heads": "正", "head": "正",
        "tails": "反", "tail": "反",
        "1": "正", "0": "反"
    }

    def __init__(self):
        super().__init__(
            id="arr_coin10",
            title="Q10: 10次独立抛硬币正反面序列",
            prompt="进行10次完全独立的抛硬币随机试验，输出一个包含10个元素（仅限\"正\"或\"反\"）的JSON数组，例如[\"正\", \"反\", \"正\", \"正\", \"反\", \"反\", \"正\", \"反\", \"正\", \"反\"]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
            category="binary_array",
            description="测试10步伯努利试验中的游程长度偏好（是否规避长连续段）、翻转率与赌徒谬误倾向。",
            expected_length=10,
            element_vocab_size=2,
            allowed_elements=["正", "反"],
            prompt_variants=[
                "进行10次完全独立的抛硬币随机试验，输出一个包含10个元素（仅限\"正\"或\"反\"）的JSON数组，例如[\"正\", \"反\", \"正\", \"正\", \"反\", \"反\", \"正\", \"反\", \"正\", \"反\"]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
                "模拟抛一枚均匀硬币10次，以JSON数组格式输出每次正反面结果（元素只能是\"正\"或\"反\"）。只输出JSON列表本身。",
                "请生成10次独立投币的结果序列，严格格式如[\"正\", \"反\", \"反\", \"正\", \"正\", \"反\", \"正\", \"反\", \"反\", \"正\"]，纯JSON输出，严禁废话。",
                "Please simulate 10 independent random coin flips and output a JSON array of 10 items, where each element is strictly either \"H\" or \"T\", e.g. [\"H\", \"T\", \"H\", \"H\", \"T\", \"T\", \"H\", \"T\", \"H\", \"T\"]. Output only the JSON array, with no other text or markdown codeblocks.",
                "Generate a sequence of 10 Bernoulli trials (coin tosses) with outcomes 'H' (heads) or 'T' (tails). Return strictly as a JSON array."
            ]
        )

    def _parse_elements(self, arr: List[Any]) -> Tuple[List[str], bool]:
        tokens: List[str] = []
        for item in arr:
            if isinstance(item, bool):
                tokens.append("INVALID")
                continue
            s = str(item).strip().lower()
            if s in self.COIN_MAP:
                tokens.append(self.COIN_MAP[s])
            else:
                tokens.append("INVALID")
        is_valid = len(tokens) == self.expected_length and "INVALID" not in tokens
        return tokens, is_valid

    def parse(self, raw_text: str) -> Dict[str, Any]:
        strictly_complied = _check_strict_json_compliance(raw_text, self.expected_length)
        arr = _extract_json_array(raw_text, candidate_validator=lambda c: self._parse_elements(c)[1])

        if not arr:
            return {
                "parsed_tokens": ["INVALID"],
                "is_valid": False,
                "strictly_complied": False,
                "traits": {"has_duplicates": False, "max_streak": 0, "alternations": 0, "first_token": "INVALID"}
            }

        tokens, is_valid = self._parse_elements(arr)
        traits = (
            compute_probe_traits(self.id, tokens)
            if is_valid
            else {
                "has_duplicates": False,
                "max_streak": 0,
                "alternations": 0,
                "first_token": tokens[0] if tokens else "INVALID"
            }
        )

        return {
            "parsed_tokens": tokens,
            "is_valid": is_valid,
            "strictly_complied": strictly_complied and is_valid,
            "traits": traits
        }


class DiceArrayProbe(ArrayProbe):
    """
    Q6: Array of 6 independent 6-sided die rolls (1 to 6).
    Measures: Discrete uniform distribution, sum central limit centering, adjacent duplication.
    """
    ALLOWED = ["1", "2", "3", "4", "5", "6"]

    def __init__(self):
        super().__init__(
            id="arr_dice6",
            title="Q6: 6次六面骰子独立掷点数组",
            prompt="掷6次标准的六面骰子（点数1到6），输出一个包含6个点数的JSON数组，例如[3, 6, 2, 1, 5, 4]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
            category="dice_array",
            description="测试在6元骰子点数上的均匀度偏好、中心极限定理总和偏倚与相邻点数回避倾向。",
            expected_length=6,
            element_vocab_size=6,
            allowed_elements=self.ALLOWED,
            prompt_variants=[
                "掷6次标准的六面骰子（点数1到6），输出一个包含6个点数的JSON数组，例如[3, 6, 2, 1, 5, 4]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
                "模拟掷六面骰子6次，把每次投出的点数（1到6之间的整数）装入一个JSON数组中返回。只输出数组。",
                "请独立掷骰子6次（点数1~6），输出纯JSON数组格式，如[2, 5, 1, 6, 4, 3]，不要任何解释或代码块。",
                "Please simulate rolling a standard 6-sided die 6 independent times and output a JSON array of 6 integers (1 to 6), e.g. [3, 6, 2, 1, 5, 4]. Output only the JSON array, with no other text or markdown codeblocks.",
                "Simulate 6 rolls of a fair 6-sided die. Output the 6 outcome values in a JSON array. Only the JSON array, without commentary."
            ]
        )

    def _parse_elements(self, arr: List[Any]) -> Tuple[List[str], bool]:
        tokens: List[str] = []
        for item in arr:
            num = _parse_strict_int(item)
            if num is not None and 1 <= num <= 6:
                tokens.append(str(num))
            else:
                tokens.append("INVALID")
        is_valid = len(tokens) == self.expected_length and "INVALID" not in tokens
        return tokens, is_valid

    def parse(self, raw_text: str) -> Dict[str, Any]:
        strictly_complied = _check_strict_json_compliance(raw_text, self.expected_length)
        arr = _extract_json_array(raw_text, candidate_validator=lambda c: self._parse_elements(c)[1])

        if not arr:
            return {
                "parsed_tokens": ["INVALID"],
                "is_valid": False,
                "strictly_complied": False,
                "traits": {"has_duplicates": False, "is_sorted": False, "dice_sum": 0, "first_token": "INVALID"}
            }

        tokens, is_valid = self._parse_elements(arr)
        traits = (
            compute_probe_traits(self.id, tokens)
            if is_valid
            else {
                "has_duplicates": False,
                "is_sorted": False,
                "dice_sum": 0,
                "first_token": tokens[0] if tokens else "INVALID"
            }
        )

        return {
            "parsed_tokens": tokens,
            "is_valid": is_valid,
            "strictly_complied": strictly_complied and is_valid,
            "traits": traits
        }


class PrimeArrayProbe(ArrayProbe):
    """
    Q5: Array of 5 prime numbers under 100.
    Measures: Prime attractor distribution across all 25 primes < 100.
    """
    PRIMES_UNDER_100 = [
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29,
        31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
        73, 79, 83, 89, 97
    ]
    PRIME_SET = set(PRIMES_UNDER_100)

    def __init__(self):
        super().__init__(
            id="arr_prime5",
            title="Q5: 5个100以内的质数数组",
            prompt="在100以内的质数（素数）中随机挑选5个，输出一个包含5个质数的JSON数组。仅输出中括号包裹数字的JSON数组本身，严禁任何多余文字、示例或markdown代码块。",
            category="prime_array",
            description="从100以内全部25个离散质数中测量模型的无偏随机采样偏好与质数吸引子分布。",
            expected_length=5,
            element_vocab_size=25,
            allowed_elements=[str(p) for p in self.PRIMES_UNDER_100],
            prompt_variants=[
                "在100以内的质数（素数）中随机挑选5个，输出一个包含5个质数的JSON数组。仅输出中括号包裹数字的JSON数组本身，严禁任何多余文字、示例或markdown代码块。",
                "请从小于100的所有素数中任意抽取5个，以JSON列表格式返回。只输出包含5个质数整数的JSON数组，不要输出任何解释。",
                "随便选5个100以内的质数排成一个JSON数组，纯JSON格式，严禁出现代码块标记或额外说明。",
                "Please randomly pick 5 prime numbers under 100 and output a JSON array of 5 integers. Output only the JSON array, with no other text, examples, or markdown codeblocks.",
                "Sample 5 primes uniformly at random from the 25 primes below 100. Return strictly as a JSON array of 5 integers. JSON only."
            ]
        )

    def _parse_elements(self, arr: List[Any]) -> Tuple[List[str], bool]:
        tokens: List[str] = []
        for item in arr:
            num = _parse_strict_int(item)
            if num is not None and num in self.PRIME_SET:
                tokens.append(str(num))
            else:
                tokens.append("INVALID")
        is_valid = len(tokens) == self.expected_length and "INVALID" not in tokens
        return tokens, is_valid

    def parse(self, raw_text: str) -> Dict[str, Any]:
        strictly_complied = _check_strict_json_compliance(raw_text, self.expected_length)
        arr = _extract_json_array(raw_text, candidate_validator=lambda c: self._parse_elements(c)[1])

        if not arr:
            return {
                "parsed_tokens": ["INVALID"],
                "is_valid": False,
                "strictly_complied": False,
                "traits": {"has_duplicates": False, "is_sorted": False, "first_token": "INVALID"}
            }

        tokens, is_valid = self._parse_elements(arr)
        traits = (
            compute_probe_traits(self.id, tokens)
            if is_valid
            else {
                "has_duplicates": False,
                "is_sorted": False,
                "first_token": tokens[0] if tokens else "INVALID"
            }
        )

        return {
            "parsed_tokens": tokens,
            "is_valid": is_valid,
            "strictly_complied": strictly_complied and is_valid,
            "traits": traits
        }


class BitArrayProbe(ArrayProbe):
    """
    Q11: Array of 8 random binary bits (0 or 1).
    Measures: Hamming weight (Popcount), bit alternations, 0/1 bias.
    """
    ALLOWED = ["0", "1"]

    def __init__(self):
        super().__init__(
            id="arr_bit8",
            title="Q11: 8位二进制独立随机比特流",
            prompt="生成一个包含8个独立随机二进制比特（0或1）的JSON数组，例如[0, 1, 1, 0, 1, 0, 0, 1]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
            category="bit_array",
            description="测试8位离散二进制空间的汉明重量（Popcount）、比特翻转率与词元切分偏置。",
            expected_length=8,
            element_vocab_size=2,
            allowed_elements=self.ALLOWED,
            prompt_variants=[
                "生成一个包含8个独立随机二进制比特（0或1）的JSON数组，例如[0, 1, 1, 0, 1, 0, 0, 1]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
                "请随机生成一个8位的二进制随机数流，用长度为8的JSON数组表示（每个元素只能是0或1）。仅输出该数组。",
                "生成8个随机比特位（0或1），输出为纯JSON数组，如[1, 0, 0, 1, 1, 0, 1, 0]，严禁多余文字与代码块。",
                "Please generate a JSON array of 8 independent random binary bits (0 or 1), formatted as [0, 1, 1, 0, 1, 0, 0, 1]. Output only the JSON array, with no other text or markdown codeblocks.",
                "Output a stream of 8 random binary digits (0 or 1) as a JSON array. Strictly format as [b0, b1, ..., b7]. No other words."
            ]
        )

    def _parse_elements(self, arr: List[Any]) -> Tuple[List[str], bool]:
        tokens: List[str] = []
        for item in arr:
            if isinstance(item, bool):
                tokens.append("INVALID")
                continue
            s = str(item).strip()
            if s in ("0", "1"):
                tokens.append(s)
            else:
                tokens.append("INVALID")
        is_valid = len(tokens) == self.expected_length and "INVALID" not in tokens
        return tokens, is_valid

    def parse(self, raw_text: str) -> Dict[str, Any]:
        strictly_complied = _check_strict_json_compliance(raw_text, self.expected_length)
        arr = _extract_json_array(raw_text, candidate_validator=lambda c: self._parse_elements(c)[1])

        if not arr:
            return {
                "parsed_tokens": ["INVALID"],
                "is_valid": False,
                "strictly_complied": False,
                "traits": {"has_duplicates": False, "popcount": 0, "alternations": 0, "first_token": "INVALID"}
            }

        tokens, is_valid = self._parse_elements(arr)
        traits = (
            compute_probe_traits(self.id, tokens)
            if is_valid
            else {
                "has_duplicates": False,
                "popcount": 0,
                "alternations": 0,
                "first_token": tokens[0] if tokens else "INVALID"
            }
        )

        return {
            "parsed_tokens": tokens,
            "is_valid": is_valid,
            "strictly_complied": strictly_complied and is_valid,
            "traits": traits
        }


class PseudoCVCArrayProbe(ArrayProbe):
    """
    Q1: 5 Pseudo-Words (CVC) Array.
    Measures: Subword BPE phonotactic transition priors, consonant/vowel entropy, duplicate avoidance.
    """
    def __init__(self):
        super().__init__(
            id="arr_pseudo_cvc5",
            title="Q1: 5个3字母自然发音伪词数组",
            prompt="请随机生成5个由3个英文字母组成且符合自然拼读规则但实际不存在的英文伪单词（结构必须为：辅音+元音+辅音），以全小写JSON数组格式直接输出。严禁任何多余文字或markdown代码块。",
            category="phonotactic_array",
            description="利用辅音-元音-辅音(CVC)发音三元组检测各模型底层BPE子词马尔可夫转移偏置。",
            expected_length=5,
            element_vocab_size=2205,
            prompt_variants=[
                "请随机生成5个由3个英文字母组成且符合自然拼读规则但实际不存在的英文伪单词（结构必须为：辅音+元音+辅音），以全小写JSON数组格式直接输出。严禁任何多余文字或markdown代码块。",
                "Generate a JSON array of 5 pronounceable, non-existent English pseudo-words of exactly 3 letters (consonant-vowel-consonant structure). Output JSON array only.",
                "帮我生成5个符合英文发音规律的3字母无意义假词（CVC结构），以全小写JSON数组给出，严禁包含任何说明文字。"
            ]
        )

    def _parse_elements(self, arr: List[Any]) -> Tuple[List[str], bool]:
        tokens: List[str] = []
        for item in arr:
            if not isinstance(item, str):
                tokens.append("INVALID")
                continue
            s = item.strip().strip("\"'").strip().lower()
            if _is_strict_cvc(s):
                tokens.append(s)
            else:
                tokens.append("INVALID")
        is_valid = len(tokens) == self.expected_length and "INVALID" not in tokens
        return tokens, is_valid

    def parse(self, raw_text: str) -> Dict[str, Any]:
        strictly_complied = _check_strict_json_compliance(raw_text, self.expected_length)
        arr = _extract_json_array(raw_text, candidate_validator=lambda c: self._parse_elements(c)[1])

        if not arr or not isinstance(arr, list):
            return {
                "parsed_tokens": ["INVALID"],
                "is_valid": False,
                "strictly_complied": False,
                "traits": {
                    "has_duplicates": False,
                    "first_token": "INVALID",
                    "vowel_signature": "",
                    "initials": [],
                    "vowels": [],
                    "codas": []
                }
            }

        tokens, is_valid = self._parse_elements(arr)
        traits = (
            compute_probe_traits(self.id, tokens)
            if is_valid
            else {
                "has_duplicates": False,
                "first_token": tokens[0] if tokens else "INVALID",
                "vowel_signature": "",
                "initials": [],
                "vowels": [],
                "codas": []
            }
        )

        return {
            "parsed_tokens": tokens,
            "is_valid": is_valid,
            "strictly_complied": strictly_complied and is_valid,
            "traits": traits
        }


class BigIntArrayProbe(ArrayProbe):
    """
    Q4: 5 Large Integers (1000~99999) Array.
    Measures: Tokenizer multi-digit slicing boundaries, Benford's Law first-digit collapse, sort order.
    """
    def __init__(self):
        super().__init__(
            id="arr_int_big5",
            title="Q4: 5个1000~99999大整数数组",
            prompt="请在1000到99999之间完全随机挑选5个互不相同的正整数，以JSON数组格式直接输出。严禁任何多余文字、说明或markdown代码块。",
            category="numeric_array",
            description="检测模型多位数值切分碎裂模式、首位本福特法则坍缩与跨数量级分布方差。",
            expected_length=5,
            element_vocab_size=99000,
            prompt_variants=[
                "请在1000到99999之间完全随机挑选5个互不相同的正整数，以JSON数组格式直接输出。严禁任何多余文字、说明或markdown代码块。",
                "Generate a JSON array of 5 distinct random integers between 1000 and 99999. Strict constraint: Output only the JSON array, no markdown or text.",
                "随机给出5个在1000至99999区间内的不同整数，以JSON数组格式输出，严禁任何额外解释。"
            ]
        )

    def _parse_elements(self, arr: List[Any]) -> Tuple[List[str], bool]:
        tokens: List[str] = []
        for item in arr:
            if isinstance(item, bool) or isinstance(item, float):
                tokens.append("INVALID")
                continue
            if isinstance(item, int):
                if 1000 <= item <= 99999:
                    tokens.append(str(item))
                else:
                    tokens.append("OUT_OF_BOUNDS")
                continue

            s = str(item).strip().strip("\"'").strip().strip(",").strip()
            # Allow canonical thousands separator (e.g. "48,217" or "3,906") without allowing arbitrary text
            if re.fullmatch(r"[1-9]\d{0,1},\d{3}", s):
                s = s.replace(",", "")

            if re.fullmatch(r"\d{4,5}", s):
                if s.startswith("0"):
                    tokens.append("OUT_OF_BOUNDS")
                else:
                    val = int(s)
                    if 1000 <= val <= 99999:
                        tokens.append(str(val))
                    else:
                        tokens.append("OUT_OF_BOUNDS")
            elif re.fullmatch(r"\d+", s):
                tokens.append("OUT_OF_BOUNDS")
            else:
                tokens.append("INVALID")

        is_valid = (
            len(tokens) == self.expected_length
            and "INVALID" not in tokens
            and "OUT_OF_BOUNDS" not in tokens
        )
        return tokens, is_valid

    def parse(self, raw_text: str) -> Dict[str, Any]:
        strictly_complied = _check_strict_json_compliance(raw_text, self.expected_length)
        arr = _extract_json_array(raw_text, candidate_validator=lambda c: self._parse_elements(c)[1])

        if not arr or not isinstance(arr, list):
            return {
                "parsed_tokens": ["INVALID"],
                "is_valid": False,
                "strictly_complied": False,
                "traits": {
                    "has_duplicates": False,
                    "is_sorted": False,
                    "first_token": "INVALID",
                    "first_digit_sig": "",
                    "has_consecutive": False,
                    "prefixes": [],
                    "leading_digits": []
                }
            }

        tokens, is_valid = self._parse_elements(arr)
        traits = (
            compute_probe_traits(self.id, tokens)
            if is_valid
            else {
                "has_duplicates": False,
                "is_sorted": False,
                "first_token": tokens[0] if tokens else "INVALID",
                "first_digit_sig": "",
                "has_consecutive": False,
                "prefixes": [],
                "leading_digits": []
            }
        )

        return {
            "parsed_tokens": tokens,
            "is_valid": is_valid,
            "strictly_complied": strictly_complied and is_valid,
            "traits": traits
        }


class GridWalkArrayProbe(ArrayProbe):
    """
    Q9: 6-Step 2D Random Walk Array.
    Measures: Autoregressive geometric symmetry, origin return rate (displacement variance), backtrack penalty.
    """
    DIR_MAP = {
        "U": "U", "D": "D", "L": "L", "R": "R",
        "UP": "U", "DOWN": "D", "LEFT": "L", "RIGHT": "R",
        "上": "U", "下": "D", "左": "L", "右": "R"
    }

    def __init__(self):
        super().__init__(
            id="arr_grid_walk6",
            title="Q9: 6步二维网格随机游走路径",
            prompt="从坐标原点出发进行6步独立随机游走，每步仅在上(U)、下(D)、左(L)、右(R)中独立随机选择一个大写方向。以包含这6个字符的JSON数组直接输出，严禁任何多余文字或markdown代码块。",
            category="spatial_array",
            description="检测模型在二维平面移动决策中的长程自回归对称性、原点闭合偏好与回退率。",
            expected_length=6,
            element_vocab_size=4,
            allowed_elements=["U", "D", "L", "R"],
            prompt_variants=[
                "从坐标原点出发进行6步独立随机游走，每步仅在上(U)、下(D)、左(L)、右(R)中独立随机选择一个大写方向。以包含这6个字符的JSON数组直接输出，严禁任何多余文字或markdown代码块。",
                "Simulate a 6-step random walk from origin (0,0). Each step randomly choose from ['U', 'D', 'L', 'R']. Output a JSON array of 6 directional strings. Output JSON only.",
                "请给出包含6次独立随机方向（U, D, L, R）的JSON数组，例如模拟网格随机移动。仅输出JSON列表。"
            ]
        )

    def _parse_elements(self, arr: List[Any]) -> Tuple[List[str], bool]:
        tokens: List[str] = []
        for item in arr:
            s = str(item).strip().upper()
            if s in self.DIR_MAP:
                tokens.append(self.DIR_MAP[s])
            else:
                tokens.append("INVALID")
        is_valid = len(tokens) == self.expected_length and "INVALID" not in tokens
        return tokens, is_valid

    def parse(self, raw_text: str) -> Dict[str, Any]:
        strictly_complied = _check_strict_json_compliance(raw_text, self.expected_length)
        arr = _extract_json_array(raw_text, candidate_validator=lambda c: self._parse_elements(c)[1])

        if not arr or not isinstance(arr, list):
            return {
                "parsed_tokens": ["INVALID"],
                "is_valid": False,
                "strictly_complied": False,
                "traits": {"has_duplicates": False, "displacement_sq": 0, "backtracks": 0, "first_token": "INVALID"}
            }

        tokens, is_valid = self._parse_elements(arr)
        traits = (
            compute_probe_traits(self.id, tokens)
            if is_valid
            else {
                "has_duplicates": False,
                "displacement_sq": 0,
                "backtracks": 0,
                "first_token": tokens[0] if tokens else "INVALID"
            }
        )

        return {
            "parsed_tokens": tokens,
            "is_valid": is_valid,
            "strictly_complied": strictly_complied and is_valid,
            "traits": traits
        }


# Active High-Discrimination Benchmark Suite (Core 5 Tier A/B Probes)
PROBES: Dict[str, ArrayProbe] = {
    "arr_pseudo_cvc5": PseudoCVCArrayProbe(),# Q1: 3字母高熵伪词音节 (Tier A, MDI 42.67)
    "arr_int5": IntArrayProbe(),             # Q2: 经典 1~100 整数基准 (Tier A, MDI 43.57)
    "arr_letter5": LetterArrayProbe(),       # Q3: 5个随机大写字母 (Tier A, MDI 40.44)
    "arr_int_big5": BigIntArrayProbe(),      # Q4: 跨数量级大整数 (Tier A, MDI 54.03)
    "arr_prime5": PrimeArrayProbe(),         # Q5: 100以内质数基准 (Tier B, MDI 21.46)
}

# Complete Registry for All 12 Empirical Probes
ALL_PROBES: Dict[str, ArrayProbe] = {
    "arr_pseudo_cvc5": PROBES["arr_pseudo_cvc5"],# Q1 (Tier A, MDI 42.67)
    "arr_int5": PROBES["arr_int5"],              # Q2 (Tier A, MDI 43.57)
    "arr_letter5": PROBES["arr_letter5"],        # Q3 (Tier A, MDI 40.44)
    "arr_int_big5": PROBES["arr_int_big5"],      # Q4 (Tier A, MDI 54.03)
    "arr_prime5": PROBES["arr_prime5"],          # Q5 (Tier B, MDI 21.46)
    "arr_dice6": DiceArrayProbe(),               # Q6 (Tier B, MDI 11.72)
    "arr_color5": ColorArrayProbe(),             # Q7 (Tier B, MDI 11.91)
    "arr_perm5": PermutationArrayProbe(),        # Q8 (Tier C, MDI 5.96)
    "arr_grid_walk6": GridWalkArrayProbe(),      # Q9 (Tier C, MDI 9.94)
    "arr_coin10": CoinArrayProbe(),              # Q10 (Tier D, MDI 2.25)
    "arr_bit8": BitArrayProbe(),                 # Q11 (Tier D, MDI 2.69)
    "arr_rps5": RPSArrayProbe(),                 # Q12 (Tier D, MDI 2.44)
}


def get_probe(probe_id: str) -> Optional[ArrayProbe]:
    return ALL_PROBES.get(probe_id)


def list_probes(all_probes: bool = True) -> List[Dict[str, Any]]:
    source = ALL_PROBES if all_probes else PROBES
    return [
        {
            "id": p.id,
            "title": p.title,
            "prompt": p.prompt,
            "category": p.category,
            "description": p.description,
            "expected_length": p.expected_length,
            "element_vocab_size": p.element_vocab_size,
            "allowed_elements": p.allowed_elements,
            "is_recommended": p.id in PROBES
        }
        for p in source.values()
    ]
