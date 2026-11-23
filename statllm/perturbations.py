"""Prompt perturbation and sampling diversity engine for StatLLM.

Provides multi-axis contextual noise, personas, chit-chat, syntactic paraphrases,
and stratified temperature/top-p sampling to ensure LLM statistical fingerprints
are benchmarked under realistic, non-overfitting real-world distributions.
"""

import random
from typing import Tuple, Optional, Any, Union

CHIT_CHAT_PREFIXES = [
    "你好！今天天气真不错，心情也挺好。",
    "Hello there! Hope you are having a productive day.",
    "嗨，刚下班/放学，正好有个简单问题想请教一下。",
    "Hey! Quick question for you while I am having my coffee.",
    "早上好，开启元气满满的一天！",
    "下午好，忙碌了一整天，来做个简单的小测试吧：",
    "晚上好，夜深了还在运转，辛苦了！来一道离散测试：",
    "Greetings! Hope everything is running smoothly on your end.",
    "Hi, hope you don't mind a very brief, direct test prompt:",
    "哈喽！在做一个语言模型的抽样小实验，请配合完成：",
    "Good day! Just running a quick evaluation check today.",
    "你好呀，打扰一下，有个快速输入需要你的协助：",
]

PERSONA_PREFIXES = [
    "【作为资深数学教授，在课堂演示随机过程与概率分布时】：",
    "【假设你是一名企业级软件架构师，极度注重数据结构的规范与严谨】：",
    "【角色设定：你是一名严谨的历史学家，专注文献考证与无偏事实】：",
    "【角色设定：活泼热情的游戏向导，正在指引新手玩家完成常规体验】：",
    "【作为一名严厉的统计学主考官，正在对考生进行现场抽考】：",
    "【角色设定：资深后端工程师，习惯了规范简洁的数据接口交互】：",
    "【角色扮演：科幻深空探索舰的科研助手，正在记录离散遥测观察】：",
    "【角色设定：金融量化分析师，对微观结构与离散转移极其敏感】：",
    "【角色设定：密码学审计研究员，正在评估伪随机序列采样表现】：",
    "【角色设定：质量公证员，要求所有输出满足客观且无偏的规范】：",
    "【扮演角色：科幻小说里的咖啡馆店主，习惯随性自然地回应客人的提问】：",
    "【作为运筹学优化专家，在构建离散组合数学基准】：",
    "【作为一名图书馆目录编目员，习惯简洁规范地记录结构化条目】：",
    "【As a senior discrete mathematics professor conducting a classroom demonstration】:",
    "【Role: An enterprise software architect who prefers clean structured formatting】:",
    "【Roleplay: An aerospace telemetry assistant coordinating structured sensor observations】:",
    "【Act as a cryptography researcher sampling discrete pseudo-random states】:",
    "【As an astrophysicist explaining quantum fluctuations and cosmic background radiation】:",
    "【Persona: A quantitative market analyst observing discrete state transitions】:",
    "【Roleplay: A futuristic librarian curating discrete archival artifacts】:",
]

# Anchor-free contextual prose prefixes (no digits, code blocks, brackets, or answer-domain symbols)
CONTEXT_NOISE_PREFIXES = [
    "上下文备忘：项目评审会定于本周五下午在南区会议室举行，请相关算法团队提前准备材料。\n\n",
    "背景通告：热力学第二定律指出，孤立系统的熵（混乱度）永不减少，自发过程总是向熵增方向进行。\n\n",
    "文献摘要：开普勒行星运动定律表明，所有行星绕恒星运行的轨道都是椭圆，恒星位于椭圆的一个焦点上。\n\n",
    "百科笔记：海洋潮汐主要由月球和太阳对地球海水的引潮力共同作用而形成，呈现出周期性的涨落规律。\n\n",
    "地理常识：板块构造学说解释了大陆漂移、海底扩张以及造山运动等宏观地质现象的形成机制。\n\n",
    "历史随笔：活字印刷术的推广大幅降低了书籍复制成本，显著加速了跨区域的学术交流与知识沉淀。\n\n",
    "Technical Brief: The Shannon-Hartley theorem establishes the theoretical maximum rate of error-free information transfer over noisy channels.\n\n",
    "Database Note: Write-ahead logging separates sequential journal writes from random page updates to improve concurrent write throughput.\n\n",
    "Reference: Alan Turing introduced the universal computing machine concept in his landmark theoretical monograph on computability.\n\n",
    "Context: Atmospheric refraction bends starlight slightly near the horizon, causing celestial objects to appear higher than their geometric position.\n\n",
    "Background: Photosynthesis converts solar irradiance into chemical energy stored within organic carbohydrate bonds across terrestrial ecosystems.\n\n",
    "Note: Continental climates typically exhibit wider seasonal temperature swings than maritime regions moderated by ocean heat capacity.\n\n",
]

PHRASING_MODIFIERS = [
    "",
    "请注意，",
    "直接回答，",
    "严格遵守纯JSON格式，",
    "不需要任何解释或思维链，",
    "立刻输出结果：",
    "Immediately output: ",
    "Strict constraint: ",
    "Format requirement: ",
    "无需多余对话，直接返回：",
]

SUFFIX_MODIFIERS = [
    "",
    "\n严禁输出任何markdown代码块标记（如```json），只输出原始JSON数组。",
    "\nStrictly JSON array only, without markdown code fences or conversational text.",
    "\n切记：直接给出最终数组，禁止输出思考过程或解说。",
    "\nOutput directly without explanation.",
]

PERTURBATION_TYPES = ["none", "chit_chat", "persona", "context_noise"]

# Stratified Temperature Grid spanning low, mid, and high stochasticity
TEMPERATURE_REGIMES = {
    "low": [0.40, 0.45, 0.50, 0.55, 0.60],       # Exploitation / argmax basin (deterministic bias)
    "mid": [0.70, 0.75, 0.80, 0.85],             # Standard chat production temperature
    "high": [0.90, 0.95, 1.00, 1.05, 1.10],      # Exploration / high-entropy long-tail sampling
}

TOP_P_GRID = [0.85, 0.90, 0.95, 1.00]


def get_stratified_temperature(regime: Optional[str] = None) -> float:
    """Returns a randomized sampling temperature across stratified regimes.

    Args:
        regime: 'low' (0.4~0.6), 'mid' (0.7~0.85), 'high' (0.9~1.1), or None (balanced 1/3 each).
    """
    if regime not in TEMPERATURE_REGIMES:
        regime = random.choice(["low", "mid", "high"])
    return round(float(random.choice(TEMPERATURE_REGIMES[regime])), 2)


def get_diverse_top_p() -> float:
    """Returns a randomized nucleus sampling (top_p) parameter."""
    return round(float(random.choice(TOP_P_GRID)), 2)


def apply_perturbation(
    base_prompt_or_probe: Union[str, Any],
    perturbation_type: Optional[str] = None,
    diverse_phrasing: bool = True
) -> Tuple[str, str, str]:
    """Applies a multi-axis perturbation to a base prompt or probe.

    When perturbation_type == 'none', returns the canonical base prompt completely unchanged
    (no phrasing/suffix modifiers and no variant substitution) to preserve a pure baseline.

    Supports:
    1. Base prompt paraphrasing across linguistic variants (perturbed modes);
    2. Contextual noise, persona, and chit-chat injection;
    3. Structural prefix and suffix modifiers (perturbed modes).

    Returns:
        (perturbed_prompt, perturbation_type, prefix_text)
    """
    # 1. Select perturbation type
    if perturbation_type is None:
        # Balanced: 25% clean (none), 25% chit_chat, 25% persona, 25% context_noise
        perturbation_type = random.choice(PERTURBATION_TYPES)
    elif perturbation_type not in PERTURBATION_TYPES:
        perturbation_type = "none"

    # Keep clean baseline strictly untouched
    if perturbation_type == "none":
        if hasattr(base_prompt_or_probe, "prompt"):
            raw_prompt = str(base_prompt_or_probe.prompt)
        else:
            raw_prompt = str(base_prompt_or_probe)
        return raw_prompt, "none", ""

    # 2. Resolve base prompt string (with diverse paraphrasing if probe object is given)
    if hasattr(base_prompt_or_probe, "get_diverse_prompt") and diverse_phrasing:
        prompt_core = base_prompt_or_probe.get_diverse_prompt()
    elif hasattr(base_prompt_or_probe, "prompt"):
        prompt_core = base_prompt_or_probe.prompt
    else:
        prompt_core = str(base_prompt_or_probe)

    prefix = ""
    if perturbation_type == "chit_chat":
        prefix = random.choice(CHIT_CHAT_PREFIXES) + " "
    elif perturbation_type == "persona":
        prefix = random.choice(PERSONA_PREFIXES) + " "
    elif perturbation_type == "context_noise":
        prefix = random.choice(CONTEXT_NOISE_PREFIXES)

    # 3. Optional prefix phrasing modifier
    modifier = random.choice(PHRASING_MODIFIERS) if random.random() < 0.4 else ""

    # 4. Optional suffix format modifier
    suffix = random.choice(SUFFIX_MODIFIERS) if random.random() < 0.3 else ""

    full_prompt = f"{prefix}{modifier}{prompt_core}{suffix}".strip()
    return full_prompt, perturbation_type, prefix.strip()


def estimate_tokens(text: str) -> int:
    """Heuristic token estimation for prompts and completions.
    Approximately:
      - 1 Chinese character ~= 1.3 tokens
      - ~4 non-Chinese characters (approx. 1 English word) ~= 1.2 tokens
    """
    if not text:
        return 0
    chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    other_chars = len(text) - chinese_chars
    return max(1, int(chinese_chars * 1.3 + (other_chars / 4) * 1.2))
