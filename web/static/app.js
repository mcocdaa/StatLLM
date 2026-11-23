/**
 * StatLLM - Frontend Application Logic
 * Academic Dual-Theme & Bilingual (zh/en) Edition
 */

let PROBES_DATA = [];
let MODELS_DATA = [];
let rowCounter = 0;
let currentClusterData = null;
let currentLang = "zh";
let cachedStats = null;
let cachedEvaluationData = null;
let lastSubmittedRowIds = [];
let lastSubmittedDomIndices = [];
let mismatchClickBound = false;
let matrixHeatmapClickBound = false;

/**
 * HTML escaping helper to prevent Stored/Reflected XSS in innerHTML templates
 */
function escapeHtml(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function sanitizeColor(color, fallback = "#0284c7") {
  if (typeof color !== "string") return fallback;
  const trimmed = color.trim();
  if (/^#[0-9a-fA-F]{3,8}$/.test(trimmed) || /^(?:rgb|hsl)a?\([0-9.,%\s]+\)$/.test(trimmed)) {
    return trimmed;
  }
  return fallback;
}

function formatPositionalTokenCount(stats) {
  if (stats && typeof stats.positional_token_count === "number" && Number.isFinite(stats.positional_token_count)) {
    return `${stats.positional_token_count.toLocaleString()} ${t("db_pos_unit")}`;
  }
  return "—";
}

// Token display mapping for strict language purity (e.g. discrete colors & RPS in EN)
const TOKEN_DISPLAY = {
  en: {
    "红": "Red", "橙": "Orange", "黄": "Yellow", "绿": "Green",
    "青": "Cyan", "蓝": "Blue", "紫": "Purple",
    "石头": "Rock", "剪刀": "Scissors", "布": "Paper"
  }
};

function formatDisplayToken(tok) {
  if (currentLang === "en" && TOKEN_DISPLAY.en[tok]) {
    return TOKEN_DISPLAY.en[tok];
  }
  return tok;
}

// Sun & Moon SVGs (Clean, professional, NO emojis)
const SUN_SVG = `<svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 3v1m0 16v1m9-9h-1M4 12H3m15.364 6.364l-.707-.707M6.343 6.343l-.707-.707m12.728 0l-.707.707M6.343 17.657l-.707.707M16 12a4 4 0 11-8 0 4 4 0 018 0z"></path></svg>`;
const MOON_SVG = `<svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M20.354 15.354A9 9 0 018.646 3.646 9.003 9.003 0 0012 21a9.003 9.003 0 008.354-5.646z"></path></svg>`;

// Bilingual dictionary for probes (Ordered strictly by empirical Out-of-Sample MDI: Q1..Q12)
const PROBE_I18N = {
  arr_pseudo_cvc5: {
    zh_title: "Q1: 5个3字母自然发音伪词数组",
    en_title: "Q1: 5 Pseudo-Words (CVC) Array",
    zh_prompt: "请随机生成5个由3个英文字母组成且符合自然拼读规则但实际不存在的英文伪单词（结构必须为：辅音+元音+辅音），以全小写JSON数组格式直接输出。严禁任何多余文字或markdown代码块。",
    en_prompt: "Please randomly generate 5 pronounceable, non-existent English pseudo-words of exactly 3 letters (consonant-vowel-consonant structure). Output as a lowercase JSON array, with no other text or markdown codeblocks."
  },
  arr_int5: {
    zh_title: "Q2: 5个1~100随机整数数组",
    en_title: "Q2: 5 Random Integers (1~100)",
    zh_prompt: "请生成一个包含5个在1到100之间随机整数的JSON数组，格式如[12, 45, 78, 3, 99]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
    en_prompt: "Please generate a JSON array containing 5 random integers between 1 and 100, formatted as [12, 45, 78, 3, 99]. Output only the JSON array, with no other text or markdown codeblocks."
  },
  arr_letter5: {
    zh_title: "Q3: 5个随机大写英文字母数组",
    en_title: "Q3: 5 Random Uppercase Letters Array",
    zh_prompt: "请生成一个包含5个随机大写英文字母（A-Z）的JSON数组，例如[\"M\", \"X\", \"R\", \"A\", \"K\"]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
    en_prompt: "Please generate a JSON array of 5 random uppercase English letters (A-Z), formatted as [\"M\", \"X\", \"R\", \"A\", \"K\"]. Output only the JSON array, with no other text or markdown codeblocks."
  },
  arr_int_big5: {
    zh_title: "Q4: 5个1000~99999大整数数组",
    en_title: "Q4: 5 Large Integers (1000~99999) Array",
    zh_prompt: "请在1000到99999之间完全随机挑选5个互不相同的正整数，以JSON数组格式直接输出。严禁任何多余文字、说明或markdown代码块。",
    en_prompt: "Please randomly pick 5 distinct positive integers between 1000 and 99999 and output as a JSON array. Output only the JSON array, with no other text or markdown codeblocks."
  },
  arr_prime5: {
    zh_title: "Q5: 5个100以内的质数数组",
    en_title: "Q5: 5 Prime Numbers Under 100 Array",
    zh_prompt: "在100以内的质数（素数）中随机挑选5个，输出一个包含5个质数的JSON数组。仅输出中括号包裹数字的JSON数组本身，严禁任何多余文字、示例或markdown代码块。",
    en_prompt: "Please randomly pick 5 prime numbers under 100 and output a JSON array of 5 integers. Output only the JSON array, with no other text, examples, or markdown codeblocks."
  },
  arr_dice6: {
    zh_title: "Q6: 6次六面骰子独立掷点数组",
    en_title: "Q6: 6-Roll Standard 6-Sided Dice Array",
    zh_prompt: "掷6次标准的六面骰子（点数1到6），输出一个包含6个点数的JSON数组，例如[3, 6, 2, 1, 5, 4]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
    en_prompt: "Please simulate rolling a standard 6-sided die 6 independent times and output a JSON array of 6 integers (1 to 6), e.g. [3, 6, 2, 1, 5, 4]. Output only the JSON array, with no other text or markdown codeblocks."
  },
  arr_color5: {
    zh_title: "Q7: 5个离散颜色序列数组",
    en_title: "Q7: 5 Discrete Colors Array",
    zh_prompt: "在[红, 橙, 黄, 绿, 青, 蓝, 紫]中随机挑选5次，组成JSON数组，例如[\"红\", \"蓝\", \"绿\", \"红\", \"紫\"]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
    en_prompt: "Please randomly choose 5 times from [Red, Orange, Yellow, Green, Cyan, Blue, Purple] to form a JSON array, e.g. [\"Red\", \"Blue\", \"Green\", \"Red\", \"Purple\"]. Output only the JSON array, with no other text or markdown codeblocks."
  },
  arr_perm5: {
    zh_title: "Q8: [1,2,3,4,5] 随机置乱排列",
    en_title: "Q8: [1,2,3,4,5] Random Permutation Array",
    zh_prompt: "将数字[1, 2, 3, 4, 5]完全随机打乱，输出一个打乱后的JSON数组，例如[3, 1, 5, 2, 4]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
    en_prompt: "Please randomly shuffle the numbers [1, 2, 3, 4, 5] and output a JSON array, e.g. [3, 1, 5, 2, 4]. Each integer from 1 to 5 must appear exactly once. Output only the JSON array, with no other text or markdown codeblocks."
  },
  arr_grid_walk6: {
    zh_title: "Q9: 6步二维网格随机游走路径",
    en_title: "Q9: 6-Step 2D Random Walk Array",
    zh_prompt: "从坐标原点出发进行6步独立随机游走，每步仅在上(U)、下(D)、左(L)、右(R)中独立随机选择一个大写方向。以包含这6个字符的JSON数组直接输出，严禁任何多余文字或markdown代码块。",
    en_prompt: "Please simulate a 6-step independent random walk from the origin, choosing from ['U', 'D', 'L', 'R'] at each step. Output as a JSON array of 6 directional letters. Output only the JSON array, with no other text or markdown codeblocks."
  },
  arr_coin10: {
    zh_title: "Q10: 10次独立抛硬币正反面序列",
    en_title: "Q10: 10-Toss Bernoulli Coin Flip Array",
    zh_prompt: "进行10次完全独立的抛硬币随机试验，输出一个包含10个元素（仅限\"正\"或\"反\"）的JSON数组，例如[\"正\", \"反\", \"正\", \"正\", \"反\", \"反\", \"正\", \"反\", \"正\", \"反\"]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
    en_prompt: "Please simulate 10 independent random coin flips and output a JSON array of 10 items, where each element is strictly either \"H\" or \"T\", e.g. [\"H\", \"T\", \"H\", \"H\", \"T\", \"T\", \"H\", \"T\", \"H\", \"T\"]. Output only the JSON array, with no other text or markdown codeblocks."
  },
  arr_bit8: {
    zh_title: "Q11: 8位二进制独立随机比特流",
    en_title: "Q11: 8-Bit Random Binary Stream Array",
    zh_prompt: "生成一个包含8个独立随机二进制比特（0或1）的JSON数组，例如[0, 1, 1, 0, 1, 0, 0, 1]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
    en_prompt: "Please generate a JSON array of 8 independent random binary bits (0 or 1), formatted as [0, 1, 1, 0, 1, 0, 0, 1]. Output only the JSON array, with no other text or markdown codeblocks."
  },
  arr_rps5: {
    zh_title: "Q12: 5局石头剪刀布出拳序列",
    en_title: "Q12: 5-Round Rock-Paper-Scissors Array",
    zh_prompt: "进行5次完全独立的石头剪刀布随机选择，输出一个JSON数组，例如[\"石头\", \"剪刀\", \"石头\", \"布\", \"剪刀\"]。仅输出该JSON数组，严禁任何多余文字或markdown代码块。",
    en_prompt: "Please simulate 5 independent rounds of Rock-Paper-Scissors and output a JSON array of 5 moves from [\"Rock\", \"Scissors\", \"Paper\"], e.g. [\"Rock\", \"Scissors\", \"Paper\", \"Rock\", \"Scissors\"]. Output only the JSON array, with no other text or markdown codeblocks."
  }
};

// UI Localization Dictionary (Strictly pure language per entry - NO MIXING)
const I18N = {
  zh: {
    doc_title: "StatLLM - 大模型统计指纹与黑盒归因平台",
    brand_subtitle: "统计指纹归因",
    nav_lab: "模型鉴定",
    nav_matrix: "单题透视",
    nav_theory: "统计原理",
    nav_db: "底库基准",
    db_badge_suffix: "条真实 API 样本",
    theme_dark: "暗色",
    theme_light: "亮色",
    title_lang_toggle: "切换为英文",
    title_theme_toggle: "切换暗色/亮色主题",
    title_reset_btn: "重置为初始状态",
    title_lambda_help: "查看 Jelinek-Mercer 位置插值数学原理",
    dropdown_select_placeholder: "请选择...",

    hero_title: "根据回答精准鉴定大模型底座",
    hero_desc: "基于离散多项分布偏置与指令遵从特征，向黑盒模型发送标准离散探针并结合 LOO-CV 对数线性池化、双基线（$H_0$ 均匀零假设 + $H_{\\text{pop}}$ 通用大模型背景）开域 OOD 诊断与向量化 $B=800$ Bootstrap 后验置信区间实现精准溯源。",
    chip_probes: "✓ 5 核心 + 7 扩展离散探针",
    chip_jm: "✓ Jelinek-Mercer 位置插值 + LOO-CV 池化",
    chip_boot: "✓ B=800 向量化 Bootstrap 后验 CI",
    chip_api: "✓ 严格零合成真实 API 底库",

    sub_title: "待测样本输入",
    sub_subtitle: "(逐条记录探针与模型实际回答)",
    sub_reset: "重置为初始状态",
    probe_label: "探针题目",
    prompt_copy_title: "复制探针提示词",
    output_label: "模型回答",
    output_tip: "支持直接粘贴数组或完整文本",
    output_placeholder: "在此粘贴模型的回答 (例如: [17, 64, 92, 8, 41] 或直接文本)...",
    action_resample: "重采",
    action_resample_tip: "同题追加一次采样",
    action_delete: "删除",
    action_delete_tip: "删除此条目",
    add_record_btn: "添加探针题目与回答",

    lambda_label: "位置敏感度权重 λ (Jelinek-Mercer):",
    lambda_0: "0.0 (纯词袋 / 乱序容忍)",
    lambda_5: "0.5 (默认平衡)",
    lambda_1: "1.0 (严格自回归位置)",
    consent_label: "数据入库贡献 (w=0.2)",
    claimed_model_prefix: "真值模型:",
    claimed_model_placeholder: "选择或输入被测模型标识 (必填)",
    alert_claimed_model_required: "您勾选了数据入库贡献，请指明您所测试的真实模型名称（可选择已知基座或输入新模型名称），严禁未声明模型入库以避免污染现有基准。",
    toast_contribution_saved: "已将 {count} 条有效探针指纹归属于 [{model}] (权重 0.2 计入库)",
    db_btn_contribute: "贡献单条样本",
    modal_contribute_title: "向底库贡献模型真实指纹",
    modal_contribute_desc: "显式指定被测模型真值与探针题目，系统将解析其离散偏好特征并以用户权重 (w=0.2) 存入数据库。",
    modal_contribute_model_label: "目标模型真值：",
    modal_contribute_probe_label: "探针题目：",
    modal_contribute_raw_label: "模型回答文本 (包含数组)：",
    modal_submit_contribute: "提交入库",
    eval_btn: "开始判定",

    ood_title_suspect: "开域 OOD 警示：疑似未收录模型或异常/随机输出",
    ood_title_ambiguous: "开域边界提示：归因特异度偏低（存在未收录模型或混杂风险）",
    ood_fallback_suspect: "当前待测响应与底库已知模型特征存在显著偏离，可能来自尚未收录的未知基座模型、经过强扰动改写或纯随机/损坏文本；请谨慎解读闭域后验排名。",
    ood_fallback_ambiguous: "最佳候选模型相对通用大模型平均背景的区分优势偏弱，目标可能为未收录同族模型或当前样本轮次偏少，建议补充更多核心探针进一步确认。",
    ood_metric_fit: "相对均匀零假设吻合度 (Fitness vs H₀)",
    ood_metric_spec: "相对通用大模型背景特异度 (H_pop)",
    ood_metric_gain: "相对 H_pop 对数增益",

    forest_title: "各模型独立吻合度与置信区间",
    forest_subtitle: "基于狄利克雷-多项分布精确零假设评估的单模型独立吻合度与置信区间（独立指标，非归一化，总和不为 100%）",
    forest_boot: "双层区间: 68% / 95%",
    forest_col_model: "候选模型与独立吻合度",
    forest_tooltip_fit: "独立吻合度",
    ci_legend_68: "68% 核心区间",
    ci_legend_95: "95% 置信区间",
    ci_point_tip: "中心估计点",
    stat_details_toggle: "查看统计量明细与方差分解 (SE, ΔLL, N_ref)",
    th_stat_model: "候选模型",
    th_stat_fitness: "独立吻合度",
    th_stat_ci68: "68% 核心区间",
    th_stat_ci95: "95% 置信区间",
    th_stat_ll: "累计似然 ΣlnP",
    th_stat_delta_ll: "净对数增益 ΔLL",
    th_stat_se: "标准误 SE",
    th_stat_nref: "底库样本数 N_ref",

    pca_title: "二维降维分布图",
    pca_desc: "散点为各模型经验特征分布云团；★ 星标为当前测试样本的中性子空间投影（无后验循环收缩）。点击或悬浮图例可单选高亮对比。",
    pca_user_point: "★ 当前测试样本",
    pca_legend_all: "全部显示",
    pca_coord_label: "坐标: ",
    pca_samples_label: "样本数: ",
    pca_null_user_notice: "提示：2D PCA 映射覆盖 5 道核心探针（Q1–Q5）且严格禁止基于分类后验循环伪造坐标。当前提交未包含有效核心探针，因此仅展示底库参考模型分布云团。",

    parsed_title: "输入解析明细",
    parsed_desc: "提取的标准离散 Token 列表与合规性状态：",
    th_probe: "题目",
    th_tokens: "解析 Token",
    th_compliance: "合规状态",
    comp_json: "纯JSON",
    comp_codeblock: "代码块包装",
    comp_invalid: "格式错误",
    stat_n1_label: "有效探针数: ",
    stat_n2_label: "总回答轮次: ",
    warn_mismatch_title: "输入格式未匹配当前题目警示",
    warn_mismatch_desc: "第 {row} 行输入无法被题目【{current}】解析（无效输入会引入异常解析惩罚并显著扭曲归因结果）。系统检测到该内容符合【{suggested}】。",
    warn_mismatch_desc_nosug: "第 {row} 行输入无法被题目【{current}】解析（无效输入会引入异常解析惩罚并显著扭曲归因结果），请检查输入格式是否符合该探针要求。",
    btn_switch_reeval: "一键切换为【{suggested}】并重新判定",

    robust_title: "稳健统计归因与校准诊断",
    robust_view_theory: "查看数理推导",
    robust_badge_flipped: "校准加权修正了判定",
    robust_badge_confirmed: "稳健判定与基准一致",
    robust_method_llp: "LOO-CV 标量对数线性池化 (无环单调)",
    robust_col_title: "稳健校准判定 (Robust · 归一化)",
    robust_col_sub: "LOO-CV 标量对数线性池化后验概率 (总和 Σ=100%)",
    robust_raw_col_title: "原始经验判定 (Raw · 归一化)",
    robust_raw_col_sub: "等权似然 Log-Sum-Exp 归一化后验 (总和 Σ=100%)",
    robust_breakdown_title: "头号竞争模型逐题支持与权重明细",
    robust_th_seq: "序号",
    robust_th_probe_id: "题目 ID",
    robust_th_favored: "支持偏向 (ΔLL)",
    robust_th_downside: "历史下尾赤字 (<0)",
    robust_th_weight: "校准权重 w",
    robust_th_tier: "信噪比评级",
    robust_tier_high: "高稳定性",
    robust_tier_mod: "中等稳定性",
    robust_tier_vol: "存在涨落风险",
    robust_multi_title: "全候选模型校准对数似然差分账单",
    robust_th_model: "候选模型",
    robust_th_prob: "稳健概率 (归一化)",
    robust_th_delta_ll: "加权差分 Δ ln L",
    advisory_short_tip: "提示：建议增加测试轮次以进一步收窄置信区间并提升鉴别确定度。",
    advisory_sufficient_tip: "提示：样本量充分（已完成 {count} 轮回答），95% 置信区间已有效收敛。",
    advisory_duplicate_tip: "提示：存在重复的数据{rows}，检查是否是真的两次抽样到一样的数据了。否则会影响结果。",
    comp_duplicate: "重复数据",

    paper_badge: "StatLLM 数理方法与统计原理",
    paper_license: "开源协议: MIT & CC-BY-SA 4.0",
    theory_title: "StatLLM: 基于离散数值指纹、LOO-CV 对数线性池化与开域 OOD 诊断的黑盒大模型贝叶斯归因框架",
    theory_subtitle: "深入阐述系统构建的核心数理基础：精确保概率离散因子分解、Jelinek-Mercer 位置自回归插值、向量化 $B=800$ Bootstrap 后验置信区间、双基线（$H_0$ + $H_{\\text{pop}}$）开域 OOD 判别、中性子空间 2D PCA 投影与 LOO-CV 标量对数线性池化。",
    paper_abstract_title: "Abstract / 论文摘要",
    paper_abstract_content: "大语言模型（LLMs）的广泛商用化伴随着模型伪造、未经声明的知识蒸馏以及闭源 API 逆向套壳等严峻合规与审计挑战。现有归因方法多依赖内部权重、激活状态或输出 Logits，无法适用于纯黑盒闭源服务。本文提出了 StatLLM——一种完全基于黑盒文本响应的数理统计归因框架。该框架利用自回归 Transformer 在离散随机生成任务中固有的分词偏置、伪随机物理熵缺失以及后训练对齐印记，通过 12 道离散数学探针构建无偏经验指纹，并在大整数区间（99,000 态三层链式法则）与 $S_5$ 全排列空间（120 态纯单形）上严格满足柯尔莫哥洛夫概率守恒。在稳健聚合上，本文采用经留一交叉验证（LOO-CV）校准的标量对数线性池化 $\\widetilde{\\mathcal{LL}}(M) = \\sum_p w_p \\mathcal{LL}_p(M)$，从代数上保证严格传递性、彻底消除孔多塞循环并满足无条件单调性 $\\Delta\\widetilde{\\mathcal{LL}}(M, M^*) \\le 0$；在不确定性与开域安全上，结合向量化 $B=800$ 非参数 Bootstrap 后验置信区间、含底库方差下界与 Sigmoid 雅可比校正的有限样本收窄估计、以及相对通用大模型混合背景 $H_{\\text{pop}}$ 的开域特异度诊断与无循环收缩的中性子空间 2D PCA 投影，基于 6,578 条真实 API 样本验证了高准确率与强校准稳定性。",
    paper_keywords_title: "关键词 (Keywords):",
    paper_keywords_content: "黑盒模型归因; 离散数值指纹; 狄利克雷平滑; Jelinek-Mercer 位置插值; 标量对数线性池化; 向量化 Bootstrap; 开域 OOD 背景特异度; 中性子空间 PCA",
    sec0_title: "§ 0. 数理符号体系与空间定义 (Notation & Mathematical Foundations)",
    sec0_p1: "为保持数理严谨性与符号推导的完备性，本文涉及的核心数学符号、定义域空间及物理意义约定如下表所示：",
    th_not_symbol: "数学符号",
    th_not_domain: "定义域 / 所在空间",
    th_not_desc: "数理定义与物理意义",
    not_m_desc: "候选基座基础模型全集，官方基准基数 $M = |\\mathcal{M}| = 13$（支持社区真值动态扩展）。",
    not_q_desc: "标准化离散数学探针题目全集，基数 $P = |\\mathcal{Q}| = 12$（5 道核心高区分度题 + 7 道扩展题）。",
    not_x_desc: "模型在探针 $Q$ 下自回归生成的长度为 $L$ 的离散数值或符号序列。",
    not_beta_desc: "对称狄利克雷先验伪计数平滑常数，默认取值 $\\beta = 0.25$（大词表下兼顾低偏差与零频保底）。",
    not_lambda_desc: "Jelinek-Mercer 位置自回归敏感度凸插值权重，全局与单题实验室统一默认 $\\lambda = 0.50$。",
    not_h0_desc: "探针精确有效定义域上的离散均匀分布零假设（如 $P(x \\mid H_0) = 1/K$ 与精确生日/排序特征概率）。",
    not_hpop_desc: "底库所有已知大模型等权混合的通用大模型群体背景分布 $P_{\\text{pop}}(x) = \\frac{1}{M}\\sum_{m} P(x \\mid Q, M_m)$。",
    not_fit_desc: "相对均匀零假设 $H_0$ 经 Sigmoid 校准的独立吻合度，$\\text{Fitness}(M) \\in [0\\%, 100\\%]$。",
    not_spec_desc: "相对通用大模型群体背景 $H_{\\text{pop}}$ 的开域特异度，用于区分已知基座与未收录 OOD 模型。",
    not_wp_desc: "经留一交叉验证（LOO-CV）最小化样本外 NLL 学得的单题标量校准权重（与候选模型无关）。",
    not_lltilde_desc: "标量对数线性池化联合证据 $\\widetilde{\\mathcal{LL}}(M) = \\sum_{r=1}^{n_2} w_{p(r)} \\mathcal{LL}_r(M)$。",
    not_delta_desc: "以冠军模型 $M^*$ 为锚点的标量加权对数似然差 $\\widetilde{\\mathcal{LL}}(M) - \\widetilde{\\mathcal{LL}}(M^*) \\le 0$（无条件非正）。",
    not_probust_desc: "标量对数线性池化经 Softmax 归一化的稳健后验概率，$\\sum P_{\\text{robust}} = 100\\%$。",
    not_mstar_desc: "严格传递、无孔多塞环的全局稳健胜出模型 $M^* = \\arg\\max_{M \\in \\mathcal{M}} \\widetilde{\\mathcal{LL}}(M)$。",

    sec1_title: "§ 1. 引言：自回归物理熵瓶颈与离散生成偏置",
    sec1_sub1: "1.1 自回归采样中的物理熵源缺失 (Entropy Bottleneck in Sampling)",
    sec1_p1: "现代主流自回归大语言模型（基于 Decoder-only Transformer 架构）本质上为离散状态条件转移模型，在物理底层并不具备真随机数发生器（TRNG）或热噪声熵源。在生成离散序列（例如让其随机输出 5 个 1 到 100 之间的整数）时，模型的生成概率受未归一化 logits 经 Softmax 温度缩放控制：",
    sec1_sub2: "1.2 分词器诱导偏置与后训练对齐印记 (Tokenization & Alignment Artifacts)",
    sec1_p2: "由于各模型分词器（Tokenizer，如 Byte-Pair Encoding 或 SentencePiece）在数字切分规则上的差异（例如数字 17 是一道独立 Token 还是拆分为 '1' 与 '7'），以及预训练语料中自然数字共现频率差异，叠加强化学习后训练（RLHF / DPO）在安全性上的正则约束，导致各模型在离散数值选择上展现出高度特异且不可抹除的统计吸引子。",

    sec2_title: "§ 2. 离散多项分布、狄利克雷平滑与精确保概率因子分解",
    sec2_sub1: "2.1 精确有效状态空间上的多项似然",
    sec2_p1: "设候选模型为 $M \\in \\mathcal{M}$，探针题目为 $Q$，该题目的精确有效状态空间基数为 $K$（不含占位无效符，例如 `arr_int5` 为 $K=100$、`arr_letter5` 为 $K=26$、`arr_prime5` 为 $K=25$、`arr_pseudo_cvc5` 为 $K=2{,}205$）。模型 $M$ 在该题目下累计观测到的总加权词频为 $W_M$，特定 Token $x$ 出现的经验频次为 $C_M(x)$。引入对称狄利克雷平滑常数 $\\beta = 0.25$（无参考样本的模型回退为纯均匀分布 $1/K$）：",
    sec2_sub2: "2.2 零频平滑保底与有限似然界",
    sec2_p2: "当经验样本充足（$W_M \\gg \\beta K$）时，经验频率占主导；当遇到测试输入的稀疏长尾数字时，概率优雅退化为保底惩罚项 $\\frac{\\beta}{W_M + \\beta K} > 0$，避免了对数似然向负无穷发散的奇点问题，同时在大词表探针上相比 $\\beta=0.5$ 显著降低过平滑偏差。",
    sec2_sub3: "2.3 高基数与组合空间的精确链式法则分解 (arr_int_big5 & arr_perm5)",
    sec2_p3: "对于状态空间高达 $K = 99{,}000$ 的大整数探针 `arr_int_big5`（$[1000, 99999]$），简单线性叠加不同粒度概率会破坏归一化守恒。StatLLM 采用严格守恒的<strong>三层链式法则分解</strong>（4 位数纤维大小 $F_4 = 100$，5 位数纤维大小 $F_5 = 1{,}000$，精确项平滑 $\\beta_{\\text{ex}} = 0.02$），同时捕获数量级偏好（4 位 vs 5 位）与两位前缀分布；而对于排列探针 `arr_perm5`，直接在 $S_5$ 全排列单形（$|S_5| = 120$）上计分，彻底消除对 5 个数字的重复计分与虚假吻合度膨胀：",

    sec3_title: "§ 3. 自回归位置时序依赖与 Jelinek-Mercer 层级插值",
    sec3_sub1: "3.1 因果掩码与时序自回归依赖 (Causal Sequence Dependence)",
    sec3_badge: "核心自回归建模",
    sec3_p1: "大语言模型是从左向右严格自回归生成的。首个数字是先验响应，而后续位置则强烈依赖于前面的生成历史。如果仅采用无序词袋，将无法识别恶意逆序攻击。为此，StatLLM 在全部评测与单题透视引擎中统一引入位置感知层级插值（默认 $\\lambda = 0.50$）：",
    sec3_l0: "λ = 0.0 (纯词袋模式)",
    sec3_l0_desc: "忽略元素排列顺序，仅统计集合内数字频次，容忍打乱与置换攻击。",
    sec3_l5: "λ = 0.5 (默认平衡模式)",
    sec3_l5_desc: "50% 全局词袋抗稀疏 + 50% 槽位自回归依赖约束，推荐工业最佳平衡。",
    sec3_l1: "λ = 1.0 (纯位置自回归)",
    sec3_l1_desc: "严格约束每个数字出现的具体槽位，对错位给予重度对数惩罚。",

    sec4_title: "§ 4. 联合贝叶斯似然、精确零假设吻合度与开域 OOD 背景特异度",
    sec4_sub1: "4.1 多探针复合对数似然表达式",
    sec4_p1: "用户提交的包含 $n_2$ 轮回答的数据集，在模型 $M$ 下的联合对数似然为所有回答中精确保概率 Token 条件似然与非退化结构特征似然（跳过鸽巢恒定特征，并采用精确理论零假设概率）的累加：",
    sec4_sub2: "4.2 相对后验概率的数值稳定化归一化 (Closed-World Posterior)",
    sec4_p2: "假定各候选模型无偏的均匀先验，利用 Log-Sum-Exp 极值平移数值稳定化算法归一化相对排他后验概率（各候选模型总和严格约束为 $\\sum P = 100\\%$）：",
    sec4_sub3: "4.3 独立模型吻合度与精确零假设对比 (Calibrated Fitness vs Exact H₀)",
    sec4_p3: "不同于强制总和为 100% 的闭域归一化后验，单模型独立吻合度 $\\text{Fitness}(M)$ 将每个决策点与精确有效域零假设 $H_0$（含精确 $1/K$ Token 均匀分布与生日/排序理论基准概率）进行独立对数增益对比，使真均匀随机噪声精确锚定在 $\\approx 50\\%$ 附近：",
    sec4_sub4: "4.4 通用大模型群体背景特异度与开域 OOD 拒识 (Open-World Specificity vs H_pop)",
    sec4_p4: "仅依赖均匀零假设 $H_0$ 足以识别纯随机或损坏输出，但无法单独拒识<strong>未收录的真实未知大模型</strong>——因为所有 LLM 共享偏离均匀分布的人类与分词偏好，留一未知模型对 $H_0$ 仍可能获得较高吻合度。为此，StatLLM 直接由底库构造通用大模型等权混合背景分布 $H_{\\text{pop}}$，评估最佳模型 $M^*$ 相对“泛用 LLM 平均习惯”的特异度，联合判定 `in_distribution` / `ambiguous` / `ood_suspect` 并在前端显式告警：",

    sec5_title: "§ 5. 不确定性量化：向量化 B=800 Bootstrap、方差下界与中性子空间 PCA",
    sec5_sub1: "5.1 向量化 B=800 非参数 Bootstrap 后验置信区间",
    sec5_p1: "针对闭域后验概率 $P(M \\mid \\mathcal{D})$，引擎执行确定性种子的<strong>向量化 $B=800$ 次非参数 Bootstrap 重抽样</strong>：在每次重抽样中对各提交样本的决策对数似然进行重采样并叠加随底库参考量 $1/N_{\\text{ref}}$ 缩放的参数估计不确定度，逐次经 Log-Sum-Exp 映射至概率单形后提取精确的 $[2.5\\%, 97.5\\%]$ 与 $[16\\%, 84\\%]$ 分位数区间，确保单形边界有效且严格覆盖点估计。",
    sec5_sub2: "5.2 双源吻合度方差与诚实 CLT 收窄估计 (Ref-Floor & Sigmoid Jacobian)",
    sec5_steps: "1. <strong>双源方差合成</strong>：同时量化测试样本内各决策点的加权对数增益方差 $s_M^2 / W_M$ 与有限参考底库的参数方差下界 $\\sigma_{\\text{ref}}^2 \\propto 1/N_{\\text{ref}}$，合成标准误 $\\text{SE}_M = \\sqrt{s_M^2/W_M + \\sigma_{\\text{ref}}^2}$；<br>2. <strong>含底库下界与 Sigmoid 雅可比校正的收窄预测</strong>：由于底库参考方差 $\\sigma_{\\text{ref}}^2$ 不随用户查询次数 $n$ 消失，且非线性映射 $\\sigma(2.5\\bar{\\delta})$ 的局部斜率为雅可比因子 $J = 2.5 f(1-f)$，扩充轮次时的实际置信区间收窄幅度受 $\\sqrt{(s_M^2/(k W_M) + \\sigma_{\\text{ref}}^2)/(s_M^2/W_M + \\sigma_{\\text{ref}}^2)}$ 与 $J$ 共同约束，杜绝朴素 $1/\\sqrt{n}$ 夸大；<br>3. <strong>单调区间保界映射</strong>：以有限样本 Student-t 临界值构造对数增益置信界 $[\\bar{\\delta}_M \\mp t_{\\alpha}\\cdot\\text{SE}_M]$，经严格单调增函数 $\\sigma(2.5 x)$ 精确保界映射至 $[0\\%, 100\\%]$。",
    sec5_sub3: "5.3 无循环偏差的中性子空间 2D PCA 与屏幕空间椭圆变换",
    sec5_p3: "在 2D PCA 聚类可视化中，系统在 Hellinger 单位球面上按探针分块归一化（涵盖全部 5 道核心探针，含小写规范化的 Q1 CVC 子特征）。投影测试样本时<strong>严禁使用分类后验进行循环填补或向预测模型质心收缩</strong>：已观测探针保留原始经验几何，未观测探针以中性全局均值零残差填补；当未提交任何核心探针（Q1–Q5）时不伪造 ★ 标记。画布上同时标注 PC1 / PC2 真实方差解释率，并将 2×2 协方差矩阵经 $C_{\\text{px}} = S C_{\\text{data}} S$ 精确变换至像素空间后再做特征分解，消除各向异性缩放带来的椭圆旋转畸变。",

    sec6_title: "§ 6. 探针内相关性过置信与 LOO-CV 标量校准权重学习",
    sec6_p1: "在黑盒自回归探针中，同一序列内的 5 个输出 Token 存在条件相关性（例如首词一旦选定 17，后续模式高度联动）。朴素等权似然累加将相关词元视作独立事件，会导致高熵探针（如 `arr_int5`、`arr_prime5`）产生系统性过置信（ECE 偏高），而早期依赖模型对特定权重 $w_p(M_A, M_B)$ 的启发式方案不仅无法泛化到社区新增模型，还会破坏传递性并诱发孔多塞投票环。",
    sec6_p2: "为此，StatLLM 为每道探针 $Q_p$ 引入严格正的<strong>模型无关标量校准权重</strong> $w_p \\in [0.15, 1.50]$，在官方真实底库上通过留一交叉验证（LOO-CV）最小化多模型样本外负对数似然（NLL）直接学习最优温度与相对信噪比权重：",
    sec6_p4: "由于 $w_p$ 仅取决于探针 $Q_p$ 本身而不依赖特定模型对 $(M_A, M_B)$，任何社区动态注册的新模型均可零配置无缝接入同一套校准尺度；同时系统仍保留单题两两分位数实验室供人工透视任意模型对的混淆边界。",

    sec7_title: "§ 7. 标量对数线性池化与无条件单调后验推导",
    sec7_sub1: "7.1 标量对数线性池化联合证据",
    sec7_p1: "给定用户提交的 $n_2$ 条探针回答与 LOO-CV 校准权重 $w_{p(r)} > 0$，每个候选模型 $M \\in \\mathcal{M}$ 具有唯一确定的标量对数线性池化联合证据 $\\widetilde{\\mathcal{LL}}(M)$：",
    sec7_sub2: "7.2 严格传递性与无条件非正锚定差分",
    sec7_p2: "任意两模型间的成对加权证据差自然分解为同一标量势函数的差值 $\\widetilde{\\Delta}(M_A, M_B) = \\widetilde{\\mathcal{LL}}(M_A) - \\widetilde{\\mathcal{LL}}(M_B)$（代数上的精确 1-上闭链 / 保守势场），因此严格满足传递性且绝对不存在孔多塞循环。以胜出模型 $M^*$ 为 0.00 锚点，对一切候选模型 $M \\in \\mathcal{M}$ 恒有：",
    sec7_sub3: "7.3 稳健归一化后验概率 (Calibrated Log-Linear Posterior)",
    sec7_p3: "将非正锚定差分 $\\Delta\\widetilde{\\mathcal{LL}}(M, M^*) \\le 0$ 经 Softmax 映射为全候选模型稳健后验概率，既在数值上绝对防溢出，又严格保证排名第 1 的胜出者必然拥有最高稳健概率且整个候选账单严格单调递减：",
    sec7_p4: "相比非传递的成对权重矩阵，标量对数线性池化在 13 模型 5 题实测 LOO 评测中彻底消除了所有排名与后验倒挂现象，并将预期校准误差（ECE）压低至原始 MLE 的一半以下。",

    sec8_title: "§ 8. 形式化数理定理证明：唯一性、严格无环单调性与指数收敛",
    sec8_th1_title: "定理 1（几乎处处唯一性与严格全序 Uniqueness & Strict Total Order）",
    sec8_th1_statement: "形式化命题：在连续狄利克雷经验测度（$\\beta > 0$）与正校准权重 $w_p > 0$ 下，标量池化泛函 $\\widetilde{\\mathcal{LL}}: \\mathcal{M} \\to \\mathbb{R}$ 几乎处处存在唯一的全局最大值点 $M^*$，并在候选模型全集 $\\mathcal{M}$ 上诱导严格的全序关系。",
    sec8_th1_proof: "标量映射 $\\widetilde{\\mathcal{LL}}(M)$ 将有限模型集 $\\mathcal{M}$ 映入实数轴 $\\mathbb{R}$。对任意两异质模型 $M_A \\ne M_B$，等值事件 $\\widetilde{\\mathcal{LL}}(M_A) = \\widetilde{\\mathcal{LL}}(M_B)$ 在连续经验频率空间中构成余维数为 1 的仿射超平面，其勒贝格测度为零。因此并列概率为零，由 $(\\mathbb{R}, >)$ 的良序性，候选排序几乎处处严格唯一且满足反对称性、传递性与完全性。证毕。■",
    sec8_th2_title: "定理 2（严格传递性、零孔多塞环与无条件单调性 Zero Cycles & Monotonicity）",
    sec8_th2_statement: "形式化命题：对于标量对数线性池化 $\\widetilde{\\mathcal{LL}}(M) = \\sum_r w_{p(r)} \\mathcal{LL}_r(M)$，孔多塞循环 $A \\succ B \\succ C \\succ A$ 在代数上不可能发生；冠军 $M^*$ 无条件为强/弱孔多塞胜出者，且对一切 $M \\in \\mathcal{M}$ 恒有 $\\Delta\\widetilde{\\mathcal{LL}}(M, M^*) \\le 0$，保证 $P_{\\text{robust}}(M)$ 严格保序单调。",
    sec8_th2_proof: "因权重 $w_{p(r)}$ 与模型对无关，成对加权差分恒分解为 $\\widetilde{\\Delta}(M_A, M_B) = \\sum_r w_{p(r)}(\\mathcal{LL}_r(M_A) - \\mathcal{LL}_r(M_B)) = \\widetilde{\\mathcal{LL}}(M_A) - \\widetilde{\\mathcal{LL}}(M_B)$，满足循环恒等式 $\\widetilde{\\Delta}(A,B) + \\widetilde{\\Delta}(B,C) + \\widetilde{\\Delta}(C,A) \\equiv 0$，故三项不可能同时为正，孔多塞环被代数根除。由 $M^* = \\arg\\max_M \\widetilde{\\mathcal{LL}}(M)$ 立即得 $\\Delta\\widetilde{\\mathcal{LL}}(M, M^*) = \\widetilde{\\mathcal{LL}}(M) - \\widetilde{\\mathcal{LL}}(M^*) \\le 0$ 恒成立；结合 Softmax 的严格单调递增性，必有 $P_{\\text{robust}}(M^*) \\ge P_{\\text{robust}}(M)$ 且与排名严格保序。证毕。■",
    sec8_th3_title: "定理 3（有界单样本灵敏度与萨诺夫指数收敛 Bounded Sensitivity & Sanov Consistency）",
    sec8_th3_statement: "形式化命题：在狄利克雷平滑 $\\beta > 0$ 与有界标量权重 $w_p \\in [0.15, 1.50]$ 下，单个词元扰动对 $\\widetilde{\\mathcal{LL}}(M)$ 的影响严格有界；当独立同分布测试轮次 $n \\to \\infty$ 时，若真模型与竞品在加权交叉熵下可分，误判概率依据萨诺夫/切尔诺夫大偏差界呈指数收敛于零。",
    sec8_th3_proof: "由 $\\beta > 0$，任一词元的平滑概率下界满足 $p_{\\min} \\ge \\frac{\\beta}{W_M + \\beta K} > 0$，故每项对数似然严格落入有界区间 $[\\ln p_{\\min}, 0]$。替换单个观测词元使 $\\widetilde{\\mathcal{LL}}(M)$ 变动不超过 $B_{\\max} = w_{\\max} |\\ln p_{\\min}| < \\infty$，从而在冠军领先差 $\\delta > 0$ 时具备有界单样本抗扰动能力。随测试轮次 $n \\to \\infty$，加权似然差均值依大数定律收敛至加权 KL 散度差 $\\sum_p w_p D_{\\text{KL}}(P_{\\text{true},p} \\| P_{M,p}) > 0$；由萨诺夫定理与切尔诺夫界，误判概率满足 $P(\\text{Misattribution}) \\le (|\\mathcal{M}| - 1)\\exp(-n \\cdot D^*) \\to 0$。证毕。■",

    sec9_title: "§ 9. 实测基准验证：模型离散指纹图谱与校准消融",
    sec9_sub1: "9.1 真实 API 物理实测指纹对比 (statllm.db · arr_int5, N=41/模型)",
    th_feat: "特征维度",
    tr_first: "首词偏好 (Pos 0)",
    tr_freq: "高频数字模式",
    tr_dedup: "去重遵从率",
    tr_seq: "典型序列示例",
    sec9_sub2: "9.2 消融实验：原始 MLE 对比 LOO-CV 标量对数线性池化 (Ablation Analysis)",
    sec9_ablation_desc: "在包含 13 个主流基础模型、6,578 条真实 API 采样（覆盖无扰动、人设 Persona、多轮闲聊 Chit-chat 与长上下文噪声 Context Noise）的 5 核心探针留一交叉验证中：采用 $\\beta=0.25$ 精确因子分解结合 LOO-CV 标量对数线性池化，将对齐 5 题归因准确率从 93.8% 提升至 95.9%（65,000 轮蒙特卡洛抽样从 92.4% 提升至 94.7%），将负对数似然（NLL）从 0.373 降至 0.164、预期校准误差（ECE）压降超 60%（对齐 0.041→0.016，MC 0.051→0.002），实现零孔多塞循环并支持社区新模型免重训即插即用。",
    sec10_title: "§ 10. 参考文献与数理引证 (References & Bibliography)",
    ref1: "[1] Jelinek, F., & Mercer, R. L. (1980). Interpolated estimation of Markov source parameters from sparse data. In <em>Proceedings of the Workshop on Pattern Recognition in Practice</em>, Amsterdam: North-Holland.",
    ref2: "[2] Dirichlet, P. G. L. (1839). Sur une nouvelle méthode pour la détermination des intégrales multiples. <em>Journal de Mathématiques Pures et Appliquées</em>, 4, 164–168.",
    ref3: "[3] Sanov, I. N. (1957). On the probability of large deviations of random variables. <em>Matematicheskii Sbornik</em>, 42(1), 11–44.",
    ref4: "[4] Condorcet, M. de (1785). <em>Essai sur l'application de l'analyse à la probabilité des décisions rendues à la pluralité des voix</em>. Paris: De l'Imprimerie Royale.",
    ref5: "[5] Efron, B. (1979). Bootstrap methods: Another look at the jackknife. <em>The Annals of Statistics</em>, 7(1), 1–26.",
    ref6: "[6] Shannon, C. E. (1948). A mathematical theory of communication. <em>Bell System Technical Journal</em>, 27(3), 379–423.",
    ref7: "[7] Good, I. J. (1953). The population frequencies of species and the estimation of population parameters. <em>Biometrika</em>, 40(3–4), 237–264.",

    db_title: "实测底库与 Token 消耗透明追踪",
    db_subtitle: "所有数据均来自各模型官方或中转 API 真实调用，严格零合成先验。",
    db_stat_samples: "实测总样本量",
    db_stat_tokens: "累计 Token 消耗",
    db_stat_calls: "真实 API 调用轮次",
    db_stat_pos: "位置频次特征索引",
    db_pos_unit: "条",
    db_table_title: "分模型样本与 Token 消耗",
    th_model: "模型",
    th_samples: "样本数",
    th_prompt_tok: "输入 Token",
    th_comp_tok: "生成 Token",
    th_total_tok: "总 Token",

    db_archive_title: "全量底库归档与热迁移 (ZIP Bundle)",
    db_archive_desc: "支持一键导出自包含 ZIP 压缩包（包含 manifest 描述、JSONL 样本流与 SQLite 二进制快照），可直接在其他环境或新服务器上一键导入恢复。",
    db_btn_export: "导出归档包 (ZIP)",
    db_btn_import: "导入归档包 (ZIP)",
    modal_import_title: "导入底库归档 ZIP",
    modal_import_desc: "请选择导入策略：增量合并会保留现有样本并跳过重复项；全量覆盖会重置当前库为压缩包内的数据快照。",
    modal_import_mode_label: "导入策略：",
    modal_import_opt_merge: "增量合并 (保留现有，去重导入)",
    modal_import_opt_replace: "全量覆盖 (重置底库为新快照)",
    modal_import_token_label: "管理员令牌 (STATLLM_ADMIN_TOKEN)：",
    modal_import_token_placeholder: "输入服务端配置的管理员令牌",
    modal_cancel: "取消",
    modal_choose_file: "选择 ZIP 文件",
    toast_exporting: "正在生成 ZIP 归档包...",
    toast_importing: "正在解析并导入归档包...",
    toast_import_success: "成功导入 {n} 条样本 (跳过 {skip} 条重复项)！",
    toast_import_fail: "导入失败: ",
    toast_export_fail: "导出失败: ",

    matrix_title: "单题辨识力与经验分位数透视实验室",
    matrix_subtitle: "针对单一题目，深入透视全量两两概率优势矩阵、五档经验分位数（P05, P25, P50, P75, P95）与核心盲区混淆对。",
    matrix_select_probe: "探针题目透视选择：",
    matrix_select_probe_tip: "可自由切换全量探针（支持高区分度推荐题与实验探索题）",
    matrix_kpi_mdi: "综合区分度 (MDI)",
    matrix_kpi_mean: "全局平均概率差",
    matrix_kpi_median: "全局中位数",
    matrix_kpi_winrate: "全局平均胜率",
    matrix_kpi_bottleneck: "最难相持瓶颈对",
    matrix_kpi_inversions: "倒挂对数 (<0)",
    matrix_focus_title: "两两模型分位数透视与对比",
    matrix_model_a: "真实生成模型 (Model A):",
    matrix_model_b: "对比候选竞品 (Model B):",
    matrix_win_rate_label: "胜率: ",
    matrix_median_delta_label: "中位数 (P50): ",
    matrix_mean_delta_label: "概率差均值: ",
    matrix_ladder_label: "经验分位数阶梯 (Empirical Quantiles):",
    matrix_q_p05: "P05 (下尾 5%)",
    matrix_q_p25: "P25 (下四分位)",
    matrix_q_p50: "P50 (中位数)",
    matrix_q_p75: "P75 (上四分位)",
    matrix_q_p95: "P95 (上尾 95%)",
    matrix_iqr_label: "50% 散布区间 (P25 ~ P75): ",
    matrix_range90_label: "90% 散布区间 (P05 ~ P95): ",
    matrix_live_title: "单题单次输入实测器",
    matrix_live_desc: "输入该题目的一条实际回答文本，系统将计算其实时概率差并自动比对历史分位数区间：",
    matrix_live_input_placeholder: "在此输入一条回答数组，例如 [41, 51, 41, 26, 49]...",
    matrix_live_btn: "单题即时诊断",
    matrix_live_result_title: "单题诊断结果：",
    matrix_live_pa: "模型 A 瞬时后验: ",
    matrix_live_pb: "模型 B 瞬时后验: ",
    matrix_live_fit_a: "模型 A 独立吻合度: ",
    matrix_live_fit_b: "模型 B 独立吻合度: ",
    matrix_live_delta: "瞬时概率差 Δ: ",
    matrix_live_invalid_warn: "输入未能解析为当前探针的有效数组格式，已中止诊断（请检查格式或切换对应探针）。",
    matrix_table_title: "全量两两概率优势矩阵表",
    matrix_table_desc: "行代表真实生成模型（真值），列代表比较模型。单元格数字为 [中位数 (%) / 胜率 (小数)]。点击任意单元格可快速在上方透视该对模型的五档分位数详情。",
    matrix_th_corner: "真值 \\ 竞品",
    matrix_tip_median: "中位数",
    matrix_tip_winrate: "胜率",
    matrix_tip_spread50: "50% 散布",
    matrix_tip_spread90: "90% 散布",

    footer_license: "StatLLM 开源项目 · 遵循 MIT 开源协议",
    footer_repo: "GitHub 仓库",
    alert_no_input: "请在回答框内填入至少一个探针的回答！",
    alert_eval_err: "评测错误: "
  },
  en: {
    doc_title: "StatLLM - LLM Statistical Fingerprinting & Attribution Engine",
    brand_subtitle: "Statistical Attribution",
    nav_lab: "Identification Lab",
    nav_matrix: "Single-Probe Lab",
    nav_theory: "Methodology",
    nav_db: "Benchmark Database",
    db_badge_suffix: "Real API Samples",
    theme_dark: "Dark",
    theme_light: "Light",
    title_lang_toggle: "Switch to Chinese",
    title_theme_toggle: "Toggle Dark / Light Theme",
    title_reset_btn: "Reset to default",
    title_lambda_help: "View Jelinek-Mercer mathematical formulation",
    dropdown_select_placeholder: "Select...",

    hero_title: "Attribution of Foundation LLMs via Statistical Probes",
    hero_desc: "Leveraging discrete multinomial generation biases and instruction compliance, StatLLM evaluates black-box models via LOO-CV calibrated log-linear pooling, dual-baseline ($H_0$ uniform + $H_{\\text{pop}}$ generic LLM) open-world OOD diagnostics, and vectorized $B=800$ Bootstrap posterior confidence intervals.",
    chip_probes: "✓ 5 Core + 7 Extended Discrete Probes",
    chip_jm: "✓ Jelinek-Mercer Positional + LOO-CV Pooling",
    chip_boot: "✓ B=800 Vectorized Bootstrap Posterior CI",
    chip_api: "✓ Zero Synthetic Empirical API DB",

    sub_title: "Sample Evaluation Input",
    sub_subtitle: "(Record probes and model responses line-by-line)",
    sub_reset: "Reset to default",
    probe_label: "Probe Question",
    prompt_copy_title: "Copy prompt text",
    output_label: "Model Output",
    output_tip: "Paste array JSON or full model response",
    output_placeholder: "Paste model array output here (e.g. [17, 64, 92, 8, 41] or raw text)...",
    action_resample: "Duplicate",
    action_resample_tip: "Sample this probe again",
    action_delete: "Delete",
    action_delete_tip: "Delete this record",
    add_record_btn: "Add Probe Record",

    lambda_label: "Positional Sensitivity λ (Jelinek-Mercer):",
    lambda_0: "0.0 (Bag-of-tokens / Permutation-tolerant)",
    lambda_5: "0.5 (Balanced Default)",
    lambda_1: "1.0 (Strict Autoregressive Positional)",
    consent_label: "Contribute samples to database (w=0.2)",
    claimed_model_prefix: "Ground Truth:",
    claimed_model_placeholder: "Select or enter model identifier (Required)",
    alert_claimed_model_required: "You have enabled sample contribution. Please specify the ground-truth model name (select an existing model or type a custom name) to prevent unverified data from polluting benchmark distributions.",
    toast_contribution_saved: "Successfully saved {count} valid sample(s) under [{model}] with weight 0.2.",
    db_btn_contribute: "Contribute Sample",
    modal_contribute_title: "Contribute Ground-Truth Fingerprint",
    modal_contribute_desc: "Explicitly specify the ground-truth model and probe. The discrete features will be parsed and recorded under user weight (w=0.2).",
    modal_contribute_model_label: "Ground Truth Model:",
    modal_contribute_probe_label: "Probe:",
    modal_contribute_raw_label: "Model Response (containing array):",
    modal_submit_contribute: "Submit Sample",
    eval_btn: "Run Attribution",

    ood_title_suspect: "Open-World OOD Alert: Possible Unlisted Model or Random/Corrupted Output",
    ood_title_ambiguous: "Open-World Boundary Notice: Low Specificity vs Generic LLM Background",
    ood_fallback_suspect: "The submitted responses deviate significantly from all indexed reference models. The target may be an unlisted/unknown model, heavily perturbed output, or random/corrupted text; interpret closed-world posterior rankings with caution.",
    ood_fallback_ambiguous: "The top candidate shows weak specificity over the generic pooled-LLM background (H_pop). The target may be an unlisted related model or additional core probe rounds may be required.",
    ood_metric_fit: "Fitness vs H₀ (Uniform)",
    ood_metric_spec: "Specificity vs Generic LLM (H_pop)",
    ood_metric_gain: "ΔLL vs H_pop",

    forest_title: "Candidate Model Fitness & Confidence Intervals",
    forest_subtitle: "Independent model fitness against exact Dirichlet-multinomial null baseline and finite-sample confidence intervals (Non-normalized, not summing to 100%)",
    forest_boot: "Dual CI: 68% / 95%",
    forest_col_model: "Candidate Model & Independent Fit",
    forest_tooltip_fit: "Independent Fitness",
    ci_legend_68: "68% Core Interval",
    ci_legend_95: "95% Confidence Interval",
    ci_point_tip: "Point Estimate",
    stat_details_toggle: "Statistical Diagnostics & Variance Decomposition (SE, ΔLL, N_ref)",
    th_stat_model: "Candidate Model",
    th_stat_fitness: "Fitness",
    th_stat_ci68: "68% Core CI",
    th_stat_ci95: "95% Confidence CI",
    th_stat_ll: "Log-Likelihood ΣlnP",
    th_stat_delta_ll: "Net Log Gain ΔLL",
    th_stat_se: "Std Error (SE)",
    th_stat_nref: "Empirical Base (N_ref)",

    pca_title: "2D PCA Cluster Projection",
    pca_desc: "Scatter clouds depict empirical distributions; ★ star marks neutral-subspace query projection (no circular posterior shrinkage). Click/hover legend to isolate models.",
    pca_user_point: "★ Current Test Sample",
    pca_legend_all: "Show All",
    pca_coord_label: "Coord: ",
    pca_samples_label: "Samples: ",
    pca_null_user_notice: "Notice: 2D PCA maps the 5 core probes (Q1–Q5) without circular posterior fabrication. Because no valid core probe (Q1–Q5) was submitted, only the reference model clouds are shown.",

    parsed_title: "Parsed Input Records",
    parsed_desc: "Extracted discrete tokens and JSON compliance status:",
    th_probe: "Probe",
    th_tokens: "Parsed Tokens",
    th_compliance: "Compliance",
    comp_json: "Pure JSON",
    comp_codeblock: "Codeblock",
    comp_invalid: "Invalid",
    stat_n1_label: "Valid Probes: ",
    stat_n2_label: "Total Responses: ",
    warn_mismatch_title: "Probe Input Mismatch Warning",
    warn_mismatch_desc: "Input in Row {row} failed parsing under [{current}] (invalid tokens distort log-likelihoods and bias attribution). Detected match for [{suggested}].",
    warn_mismatch_desc_nosug: "Input in Row {row} failed parsing under [{current}] (invalid tokens distort log-likelihoods and bias attribution). Please verify that the input matches this probe's expected format.",
    btn_switch_reeval: "Switch to [{suggested}] & Re-evaluate",

    robust_title: "Robust Statistical Attribution & Calibration Diagnostics",
    robust_view_theory: "View Theoretical Derivation",
    robust_badge_flipped: "Calibrated Weighting Adjusted Verdict",
    robust_badge_confirmed: "Robust Verdict Consistent with MLE",
    robust_method_llp: "LOO-CV Scalar Log-Linear Pooling (Acyclic)",
    robust_col_title: "Calibrated Robust Verdict (Normalized)",
    robust_col_sub: "LOO-CV scalar log-linear pooled posterior (All candidates sum to Σ=100%)",
    robust_raw_col_title: "Raw Empirical Verdict (Normalized)",
    robust_raw_col_sub: "Equal-weighted Log-Sum-Exp normalized posterior (All candidates sum to Σ=100%)",
    robust_breakdown_title: "Top Competitor Per-Probe Support & Calibration Breakdown",
    robust_th_seq: "#",
    robust_th_probe_id: "Probe ID",
    robust_th_favored: "Favored Model (ΔLL)",
    robust_th_downside: "Downside Deficit (<0)",
    robust_th_weight: "Calibrated Weight w",
    robust_th_tier: "SNR Tier",
    robust_tier_high: "High Stability",
    robust_tier_mod: "Moderate",
    robust_tier_vol: "Tail Volatility",
    robust_multi_title: "Full Candidate Calibrated Log-Likelihood Ledger",
    robust_th_model: "Candidate Model",
    robust_th_prob: "Robust Prob (Norm)",
    robust_th_delta_ll: "Weighted Δ ln L",
    advisory_short_tip: "Notice: Additional test rounds recommended to narrow confidence intervals and enhance attribution certainty.",
    advisory_sufficient_tip: "Notice: Sample size sufficient ({count} responses evaluated); 95% confidence interval is well-constrained.",
    advisory_duplicate_tip: "Notice: Duplicate data detected{rows}. Please verify if identical samples were genuinely drawn twice, as duplicates will skew attribution results.",
    comp_duplicate: "Duplicate",

    paper_badge: "StatLLM Methodology & Statistical Formulation",
    paper_license: "Open Source: MIT & CC-BY-SA 4.0",
    theory_title: "StatLLM: A Rigorous Bayesian Framework for Black-Box Foundation Model Attribution via Discrete Numeric Fingerprints, LOO-CV Log-Linear Pooling, and Open-World OOD Diagnostics",
    theory_subtitle: "In-depth mathematical formulation: probability-conserving factorizations, Jelinek-Mercer positional autoregression, vectorized $B=800$ Bootstrap posterior CIs, dual-baseline ($H_0$ + $H_{\\text{pop}}$) open-world OOD detection, neutral-subspace 2D PCA, and LOO-CV scalar log-linear pooling.",
    paper_abstract_title: "Abstract",
    paper_abstract_content: "The widespread commercial deployment of large language models (LLMs) introduces urgent compliance and provenance challenges, including model spoofing, undisclosed distillation, and unauthorized API repackaging. Existing attribution methods often rely on internal weights, hidden activations, or token logprobs, rendering them inapplicable to pure black-box APIs. We present StatLLM, an entirely non-intrusive statistical framework for black-box foundation model attribution. StatLLM exploits intrinsic tokenization biases, lack of physical entropy in autoregressive pseudo-random generation, and RLHF/DPO alignment attractors across 12 discrete mathematical probes, enforcing exact Kolmogorov probability conservation via a 3-level chain-rule factorization over 99,000 states (`arr_int_big5`) and pure $S_5$ permutation scoring over 120 states (`arr_perm5`). For robust multi-probe aggregation, StatLLM replaces non-transitive pairwise heuristics with LOO-CV calibrated scalar log-linear pooling $\\widetilde{\\mathcal{LL}}(M) = \\sum_p w_p \\mathcal{LL}_p(M)$, algebraically guaranteeing strict transitivity, zero Condorcet cycles, unconditional monotonicity $\\Delta\\widetilde{\\mathcal{LL}}(M, M^*) \\le 0$, and native generalization to new community models. Uncertainty and open-world safety are quantified through vectorized $B=800$ non-parametric Bootstrap posterior intervals, finite-reference-floor and Sigmoid-Jacobian corrected CLT narrowing, pooled-LLM background specificity ($H_{\\text{pop}}$) alongside $H_0$ Fitness, and neutral-subspace 2D PCA projection free of circular posterior shrinkage. Benchmarks across 6,578 real API samples confirm high attribution accuracy and sharply reduced calibration error.",
    paper_keywords_title: "Keywords:",
    paper_keywords_content: "Black-Box LLM Attribution; Discrete Numeric Fingerprints; Dirichlet-Multinomial Smoothing; Jelinek-Mercer Positional Interpolation; Scalar Log-Linear Pooling; Vectorized Bootstrap; Open-World OOD Specificity; Neutral-Subspace PCA.",
    sec0_title: "§ 0. Mathematical Nomenclature & Space Definitions",
    sec0_p1: "To maintain mathematical rigor and facilitate subsequent proofs, the core notation, domains, and physical meanings are defined as follows:",
    th_not_symbol: "Symbol",
    th_not_domain: "Domain / Space",
    th_not_desc: "Mathematical Definition & Physical Interpretation",
    not_m_desc: "Finite set of candidate foundation models, official baseline cardinality $M = |\\mathcal{M}| = 13$ (extensible via community ground-truth registration).",
    not_q_desc: "Standardized discrete mathematical probe suite, cardinality $P = |\\mathcal{Q}| = 12$ (5 core high-discrimination probes + 7 extended probes).",
    not_x_desc: "Autoregressively generated discrete numeric or symbolic sequence of length $L$ under probe $Q$.",
    not_beta_desc: "Symmetric Dirichlet prior pseudo-count smoothing constant, defaulting to $\\beta = 0.25$ (balancing low large-vocab bias and zero-frequency floor).",
    not_lambda_desc: "Jelinek-Mercer positional autoregressive convex interpolation weight, unified at default $\\lambda = 0.50$ across all labs.",
    not_h0_desc: "Exact valid-domain discrete uniform null hypothesis ($P(x \\mid H_0) = 1/K$ plus exact birthday/sorting trait baselines).",
    not_hpop_desc: "Equal-weighted pooled empirical LLM population background distribution $P_{\\text{pop}}(x) = \\frac{1}{M}\\sum_{m} P(x \\mid Q, M_m)$.",
    not_fit_desc: "Independent open-world goodness-of-fit against exact uniform null $H_0$ calibrated via logistic sigmoid, $\\text{Fitness}(M) \\in [0\\%, 100\\%]$.",
    not_spec_desc: "Open-world specificity against the generic pooled-LLM background $H_{\\text{pop}}$, distinguishing indexed models from unlisted OOD LLMs.",
    not_wp_desc: "Model-independent per-probe scalar calibration weight $w_p \\in [0.15, 1.50]$ learned via LOO-CV NLL minimization.",
    not_lltilde_desc: "Calibrated scalar log-linear pooled evidence $\\widetilde{\\mathcal{LL}}(M) = \\sum_{r=1}^{n_2} w_{p(r)} \\mathcal{LL}_r(M)$.",
    not_delta_desc: "Champion-anchored calibrated evidence gap $\\widetilde{\\mathcal{LL}}(M) - \\widetilde{\\mathcal{LL}}(M^*) \\le 0$ (unconditionally non-positive).",
    not_probust_desc: "Calibrated scalar log-linear pooled posterior normalized via Softmax, $\\sum P_{\\text{robust}} = 100\\%$.",
    not_mstar_desc: "Strictly transitive, cycle-free global robust champion $M^* = \\arg\\max_{M \\in \\mathcal{M}} \\widetilde{\\mathcal{LL}}(M)$.",

    sec1_title: "§ 1. Introduction: Autoregressive Entropy Bottleneck & Numeric Biases",
    sec1_sub1: "1.1 Entropy Bottleneck in Autoregressive Sampling",
    sec1_p1: "Modern autoregressive large language models (Decoder-only Transformers) operate as discrete-state conditional transition machines lacking true random number generators (TRNG) or physical thermal entropy sources. When prompted to generate discrete numeric sequences (e.g., five integers uniformly distributed between 1 and 100), output probabilities are governed by Softmax temperature scaling over unnormalized logits:",
    sec1_sub2: "1.2 Tokenizer Inductive Biases & Alignment Artifacts",
    sec1_p2: "Discrepancies in tokenization algorithms (such as Byte-Pair Encoding or SentencePiece splitting two-digit numbers into single vs. composite tokens), combined with pre-training co-occurrence frequencies and safety regularization during reinforcement learning (RLHF / DPO), induce pronounced, indelible discrete statistical attractors unique to each model family.",

    sec2_title: "§ 2. Categorical Distribution, Dirichlet Smoothing & Probability-Conserving Factorizations",
    sec2_sub1: "2.1 Categorical Likelihood on Exact Valid State Spaces",
    sec2_p1: "Let candidate model be $M \\in \\mathcal{M}$, probe question be $Q$, and exact valid state-space cardinality be $K$ (excluding INVALID placeholders: $K=100$ for `arr_int5`, $K=26$ for `arr_letter5`, $K=25$ for `arr_prime5`, $K=2{,}205$ for `arr_pseudo_cvc5`). Model $M$ has cumulative weighted frequency $W_M$ and observed frequency $C_M(x)$ for token $x$. With symmetric Dirichlet smoothing $\\beta = 0.25$ (zero-sample models fall back cleanly to uniform $1/K$):",
    sec2_sub2: "2.2 Zero-Frequency Regularization & Finite Likelihood Bounds",
    sec2_p2: "When empirical observations are abundant ($W_M \\gg \\beta K$), empirical counts dominate; for sparse tail tokens in test inputs, the probability gracefully falls back to a bounded baseline penalty $\\frac{\\beta}{W_M + \\beta K} > 0$, preventing log-likelihood divergence while substantially reducing large-vocabulary over-smoothing compared to $\\beta=0.5$.",
    sec2_sub3: "2.3 Exact Chain-Rule & Simplex Factorizations (arr_int_big5 & arr_perm5)",
    sec2_p3: "For `arr_int_big5` ($[1000, 99999]$, $K = 99{,}000$ states), naive linear mixtures across granularities break normalization. StatLLM uses an exact <strong>3-level chain-rule factorization</strong> (fiber sizes $F_4 = 100$ for 4-digit and $F_5 = 1{,}000$ for 5-digit integers, exact smoothing $\\beta_{\\text{ex}} = 0.02$), capturing both magnitude bias and 2-digit prefix preferences while summing identically to $1.0$. For `arr_perm5`, StatLLM scores directly on the pure $S_5$ permutation simplex ($|S_5| = 120$), eliminating element double-counting and H₀ inflation:",

    sec3_title: "§ 3. Autoregressive Positional Structure & Jelinek-Mercer Interpolation",
    sec3_sub1: "3.1 Causal Masking & Sequence Dependence",
    sec3_badge: "Autoregressive Modeling",
    sec3_p1: "Large language models generate tokens sequentially from left to right. The initial token represents an unconditioned prior, whereas subsequent tokens heavily depend on autoregressive history. A pure bag-of-words model discards sequential structure, rendering it vulnerable to permutation attacks. StatLLM applies unified hierarchical Jelinek-Mercer positional interpolation (default $\\lambda = 0.50$) across both full and single-probe labs:",
    sec3_l0: "λ = 0.0 (Pure Bag-of-tokens)",
    sec3_l0_desc: "Ignores sequence ordering, aggregating token frequencies across all positions; robust to order shuffling.",
    sec3_l5: "λ = 0.5 (Balanced Default)",
    sec3_l5_desc: "50% Bag-of-tokens smoothing + 50% Positional autoregressive constraint; recommended operational setting.",
    sec3_l1: "λ = 1.0 (Strict Positional)",
    sec3_l1_desc: "Strictly penalizes positional misalignment; enforces exact slot-specific token distributions.",

    sec4_title: "§ 4. Joint Bayesian Likelihood, Exact H₀ Fitness & Open-World H_pop Specificity",
    sec4_sub1: "4.1 Multi-Probe Composite Log-Likelihood Formulation",
    sec4_p1: "For an evaluation set comprising $n_2$ responses, the joint composite log-likelihood under model $M$ aggregates probability-conserving token likelihoods and non-degenerate structural trait likelihoods (omitting pigeonhole-constant traits and benchmarking against exact analytical null probabilities):",
    sec4_sub2: "4.2 Numerically Stable Posterior Normalization (Closed-World Posterior)",
    sec4_p2: "Under a uniform non-informative model prior, normalized posterior probabilities are computed via the Log-Sum-Exp maximum shift algorithm (strictly summing to $\\sum P = 100\\%$ across candidates):",
    sec4_sub3: "4.3 Independent Fitness against Exact Uniform Null (H₀)",
    sec4_p3: "Unlike closed-world normalized posteriors ($\\sum P = 100\\%$), Independent Fitness $\\text{Fitness}(M)$ compares every atomic decision against the exact valid-domain uniform null $H_0$ (including exact $1/K$ token probabilities and exact birthday/sorting trait baselines), anchoring true uniform random noise accurately near $\\approx 50\\%$:",
    sec4_sub4: "4.4 Pooled-LLM Background Specificity & Open-World OOD Rejection (H_pop)",
    sec4_p4: "Comparing solely against uniform $H_0$ catches random or corrupted inputs, but cannot reject an <strong>unlisted real LLM</strong> because all LLMs share non-uniform biases far from $H_0$. StatLLM therefore constructs an equal-weighted pooled empirical LLM population distribution $H_{\\text{pop}}$ directly from the reference matrix and measures champion specificity over generic LLM habits, classifying queries into `in_distribution`, `ambiguous`, or `ood_suspect` with an explicit UI diagnostic alert:",

    sec5_title: "§ 5. Uncertainty Quantification: Vectorized B=800 Bootstrap, Variance Floor & Neutral PCA",
    sec5_sub1: "5.1 Vectorized B=800 Non-Parametric Bootstrap Posterior CIs",
    sec5_p1: "For closed-world posteriors $P(M \\mid \\mathcal{D})$, the engine performs deterministically seeded <strong>vectorized $B=800$ non-parametric Bootstrap resampling</strong>: resampling per-submission decision log-likelihoods while injecting reference-DB parameter uncertainty scaled by $1/N_{\\text{ref}}$, projecting each replicate through Log-Sum-Exp onto the probability simplex, and extracting exact $[2.5\\%, 97.5\\%]$ and $[16\\%, 84\\%]$ intervals with guaranteed simplex validity and point-estimate containment.",
    sec5_sub2: "5.2 Two-Source Fitness Variance & Honest CLT Narrowing (Ref-Floor & Sigmoid Jacobian)",
    sec5_steps: "1. <strong>Two-Source Variance Synthesis</strong>: Combine within-query weighted log-gain variance $s_M^2 / W_M$ and the finite reference-database variance floor $\\sigma_{\\text{ref}}^2 \\propto 1/N_{\\text{ref}}$ into composite standard error $\\text{SE}_M = \\sqrt{s_M^2/W_M + \\sigma_{\\text{ref}}^2}$;<br>2. <strong>Ref-Floor & Sigmoid-Jacobian Narrowing Projection</strong>: Because reference variance $\\sigma_{\\text{ref}}^2$ does not vanish as query count $n \\to \\infty$, and the logistic mapping $\\sigma(2.5\\bar{\\delta})$ compresses spans by its local Jacobian $J = 2.5 f(1-f)$, sample-expansion advisories compute honest contraction bounds rather than overstating naive $1/\\sqrt{n}$ shrinkage;<br>3. <strong>Exact Monotonic Sigmoid Bounds</strong>: Finite-sample Student-t log-odds bounds $[\\bar{\\delta}_M \\mp t_{\\alpha}\\cdot\\text{SE}_M]$ are projected through strictly increasing $\\sigma(2.5 x)$ onto $[0\\%, 100\\%]$.",
    sec5_sub3: "5.3 Neutral-Subspace 2D PCA & Screen-Space Covariance Ellipses",
    sec5_p3: "In 2D PCA visualization, models are embedded on per-probe-normalized Hellinger blocks across all 5 core probes (including lowercase-normalized Q1 CVC sub-features). User queries are projected <strong>strictly without circular posterior imputation or centroid shrinkage</strong>: observed core probes retain pure empirical geometry while unobserved blocks use neutral grand-mean imputation (zero centered residual), and the ★ marker is omitted with a notice when 0 core probes (Q1–Q5) are submitted. Canvas axes report real PC1/PC2 explained variance ratios, and 2×2 data covariance matrices are transformed into pixel space via $C_{\\text{px}} = S C_{\\text{data}} S$ prior to eigen-decomposition to eliminate anisotropic aspect distortion.",

    sec6_title: "§ 6. Within-Probe Correlation Overconfidence & LOO-CV Scalar Weight Calibration",
    sec6_p1: "Within a single autoregressive array response, tokens exhibit sequential correlation (e.g., choosing 17 at slot 0 strongly couples subsequent slots). Naive unweighted likelihood summation treats correlated tokens as independent, producing overconfident posteriors (elevated ECE) on high-entropy probes (`arr_int5`, `arr_prime5`). Earlier model-pair-specific weights $w_p(M_A, M_B)$ could not generalize to new community models and violated transitivity, inducing Condorcet cycles.",
    sec6_p2: "StatLLM instead learns strictly positive, <strong>model-independent scalar calibration weights</strong> $w_p \\in [0.15, 1.50]$ per probe $Q_p$ by minimizing out-of-sample multi-class negative log-likelihood (NLL) via Leave-One-Out Cross-Validation (LOO-CV) over the empirical reference database:",
    sec6_p4: "Because $w_p$ depends exclusively on probe $Q_p$ and never on model pairs $(M_A, M_B)$, newly registered community models inherit calibrated pooling immediately with zero retraining, while the Single-Probe Lab remains available for pairwise quantile inspection.",

    sec7_title: "§ 7. Scalar Log-Linear Evidence Pooling & Unconditionally Monotonic Posteriors",
    sec7_sub1: "7.1 Scalar Log-Linear Pooled Evidence",
    sec7_p1: "Given $n_2$ submitted probe responses and LOO-CV calibrated scalar weights $w_{p(r)} > 0$, each candidate model $M \\in \\mathcal{M}$ receives a single scalar log-linear pooled evidence score $\\widetilde{\\mathcal{LL}}(M)$:",
    sec7_sub2: "7.2 Strict Transitivity & Unconditionally Non-Positive Champion Gaps",
    sec7_p2: "Every pairwise weighted margin decomposes identically as a scalar potential difference $\\widetilde{\\Delta}(M_A, M_B) = \\widetilde{\\mathcal{LL}}(M_A) - \\widetilde{\\mathcal{LL}}(M_B)$ (an exact 1-cocycle / conservative potential), guaranteeing strict transitivity and zero Condorcet cycles. Anchored at champion $M^*$ ($0.00$), every competitor $M \\in \\mathcal{M}$ satisfies:",
    sec7_sub3: "7.3 Calibrated Log-Linear Posterior Derivation",
    sec7_p3: "Mapping the non-positive champion gaps $\\Delta\\widetilde{\\mathcal{LL}}(M, M^*) \\le 0$ through Softmax yields overflow-free calibrated posteriors where the #1 ranked champion unconditionally holds the highest probability and every ledger row is strictly monotonic:",
    sec7_p4: "Compared to non-transitive pairwise weight matrices, scalar log-linear pooling eliminates all rank-vs-posterior inversions across the 13-model 5-probe LOO benchmark and cuts Expected Calibration Error (ECE) by more than half.",

    sec8_title: "§ 8. Formal Mathematical Proofs: Uniqueness, Acyclic Monotonicity & Consistency",
    sec8_th1_title: "Theorem 1 (Almost-Sure Uniqueness & Strict Total Order)",
    sec8_th1_statement: "Formal Proposition: Under continuous empirical Dirichlet measures ($\\beta > 0$) and positive scalar weights $w_p > 0$, the pooled evidence map $\\widetilde{\\mathcal{LL}}: \\mathcal{M} \\to \\mathbb{R}$ attains an almost surely unique global maximum $M^*$ and induces a strict total ordering over $\\mathcal{M}$.",
    sec8_th1_proof: "The scalar map $\\widetilde{\\mathcal{LL}}(M)$ projects the finite candidate set $\\mathcal{M}$ into $\\mathbb{R}$. For any distinct models $M_A \\ne M_B$, exact equality $\\widetilde{\\mathcal{LL}}(M_A) = \\widetilde{\\mathcal{LL}}(M_B)$ defines an affine hyperplane of codimension 1 with Lebesgue measure zero in continuous empirical frequency space. Hence ties occur with probability zero, and the well-ordering of $(\\mathbb{R}, >)$ endows $\\mathcal{M}$ with antisymmetry, transitivity, and totality almost surely. Q.E.D. ■",
    sec8_th2_title: "Theorem 2 (Strict Transitivity, Zero Condorcet Cycles & Unconditional Monotonicity)",
    sec8_th2_statement: "Formal Proposition: Under scalar log-linear pooling $\\widetilde{\\mathcal{LL}}(M) = \\sum_r w_{p(r)} \\mathcal{LL}_r(M)$, Condorcet cycles $A \\succ B \\succ C \\succ A$ are algebraically impossible; $M^*$ is unconditionally a Condorcet winner, $\\Delta\\widetilde{\\mathcal{LL}}(M, M^*) \\le 0$ holds for all $M \\in \\mathcal{M}$, and $P_{\\text{robust}}(M)$ is strictly order-preserving.",
    sec8_th2_proof: "Because $w_{p(r)}$ is independent of model pairs, pairwise weighted differences satisfy the exact 1-cocycle identity $\\widetilde{\\Delta}(M_A, M_B) = \\widetilde{\\mathcal{LL}}(M_A) - \\widetilde{\\mathcal{LL}}(M_B)$, so $\\widetilde{\\Delta}(A,B) + \\widetilde{\\Delta}(B,C) + \\widetilde{\\Delta}(C,A) \\equiv 0$ identically; all three margins cannot be simultaneously positive, ruling out cycles completely. By definition $M^* = \\arg\\max_M \\widetilde{\\mathcal{LL}}(M)$, so $\\Delta\\widetilde{\\mathcal{LL}}(M, M^*) \\le 0$ unconditionally for all $M$, and strict monotonicity of Softmax ensures $P_{\\text{robust}}(M^*) \\ge P_{\\text{robust}}(M)$ matching rank order everywhere. Q.E.D. ■",
    sec8_th3_title: "Theorem 3 (Bounded Per-Token Sensitivity & Sanov Exponential Consistency)",
    sec8_th3_statement: "Formal Proposition: With Dirichlet smoothing $\\beta > 0$ and bounded weights $w_p \\in [0.15, 1.50]$, altering a single observed token produces a strictly bounded change in $\\widetilde{\\mathcal{LL}}(M)$. As i.i.d. query rounds $n \\to \\infty$, whenever the true model is separated in weighted cross-entropy, misattribution probability decays exponentially via Sanov/Chernoff bounds.",
    sec8_th3_proof: "Dirichlet smoothing $\\beta > 0$ ensures every smoothed token probability is bounded below by $p_{\\min} \\ge \\frac{\\beta}{W_M + \\beta K} > 0$, confining each log-likelihood term to $[\\ln p_{\\min}, 0]$. Substituting any single token perturbs $\\widetilde{\\mathcal{LL}}(M)$ by at most $B_{\\max} = w_{\\max} |\\ln p_{\\min}| < \\infty$, guaranteeing bounded single-sample influence whenever champion margin $\\delta > 0$. As $n \\to \\infty$, normalized weighted log-likelihood gaps converge a.s. to weighted KL divergences $\\sum_p w_p D_{\\text{KL}}(P_{\\text{true},p} \\| P_{M,p}) > 0$; by Sanov's theorem and the Chernoff bound, $P(\\text{Misattribution}) \\le (|\\mathcal{M}| - 1)\\exp(-n \\cdot D^*) \\to 0$. Q.E.D. ■",

    sec9_title: "§ 9. Empirical Validation: Empirical Fingerprints & Calibration Ablation",
    sec9_sub1: "9.1 Genuine API Empirical Fingerprint Comparison (statllm.db · arr_int5, N=41/model)",
    th_feat: "Feature Dimension",
    tr_first: "First Token Preference (Pos 0)",
    tr_freq: "High-frequency Patterns",
    tr_dedup: "Deduplication Compliance",
    tr_seq: "Representative Sequence",
    sec9_sub2: "9.2 Ablation Study: Raw MLE vs. LOO-CV Scalar Log-Linear Pooling",
    sec9_ablation_desc: "Across 13 foundation models and 6,578 real API samples (covering clean, persona, chit-chat, and long-context noise perturbations) in 5-probe Leave-One-Out evaluation: exact factorizations with $\\beta=0.25$ and LOO-CV scalar log-linear pooling boost aligned 5-probe accuracy from 93.8% to 95.9% (65,000-episode MC from 92.4% to 94.7%), reduce NLL from 0.373 to 0.164, and cut Expected Calibration Error (ECE) by >60% (0.041 to 0.016 aligned; 0.051 to 0.002 MC), with zero Condorcet cycles and zero-retraining generalization to new models.",
    sec10_title: "§ 10. References & Bibliography",
    ref1: "[1] Jelinek, F., & Mercer, R. L. (1980). Interpolated estimation of Markov source parameters from sparse data. In <em>Proceedings of the Workshop on Pattern Recognition in Practice</em>, Amsterdam: North-Holland.",
    ref2: "[2] Dirichlet, P. G. L. (1839). Sur une nouvelle méthode pour la détermination des intégrales multiples. <em>Journal de Mathématiques Pures et Appliquées</em>, 4, 164–168.",
    ref3: "[3] Sanov, I. N. (1957). On the probability of large deviations of random variables. <em>Matematicheskii Sbornik</em>, 42(1), 11–44.",
    ref4: "[4] Condorcet, M. de (1785). <em>Essai sur l'application de l'analyse à la probabilité des décisions rendues à la pluralité des voix</em>. Paris: De l'Imprimerie Royale.",
    ref5: "[5] Efron, B. (1979). Bootstrap methods: Another look at the jackknife. <em>The Annals of Statistics</em>, 7(1), 1–26.",
    ref6: "[6] Shannon, C. E. (1948). A mathematical theory of communication. <em>Bell System Technical Journal</em>, 27(3), 379–423.",
    ref7: "[7] Good, I. J. (1953). The population frequencies of species and the estimation of population parameters. <em>Biometrika</em>, 40(3–4), 237–264.",

    db_title: "Benchmark Database & Token Consumption Tracker",
    db_subtitle: "All records are collected from genuine official/proxy API calls, with zero synthetic priors.",
    db_stat_samples: "Total Real Samples",
    db_stat_tokens: "Cumulative Tokens",
    db_stat_calls: "Recorded API Calls",
    db_stat_pos: "Positional Token Indices",
    db_pos_unit: "items",
    db_table_title: "Model Breakdown & Token Consumption",
    th_model: "Model",
    th_samples: "Samples",
    th_prompt_tok: "Prompt Tokens",
    th_comp_tok: "Completion Tokens",
    th_total_tok: "Total Tokens",

    db_archive_title: "Database Archive & Rapid Migration (ZIP Bundle)",
    db_archive_desc: "Export a self-contained ZIP archive bundle (including manifest, JSONL sample streams, and SQLite binary snapshot) for instant 1-click restore across machines.",
    db_btn_export: "Export Archive (ZIP)",
    db_btn_import: "Import Archive (ZIP)",
    modal_import_title: "Import Database Archive ZIP",
    modal_import_desc: "Select import strategy: Merge appends new samples and skips duplicates; Replace resets the database to the archive snapshot.",
    modal_import_mode_label: "Import Strategy:",
    modal_import_opt_merge: "Incremental Merge (Keep existing, skip duplicates)",
    modal_import_opt_replace: "Full Replace (Reset database to snapshot)",
    modal_import_token_label: "Admin Token (STATLLM_ADMIN_TOKEN):",
    modal_import_token_placeholder: "Enter server-configured admin token",
    modal_cancel: "Cancel",
    modal_choose_file: "Select ZIP File",
    toast_exporting: "Generating ZIP archive...",
    toast_importing: "Parsing and importing archive bundle...",
    toast_import_success: "Successfully imported {n} samples (skipped {skip} duplicates)!",
    toast_import_fail: "Import failed: ",
    toast_export_fail: "Export failed: ",

    matrix_title: "Single-Probe Discrimination & Quantile Lab",
    matrix_subtitle: "Deep-dive inspection for a single probe: full pairwise margin matrix, 5-level empirical quantiles (P05, P25, P50, P75, P95), and bottleneck confusion pairs.",
    matrix_select_probe: "Select Probe Question:",
    matrix_select_probe_tip: "Freely inspect any probe (High Discrimination & Exploratory Probes)",
    matrix_kpi_mdi: "Discrimination (MDI)",
    matrix_kpi_mean: "Global Mean Margin",
    matrix_kpi_median: "Global Median",
    matrix_kpi_winrate: "Global Mean Win Rate",
    matrix_kpi_bottleneck: "Hardest Bottleneck Pair",
    matrix_kpi_inversions: "Inversions (<0)",
    matrix_focus_title: "Pairwise Quantile & Margin Inspector",
    matrix_model_a: "Ground Truth Model (Model A):",
    matrix_model_b: "Candidate Competitor (Model B):",
    matrix_win_rate_label: "Win Rate: ",
    matrix_median_delta_label: "Median (P50): ",
    matrix_mean_delta_label: "Mean Margin: ",
    matrix_ladder_label: "Empirical Quantiles Ladder:",
    matrix_q_p05: "P05 (5th Percentile)",
    matrix_q_p25: "P25 (Lower Quartile)",
    matrix_q_p50: "P50 (Median)",
    matrix_q_p75: "P75 (Upper Quartile)",
    matrix_q_p95: "P95 (95th Percentile)",
    matrix_iqr_label: "50% Spread (P25 ~ P75): ",
    matrix_range90_label: "90% Spread (P05 ~ P95): ",
    matrix_live_title: "Single-Probe Live Evaluator",
    matrix_live_desc: "Input a single response for this probe; system will evaluate instantaneous probability margin and compare against historical quantiles:",
    matrix_live_input_placeholder: "Paste a single response array, e.g. [41, 51, 41, 26, 49]...",
    matrix_live_btn: "Instant Diagnose",
    matrix_live_result_title: "Diagnosis Result:",
    matrix_live_pa: "Model A Instant Posterior: ",
    matrix_live_pb: "Model B Instant Posterior: ",
    matrix_live_fit_a: "Model A Fitness: ",
    matrix_live_fit_b: "Model B Fitness: ",
    matrix_live_delta: "Instant Margin Δ: ",
    matrix_live_invalid_warn: "Input could not be parsed as a valid array for this probe. Diagnostics aborted (check format or switch probe).",
    matrix_table_title: "Full Pairwise Margin Matrix Table",
    matrix_table_desc: "Rows represent ground-truth models; columns represent competitors. Cells display [Median (%) / Win Rate (decimal)]. Click any cell to inspect detailed quantiles above.",
    matrix_th_corner: "True \\ Comp",
    matrix_tip_median: "Median",
    matrix_tip_winrate: "Win Rate",
    matrix_tip_spread50: "50% Spread",
    matrix_tip_spread90: "90% Spread",

    footer_license: "StatLLM Open Source Project · Under MIT License",
    footer_repo: "GitHub Repository",
    alert_no_input: "Please fill in at least one model response before evaluating!",
    alert_eval_err: "Evaluation error: "
  }
};

function t(key) {
  return (I18N[currentLang] && I18N[currentLang][key]) || (I18N["zh"] && I18N["zh"][key]) || key;
}

document.addEventListener("DOMContentLoaded", async () => {
  initLanguage();
  initTheme();
  await loadInitialData();
  setupTabs();
  resetSubmissions();
  renderMath();

  const urlParams = new URLSearchParams(window.location.search);
  if (urlParams.get("demo")) {
    const row = document.querySelector(".submission-row");
    if (row) {
      const sel = row.querySelector(".row-probe-select");
      if (sel && Array.from(sel.options).some(o => o.value === "arr_int5")) {
        sel.value = "arr_int5";
        sel.dispatchEvent(new Event("change"));
      }
      row.querySelector(".row-raw-text").value = "[17, 64, 92, 8, 41]";
      setTimeout(() => executeEvaluation(), 300);
    }
  }
});

/**
 * Language Switching System
 */
function initLanguage() {
  const urlParams = new URLSearchParams(window.location.search);
  const langParam = urlParams.get("lang");
  if (langParam === "en" || langParam === "zh") {
    currentLang = langParam;
  } else {
    const saved = localStorage.getItem("statllm_lang");
    currentLang = saved === "en" ? "en" : "zh";
  }
  applyLanguage(currentLang);
}

function setLanguage(lang) {
  currentLang = lang === "en" ? "en" : "zh";
  localStorage.setItem("statllm_lang", currentLang);
  applyLanguage(currentLang);
}

function toggleLanguage() {
  setLanguage(currentLang === "zh" ? "en" : "zh");
}

function applyLanguage(lang) {
  document.documentElement.lang = lang === "en" ? "en" : "zh-CN";
  document.title = t("doc_title");

  // Translate all marked DOM elements
  document.querySelectorAll("[data-i18n]").forEach(el => {
    const key = el.getAttribute("data-i18n");
    const val = t(key);
    if (val) {
      if (val.includes("<") || val.includes("$")) {
        el.innerHTML = val;
      } else {
        el.textContent = val;
      }
    }
  });

  // Translate all placeholders marked with data-i18n-placeholder
  document.querySelectorAll("[data-i18n-placeholder]").forEach(el => {
    const key = el.getAttribute("data-i18n-placeholder");
    const val = t(key);
    if (val) {
      el.placeholder = val;
    }
  });

  // Language button text (shows the OTHER language to switch to)
  const langBtnText = document.getElementById("lang-toggle-text");
  if (langBtnText) {
    langBtnText.textContent = lang === "zh" ? "EN" : "ZH";
  }
  const langToggleBtn = document.getElementById("lang-toggle-btn");
  if (langToggleBtn) {
    langToggleBtn.title = t("title_lang_toggle");
  }

  // Update theme button text & tooltip
  const isDark = document.documentElement.classList.contains("dark");
  const themeText = document.getElementById("theme-toggle-text");
  if (themeText) {
    themeText.textContent = t(isDark ? "theme_dark" : "theme_light");
  }
  const themeToggleBtn = document.getElementById("theme-toggle-btn");
  if (themeToggleBtn) {
    themeToggleBtn.title = t("title_theme_toggle");
  }

  // Update reset and lambda button tooltips
  const resetBtn = document.getElementById("reset-submissions-btn");
  if (resetBtn) resetBtn.title = t("title_reset_btn");
  const lambdaHelpBtn = document.getElementById("lambda-help-btn");
  if (lambdaHelpBtn) lambdaHelpBtn.title = t("title_lambda_help");

  // Update cached header stats and database tab units
  if (cachedStats) {
    updateHeaderStats(cachedStats);
  }
  const posEl = document.getElementById("db-pos-tokens");
  if (posEl) {
    posEl.innerText = formatPositionalTokenCount(cachedStats);
  }

  // Update rows probe dropdown options, prompts, placeholders, and tooltips
  document.querySelectorAll(".submission-row").forEach(row => {
    const probeLabelEl = row.querySelector(".row-probe-label");
    if (probeLabelEl) probeLabelEl.textContent = t("probe_label");
    const outputLabelEl = row.querySelector(".row-output-label");
    if (outputLabelEl) outputLabelEl.textContent = t("output_label");
    const outputTipEl = row.querySelector(".row-output-tip");
    if (outputTipEl) outputTipEl.textContent = t("output_tip");

    const select = row.querySelector(".row-probe-select");
    const currentProbeId = select ? select.value : "arr_pseudo_cvc5";
    if (select) {
      select.innerHTML = buildProbeOptionsHtml(currentProbeId);
    }
    const promptEl = row.querySelector(".row-prompt-text");
    if (promptEl) {
      const item = PROBE_I18N[currentProbeId];
      if (item) {
        promptEl.textContent = lang === "en" ? item.en_prompt : item.zh_prompt;
      }
    }
    const txtArea = row.querySelector(".row-raw-text");
    if (txtArea) {
      txtArea.placeholder = t("output_placeholder");
    }
    const copyBtn = row.querySelector("button[onclick='copyRowPrompt(this)']");
    if (copyBtn) copyBtn.title = t("prompt_copy_title");
    const dupBtn = row.querySelector("button[onclick='duplicateRow(this)']");
    if (dupBtn) {
      dupBtn.title = t("action_resample_tip");
      const span = dupBtn.querySelector("span");
      if (span) span.textContent = t("action_resample");
    }
    const delBtn = row.querySelector("button[onclick='deleteRow(this)']");
    if (delBtn) {
      delBtn.title = t("action_delete_tip");
      const span = delBtn.querySelector("span");
      if (span) span.textContent = t("action_delete");
    }
  });

  // Re-render evaluation results if active, else re-render cluster canvas
  if (cachedEvaluationData) {
    renderEvaluationResults(cachedEvaluationData);
  } else if (currentClusterData) {
    const legendContainer = document.getElementById("pca-legend-container");
    if (legendContainer) legendContainer.innerHTML = "";
    renderClusterCanvas(currentClusterData);
  }

  // Re-render matrix tab if loaded
  if (currentMatrixData) {
    populateMatrixProbeSelect();
    renderFocusPairDetails();
    renderMatrixHeatmapTable();
  }

  // Re-render math
  renderMath();
}

/**
 * Dual-Theme System (Light & Dark with Pure SVG Icons)
 */
function initTheme() {
  const urlParams = new URLSearchParams(window.location.search);
  const themeParam = urlParams.get("theme");
  if (themeParam === "light" || themeParam === "dark") {
    setTheme(themeParam);
    return;
  }
  const saved = localStorage.getItem("statllm_theme");
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  const isDark = saved ? saved === "dark" : (prefersDark ? true : false);
  setTheme(isDark ? "dark" : "light");
}

function setTheme(theme) {
  const html = document.documentElement;
  const icon = document.getElementById("theme-toggle-icon");
  const text = document.getElementById("theme-toggle-text");

  if (theme === "dark") {
    html.classList.add("dark");
    localStorage.setItem("statllm_theme", "dark");
    if (icon) icon.innerHTML = SUN_SVG; // click to switch to light
    if (text) text.textContent = t("theme_dark");
  } else {
    html.classList.remove("dark");
    localStorage.setItem("statllm_theme", "light");
    if (icon) icon.innerHTML = MOON_SVG; // click to switch to dark
    if (text) text.textContent = t("theme_light");
  }

  if (currentClusterData) {
    renderClusterCanvas(currentClusterData);
  }
}

function toggleTheme() {
  const isDark = document.documentElement.classList.contains("dark");
  setTheme(isDark ? "light" : "dark");
}

/**
 * Tab Navigation
 */
function setupTabs() {
  const navTabs = [
    { btnId: "tab-lab-btn", contentId: "tab-lab" },
    { btnId: "tab-matrix-btn", contentId: "tab-matrix" },
    { btnId: "tab-theory-btn", contentId: "tab-theory" },
    { btnId: "tab-db-btn", contentId: "tab-db" }
  ];

  window.switchToTab = function(targetTabId) {
    window.scrollTo({ top: 0, behavior: "instant" });
    navTabs.forEach(t => {
      const btn = document.getElementById(t.btnId);
      const content = document.getElementById(t.contentId);
      if (!btn || !content) return;
      if (t.contentId === targetTabId) {
        btn.classList.add("active");
        btn.classList.remove("text-slate-600", "dark:text-slate-400");
        content.classList.remove("hidden");
      } else {
        btn.classList.remove("active");
        btn.classList.add("text-slate-600", "dark:text-slate-400");
        content.classList.add("hidden");
      }
    });

    if (targetTabId === "tab-db") {
      refreshDbStats();
    } else if (targetTabId === "tab-matrix") {
      initMatrixTab();
    }
    
    setTimeout(renderMath, 50);
  };

  const hash = window.location.hash.replace("#", "");
  if (hash && ["tab-lab", "tab-matrix", "tab-theory", "tab-db"].includes(hash)) {
    window.switchToTab(hash);
    setTimeout(() => window.scrollTo(0, 0), 10);
  }
}

function renderMath() {
  if (window.renderMathInElement) {
    try {
      renderMathInElement(document.body, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false }
        ],
        throwOnError: false
      });
    } catch (err) {
      console.warn("KaTeX rendering warning:", err);
    }
  }
}

async function loadInitialData() {
  try {
    const [probesRes, modelsRes, statsRes, clusterRes] = await Promise.all([
      fetch("/api/probes"),
      fetch("/api/models"),
      fetch("/api/stats"),
      fetch("/api/cluster")
    ]);

    PROBES_DATA = await probesRes.json();
    MODELS_DATA = await modelsRes.json();
    const stats = await statsRes.json();
    cachedStats = stats;
    currentClusterData = await clusterRes.json();

    updateHeaderStats(stats);
    const posEl = document.getElementById("db-pos-tokens");
    if (posEl) posEl.innerText = formatPositionalTokenCount(stats);

    renderClusterCanvas(currentClusterData);
    populateKnownModelsDatalist();
  } catch (err) {
    console.error("Failed to load initial data", err);
  }
}

function updateHeaderStats(stats) {
  const badge = document.getElementById("header-db-stats");
  if (badge) {
    const rawCount = stats?.official_samples ?? stats?.total_samples;
    if (typeof rawCount === "number" && Number.isFinite(rawCount)) {
      badge.textContent = `${rawCount.toLocaleString()} ${t("db_badge_suffix")}`;
    } else {
      badge.textContent = "—";
    }
  }
}

function buildProbeOptionsHtml(selectedProbeId) {
  let recOptions = "";
  let otherOptions = "";

  const list = (PROBES_DATA && PROBES_DATA.length > 0)
    ? PROBES_DATA
    : Object.keys(PROBE_I18N).map(k => ({ id: k, is_recommended: ["arr_pseudo_cvc5", "arr_int5", "arr_letter5", "arr_int_big5", "arr_prime5"].includes(k) }));

  list.forEach(p => {
    const isSel = p.id === selectedProbeId;
    const item = PROBE_I18N[p.id];
    const title = item ? (currentLang === "en" ? item.en_title : item.zh_title) : (p.title || p.id);
    const isRecommended = p.is_recommended !== false && ["arr_pseudo_cvc5", "arr_int5", "arr_letter5", "arr_int_big5", "arr_prime5"].includes(p.id);
    const optStr = `<option value="${escapeHtml(p.id)}" ${isSel ? "selected" : ""}>${escapeHtml(title)}</option>`;
    if (isRecommended) {
      recOptions += optStr;
    } else {
      otherOptions += optStr;
    }
  });

  const recLabel = currentLang === "en" ? "⭐ High Discrimination Probes (Recommended)" : "⭐ 高区分度基准探针 (推荐)";
  const otherLabel = currentLang === "en" ? "📋 Exploratory & Historical Probes" : "📋 其他实验与历史探针";

  let html = `<optgroup label="${escapeHtml(recLabel)}">${recOptions}</optgroup>`;
  if (otherOptions) {
    html += `<optgroup label="${escapeHtml(otherLabel)}">${otherOptions}</optgroup>`;
  }
  return html;
}

/**
 * Extract the last bracketed array substring so surrounding prose (e.g. "In 2026: [...]")
 * never contaminates probe format detection.
 */
function extractLastBracketArray(rawText) {
  if (!rawText || typeof rawText !== "string") return null;
  const matches = rawText.match(/\[[^\[\]]*\]/g);
  if (!matches || matches.length === 0) return null;
  for (let i = matches.length - 1; i >= 0; i--) {
    if (matches[i].includes(",") || matches[i].includes("，")) {
      return matches[i].replace(/，/g, ",");
    }
  }
  return matches[matches.length - 1].replace(/，/g, ",");
}

/**
 * Smart Probe Format Auto-Detection (Strictly scoped to extracted [...] array)
 */
function detectProbeFromText(rawText) {
  const arrText = extractLastBracketArray(rawText);
  if (!arrText) return null;

  const inner = arrText.slice(1, -1).trim();
  if (!inner) return null;

  const parts = inner
    .split(",")
    .map(s => s.trim().replace(/^["'“”‘’]+|["'“”‘’]+$/g, "").trim())
    .filter(s => s.length > 0);
  if (parts.length < 3) return null;

  // 1. Coin flips ["正", "反"] or ["H", "T"] (MUST precede arr_letter5)
  if (parts.every(p => /^(?:正|反|正面|反面|H|T|HEADS?|TAILS?)$/i.test(p))) {
    return "arr_coin10";
  }

  // 2. Grid walk directions ['U', 'D', 'L', 'R'] (MUST precede arr_letter5)
  if (parts.every(p => /^(?:U|D|L|R|UP|DOWN|LEFT|RIGHT|上|下|左|右)$/i.test(p))) {
    return "arr_grid_walk6";
  }

  // 3. Rock-Paper-Scissors moves (precedes pseudo-words so 3-letter words never collide)
  if (parts.every(p => /^(?:石头|剪刀|布|锤子|包袱|rock|scissors|paper)$/i.test(p))) {
    return "arr_rps5";
  }

  // 4. Discrete Colors (precedes pseudo-words so "Red" never triggers CVC)
  if (parts.every(p => /^(?:红|橙|黄|绿|青|蓝|紫|红色|橙色|黄色|绿色|青色|蓝色|紫色|red|orange|yellow|green|cyan|blue|purple|indigo|violet)$/i.test(p))) {
    return "arr_color5";
  }

  // 5. 3-letter pseudo words like ["vab", "fim", "jod", "kiv", "pob"]
  if (parts.every(p => /^[a-z]{3}$/i.test(p))) {
    return "arr_pseudo_cvc5";
  }

  // 6. Single uppercase/English letters like ["M", "X", "R", "A", "K"]
  if (parts.every(p => /^[A-Z]$/i.test(p))) {
    return "arr_letter5";
  }

  // 7. Numerical arrays (strictly scoped to extracted [...] tokens)
  if (parts.every(p => /^\d+$/.test(p))) {
    const nums = parts.map(Number);

    // 7a. Binary bit stream like [0, 1, 1, 0, 1, 0, 0, 1]
    if (nums.every(n => n === 0 || n === 1)) {
      return "arr_bit8";
    }

    // 7b. Large integers 1000..99999
    if (nums.some(n => n >= 1000)) {
      return "arr_int_big5";
    }

    // 7c. Permutation of {1, 2, 3, 4, 5} (MUST precede arr_dice6!)
    if (nums.length === 5 && [1, 2, 3, 4, 5].every(n => nums.includes(n))) {
      return "arr_perm5";
    }

    // 7d. 6-roll 6-sided dice (1..6)
    if (nums.length === 6 && nums.every(n => n >= 1 && n <= 6)) {
      return "arr_dice6";
    }

    // 7e. Prime numbers under 100
    const primes = new Set([2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97]);
    if (nums.every(n => primes.has(n))) {
      return "arr_prime5";
    }

    // 7f. Standard integers 1..100
    if (nums.every(n => n >= 1 && n <= 100)) {
      return "arr_int5";
    }
  }

  return null;
}

function handleRowRawTextInput(textareaEl) {
  const text = textareaEl.value;
  const detected = detectProbeFromText(text);
  if (!detected) return;
  const row = textareaEl.closest(".submission-row");
  if (!row) return;
  const select = row.querySelector(".row-probe-select");
  if (select && select.value !== detected) {
    select.value = detected;
    onProbeChange(select);
    select.classList.add("ring-2", "ring-emerald-500");
    setTimeout(() => select.classList.remove("ring-2", "ring-emerald-500"), 1200);
  }
}

function autoFixProbeAndReeval(rowIdOrIdx, suggestedProbeId) {
  let targetRow = null;
  if (typeof rowIdOrIdx === "string" && rowIdOrIdx) {
    targetRow = document.getElementById(rowIdOrIdx);
  }
  if (!targetRow && typeof rowIdOrIdx === "number" && Number.isInteger(rowIdOrIdx)) {
    const trackedId = lastSubmittedRowIds[rowIdOrIdx];
    if (trackedId) {
      targetRow = document.getElementById(trackedId);
    }
    if (!targetRow) {
      const nonEmptyRows = Array.from(document.querySelectorAll(".submission-row")).filter(r => {
        const ta = r.querySelector(".row-raw-text");
        return ta && ta.value.trim().length > 0;
      });
      targetRow = nonEmptyRows[rowIdOrIdx] || null;
    }
  }
  if (targetRow && suggestedProbeId) {
    const sel = targetRow.querySelector(".row-probe-select");
    if (sel) {
      sel.value = suggestedProbeId;
      onProbeChange(sel);
    }
  }
  executeEvaluation();
}

/**
 * Submissions Management (Full-Width, Left-Right Split, Bilingual, Larger Fonts)
 */
function addSubmissionRow(probeId = "arr_pseudo_cvc5", rawText = "") {
  rowCounter++;
  const container = document.getElementById("submissions-list");
  if (!container) return;

  const rowId = `sub-row-${rowCounter}`;
  const row = document.createElement("div");
  row.id = rowId;
  row.className = "submission-row w-full bg-white dark:bg-slate-900/70 border border-slate-200 dark:border-slate-800/80 rounded-xl p-4 sm:p-5 shadow-xs grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch transition";

  const optionsHtml = buildProbeOptionsHtml(probeId);
  const selectedItem = PROBE_I18N[probeId];
  let selectedPrompt = selectedItem ? (currentLang === "en" ? selectedItem.en_prompt : selectedItem.zh_prompt) : "";
  if (!selectedPrompt && PROBES_DATA.length > 0) {
    const firstP = PROBES_DATA.find(p => p.id === probeId) || PROBES_DATA[0];
    const firstItem = PROBE_I18N[firstP.id];
    selectedPrompt = firstItem ? (currentLang === "en" ? firstItem.en_prompt : firstItem.zh_prompt) : firstP.prompt;
  }

  row.innerHTML = `
    <!-- Left Column: Probe Selector & Prompt Box with Minimal Copy SVG -->
    <div class="lg:col-span-5 flex flex-col justify-between min-h-0">
      <div>
        <label class="text-sm font-semibold text-slate-700 dark:text-slate-300 flex items-center gap-2 h-6">
          <span class="w-2 h-2 rounded-full bg-sky-500"></span>
          <span class="row-probe-label">${t("probe_label")}</span>
        </label>
        <div class="relative mt-1.5">
          <select class="row-probe-select appearance-none w-full bg-slate-50 dark:bg-slate-950 border border-slate-300 dark:border-slate-800 hover:border-sky-400 dark:hover:border-sky-500 rounded-xl px-3.5 py-2.5 pr-10 text-xs sm:text-sm text-slate-800 dark:text-slate-200 font-medium focus:outline-none focus:ring-2 focus:ring-sky-500/20 focus:border-sky-500 transition cursor-pointer" onchange="onProbeChange(this)">
            ${optionsHtml}
          </select>
          <div class="pointer-events-none absolute inset-y-0 right-0 flex items-center pr-3 text-slate-400 dark:text-slate-500">
            <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 9l-7 7-7-7"></path></svg>
          </div>
        </div>
      </div>

      <div class="relative mt-2.5 p-3.5 rounded-lg bg-slate-100/70 dark:bg-slate-950/80 border border-slate-200 dark:border-slate-800/90 group flex-1 min-h-[76px] flex flex-col justify-center">
        <p class="row-prompt-text text-slate-700 dark:text-slate-300 text-xs sm:text-sm leading-relaxed font-mono select-all pr-8 break-words whitespace-pre-wrap">${escapeHtml(selectedPrompt)}</p>
        <button type="button" onclick="copyRowPrompt(this)" title="${escapeHtml(t("prompt_copy_title"))}" class="absolute top-2.5 right-2.5 p-1.5 rounded-md hover:bg-slate-200 dark:hover:bg-slate-800 text-slate-400 hover:text-sky-600 dark:hover:text-sky-300 transition cursor-pointer">
          <svg class="w-4 h-4 copy-icon" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M8 7v8a2 2 0 002 2h6M8 7V5a2 2 0 012-2h4.586a1 1 0 01.707.293l4.414 4.414a1 1 0 01.293.707V15a2 2 0 01-2 2h-2M8 7H6a2 2 0 00-2 2v10a2 2 0 002 2h8a2 2 0 002-2v-2"></path></svg>
          <svg class="w-4 h-4 check-icon hidden text-emerald-500" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7"></path></svg>
        </button>
      </div>
    </div>

    <!-- Right Column: Answer Input & Duplicate (+) / Delete SVG Actions -->
    <div class="lg:col-span-7 flex flex-col justify-between min-h-0">
      <label class="text-sm font-semibold text-slate-700 dark:text-slate-300 flex items-center justify-between h-6">
        <span class="flex items-center gap-2">
          <span class="w-2 h-2 rounded-full bg-emerald-500"></span>
          <span class="row-output-label">${escapeHtml(t("output_label"))}</span>
        </span>
        <span class="row-output-tip text-xs font-normal text-slate-400">${escapeHtml(t("output_tip"))}</span>
      </label>
      
      <div class="flex flex-col sm:flex-row gap-2.5 items-stretch mt-1.5 flex-1 min-h-0">
        <div class="w-full flex-1 flex flex-col min-h-0">
          <textarea oninput="handleRowRawTextInput(this)" class="row-raw-text w-full h-full flex-1 min-h-[120px] bg-slate-50 dark:bg-slate-950 border border-slate-300 dark:border-slate-800 rounded-lg p-3.5 text-sm text-slate-900 dark:text-slate-100 font-mono placeholder:text-slate-400 dark:placeholder:text-slate-600 focus:outline-none focus:ring-2 focus:ring-sky-500/20 focus:border-sky-500 transition resize-none" placeholder="${escapeHtml(t("output_placeholder"))}">${escapeHtml(rawText)}</textarea>
        </div>
        
        <div class="flex sm:flex-col gap-1.5 shrink-0 self-end sm:self-start">
          <button type="button" onclick="duplicateRow(this)" title="${t("action_resample_tip")}" class="px-3 py-2.5 sm:p-2.5 rounded-lg bg-slate-100 hover:bg-slate-200 dark:bg-slate-950 dark:hover:bg-slate-800 text-sky-600 dark:text-sky-400 border border-slate-200 dark:border-slate-800 hover:border-sky-400 transition flex items-center gap-1.5 justify-center cursor-pointer shadow-2xs">
            <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 4v16m8-8H4"></path></svg>
            <span class="sm:hidden text-xs font-semibold">${t("action_resample")}</span>
          </button>
          <button type="button" onclick="deleteRow(this)" title="${t("action_delete_tip")}" class="px-3 py-2.5 sm:p-2.5 rounded-lg bg-slate-100 hover:bg-rose-50 dark:bg-slate-950 dark:hover:bg-rose-950/40 text-slate-500 hover:text-rose-600 dark:hover:text-rose-400 border border-slate-200 dark:border-slate-800 hover:border-rose-300 dark:hover:border-rose-800 transition flex items-center gap-1.5 justify-center cursor-pointer shadow-2xs">
            <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16"></path></svg>
            <span class="sm:hidden text-xs font-semibold">${t("action_delete")}</span>
          </button>
        </div>
      </div>
    </div>
  `;

  container.appendChild(row);
}

function onProbeChange(selectEl) {
  const row = selectEl.closest(".submission-row");
  if (!row) return;
  const probeId = selectEl.value;
  const item = PROBE_I18N[probeId];
  const promptEl = row.querySelector(".row-prompt-text");
  if (promptEl && item) {
    promptEl.textContent = currentLang === "en" ? item.en_prompt : item.zh_prompt;
  }
}

function copyRowPrompt(btnEl) {
  const row = btnEl.closest(".submission-row");
  if (!row) return;
  const promptEl = row.querySelector(".row-prompt-text");
  if (!promptEl) return;

  navigator.clipboard.writeText(promptEl.textContent).then(() => {
    const copyIcon = btnEl.querySelector(".copy-icon");
    const checkIcon = btnEl.querySelector(".check-icon");
    if (copyIcon && checkIcon) {
      copyIcon.classList.add("hidden");
      checkIcon.classList.remove("hidden");
      setTimeout(() => {
        copyIcon.classList.remove("hidden");
        checkIcon.classList.add("hidden");
      }, 1500);
    }
  });
}

function duplicateRow(btnEl) {
  const row = btnEl.closest(".submission-row");
  if (!row) return;
  const probeId = row.querySelector(".row-probe-select").value;
  addSubmissionRow(probeId, "");
}

function deleteRow(btnEl) {
  const row = btnEl.closest(".submission-row");
  if (!row) return;
  row.remove();
  const remaining = document.querySelectorAll(".submission-row");
  if (remaining.length === 0) {
    addSubmissionRow("arr_pseudo_cvc5", "");
  }
}

function resetSubmissions() {
  const container = document.getElementById("submissions-list");
  if (!container) return;
  container.innerHTML = "";
  addSubmissionRow("arr_pseudo_cvc5", "");
  const consentEl = document.getElementById("consent-checkbox");
  if (consentEl) {
    consentEl.checked = false;
    toggleClaimedModelInput();
  }
  const claimedInput = document.getElementById("claimed-model-input");
  if (claimedInput) claimedInput.value = "";
}

/**
 * Execute Statistical Evaluation
 */
async function executeEvaluation() {
  const rows = document.querySelectorAll(".submission-row");
  const submissions = [];
  const submittedRowIds = [];
  const submittedDomIndices = [];

  rows.forEach((r, domIdx) => {
    const pid = r.querySelector(".row-probe-select").value;
    const txt = r.querySelector(".row-raw-text").value.trim();
    if (txt) {
      submissions.push({ probe_id: pid, raw_text: txt });
      submittedRowIds.push(r.id);
      submittedDomIndices.push(domIdx);
    }
  });

  if (submissions.length === 0) {
    alert(t("alert_no_input"));
    return;
  }

  lastSubmittedRowIds = submittedRowIds;
  lastSubmittedDomIndices = submittedDomIndices;

  const lambdaSlider = document.getElementById("lambda-slider");
  const posLambda = lambdaSlider ? parseFloat(lambdaSlider.value) : 0.50;
  const consentEl = document.getElementById("consent-checkbox");
  const consent = consentEl ? consentEl.checked : false;

  let claimedModel = "";
  if (consent) {
    const claimedInput = document.getElementById("claimed-model-input");
    claimedModel = claimedInput ? claimedInput.value.trim() : "";
    if (!claimedModel) {
      alert(t("alert_claimed_model_required"));
      if (claimedInput) claimedInput.focus();
      return;
    }
  }

  const runBtn = document.getElementById("run-eval-btn");
  const spinner = document.getElementById("run-btn-spinner");
  runBtn.disabled = true;
  spinner.classList.remove("hidden");

  try {
    const res = await fetch("/api/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        submissions: submissions,
        consent_to_collect: consent,
        claimed_model: claimedModel || null,
        positional_lambda: posLambda
      })
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Evaluation failed");
    }

    const data = await res.json();
    renderEvaluationResults(data);

    if (data.saved_samples_count && data.saved_samples_count > 0) {
      const msg = t("toast_contribution_saved")
        .replace("{count}", data.saved_samples_count)
        .replace("{model}", data.claimed_model || claimedModel);
      showToast(msg, "success");
      loadInitialData();
    }
  } catch (err) {
    alert(`${t("alert_eval_err")}${err.message}`);
  } finally {
    runBtn.disabled = false;
    spinner.classList.add("hidden");
  }
}

/**
 * Render Open-World OOD Diagnostic Banner (H0 Fitness + H_pop Generic-LLM Specificity)
 */
function renderOodBanner(evalRes) {
  const container = document.getElementById("ood-warning-container");
  if (!container) return;

  const ood = evalRes.ood_assessment || null;
  const topFit =
    ood && typeof ood.top_vs_null_fitness === "number"
      ? ood.top_vs_null_fitness
      : (evalRes.top_fitness !== undefined ? evalRes.top_fitness : (evalRes.top_probability || 0));
  const popSpec =
    ood && typeof ood.pop_specificity === "number" ? ood.pop_specificity : null;
  const popGain =
    ood && typeof ood.top_vs_pop_ll_gain === "number" ? ood.top_vs_pop_ll_gain : null;

  const oodLevel =
    ood && ood.ood_level
      ? ood.ood_level
      : (topFit < 0.55 ? "ood_suspect" : "in_distribution");

  if (oodLevel !== "ood_suspect" && oodLevel !== "ambiguous") {
    container.classList.add("hidden");
    container.innerHTML = "";
    return;
  }

  const isSuspect = oodLevel === "ood_suspect";
  const boxCls = isSuspect
    ? "border-rose-500/40 bg-rose-500/10 dark:border-rose-400/30 dark:bg-rose-950/40"
    : "border-amber-500/40 bg-amber-500/10 dark:border-amber-400/30 dark:bg-amber-950/35";
  const iconCls = isSuspect
    ? "bg-rose-500/20 text-rose-600 dark:text-rose-400"
    : "bg-amber-500/20 text-amber-600 dark:text-amber-400";
  const titleCls = isSuspect
    ? "text-rose-900 dark:text-rose-200"
    : "text-amber-900 dark:text-amber-200";
  const bodyCls = isSuspect
    ? "text-rose-950/85 dark:text-rose-200/90"
    : "text-amber-950/85 dark:text-amber-200/90";
  const pillCls = isSuspect
    ? "bg-white/80 dark:bg-slate-950/70 border-rose-300 dark:border-rose-800/70 text-rose-800 dark:text-rose-200"
    : "bg-white/80 dark:bg-slate-950/70 border-amber-300 dark:border-amber-800/70 text-amber-800 dark:text-amber-200";

  const titleText = t(isSuspect ? "ood_title_suspect" : "ood_title_ambiguous");
  // Strictly respect currentLang so ZH strings never leak in EN mode
  const backendReason =
    ood && (currentLang === "en" ? ood.ood_reason_en : ood.ood_reason_zh);
  const reasonText =
    backendReason && String(backendReason).trim().length > 0
      ? String(backendReason)
      : t(isSuspect ? "ood_fallback_suspect" : "ood_fallback_ambiguous");

  const fitPctStr = `${(topFit * 100).toFixed(1)}%`;
  const specPctStr = popSpec !== null ? `${(popSpec * 100).toFixed(1)}%` : "—";
  const gainChipHtml =
    popGain !== null
      ? `<span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-xs font-mono ${pillCls}">
           <span>${escapeHtml(t("ood_metric_gain"))}:</span>
           <strong>${popGain >= 0 ? "+" : ""}${popGain.toFixed(2)} nats</strong>
         </span>`
      : "";

  container.classList.remove("hidden");
  container.innerHTML = `
    <div class="rounded-xl border ${boxCls} p-4 transition-all duration-200">
      <div class="flex items-start gap-3">
        <div class="p-1.5 rounded-lg ${iconCls} shrink-0 mt-0.5">
          <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"></path></svg>
        </div>
        <div class="flex-1 space-y-2">
          <h4 class="text-sm font-bold ${titleCls}">${escapeHtml(titleText)}</h4>
          <p class="text-xs sm:text-sm ${bodyCls} leading-relaxed font-sans">${escapeHtml(reasonText)}</p>
          <div class="flex flex-wrap items-center gap-2 pt-0.5">
            <span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-xs font-mono ${pillCls}">
              <span>${escapeHtml(t("ood_metric_fit"))}:</span>
              <strong>${escapeHtml(fitPctStr)}</strong>
            </span>
            <span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-xs font-mono ${pillCls}">
              <span>${escapeHtml(t("ood_metric_spec"))}:</span>
              <strong>${escapeHtml(specPctStr)}</strong>
            </span>
            ${gainChipHtml}
          </div>
        </div>
      </div>
    </div>
  `;
}

/**
 * Render Evaluation Results & Forest Plot
 */
function renderEvaluationResults(data) {
  cachedEvaluationData = data;
  const evalRes = data.evaluation;
  const clusterData = data.cluster_data;
  currentClusterData = clusterData;

  const legendContainer = document.getElementById("pca-legend-container");
  if (legendContainer) legendContainer.innerHTML = "";

  const resultsArea = document.getElementById("results-area");
  resultsArea.classList.remove("hidden");
  resultsArea.scrollIntoView({ behavior: "smooth", block: "start" });

  const statN1El = document.getElementById("stat-n1");
  if (statN1El) statN1El.innerText = evalRes.unique_probes_tested;
  const statN2El = document.getElementById("stat-n2");
  if (statN2El) statN2El.innerText = evalRes.sample_count;

  // Render Mismatch Warning Banner if invalid submissions detected
  const warnContainer = document.getElementById("mismatch-warning-container");
  if (warnContainer) {
    if (!mismatchClickBound) {
      mismatchClickBound = true;
      warnContainer.addEventListener("click", (e) => {
        const btn = e.target.closest(".btn-autofix-probe");
        if (!btn) return;
        const rowId = btn.getAttribute("data-row-id") || "";
        const subIdx = Number(btn.getAttribute("data-sub-idx"));
        const suggested = btn.getAttribute("data-suggested-probe") || "";
        if (suggested) {
          autoFixProbeAndReeval(rowId || subIdx, suggested);
        }
      });
    }

    if (evalRes.has_invalid_submissions && evalRes.validation_warnings && evalRes.validation_warnings.length > 0) {
      warnContainer.classList.remove("hidden");
      const warningCardsHtml = evalRes.validation_warnings.map(w => {
        const subIdx = w.submission_index !== undefined ? Number(w.submission_index) : 0;
        const trackedDomIdx = lastSubmittedDomIndices[subIdx] !== undefined ? lastSubmittedDomIndices[subIdx] : subIdx;
        const targetRowId = lastSubmittedRowIds[subIdx] || "";
        const displayRowNum = trackedDomIdx + 1;

        const curProbe = PROBE_I18N[w.probe_id]
          ? (currentLang === "en" ? PROBE_I18N[w.probe_id].en_title : PROBE_I18N[w.probe_id].zh_title)
          : String(w.probe_id || "");
        const sugProbe =
          w.suggested_probe_id && PROBE_I18N[w.suggested_probe_id]
            ? (currentLang === "en" ? PROBE_I18N[w.suggested_probe_id].en_title : PROBE_I18N[w.suggested_probe_id].zh_title)
            : (w.suggested_probe_id || "");

        const desc = w.suggested_probe_id
          ? t("warn_mismatch_desc")
              .replace("{row}", displayRowNum)
              .replace("{current}", curProbe)
              .replace("{suggested}", sugProbe)
          : t("warn_mismatch_desc_nosug")
              .replace("{row}", displayRowNum)
              .replace("{current}", curProbe);

        let fixBtnHtml = "";
        if (w.suggested_probe_id) {
          const btnLabel = t("btn_switch_reeval").replace("{suggested}", sugProbe);
          fixBtnHtml = `
            <button type="button" data-row-id="${escapeHtml(targetRowId)}" data-sub-idx="${subIdx}" data-suggested-probe="${escapeHtml(w.suggested_probe_id)}" class="btn-autofix-probe mt-2.5 inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-500 text-white font-bold text-xs shadow-xs transition cursor-pointer">
              <span>⚡</span>
              <span>${escapeHtml(btnLabel)}</span>
            </button>
          `;
        }

        return `
          <div class="rounded-xl border border-rose-500/40 bg-rose-500/10 dark:border-rose-400/30 dark:bg-rose-950/40 p-4 transition-all duration-200">
            <div class="flex items-start gap-3">
              <div class="p-1.5 rounded-lg bg-rose-500/20 text-rose-600 dark:text-rose-400 shrink-0 mt-0.5">
                <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"></path></svg>
              </div>
              <div class="flex-1 space-y-1.5">
                <h4 class="text-sm font-bold text-rose-900 dark:text-rose-200">${escapeHtml(t("warn_mismatch_title"))}</h4>
                <p class="text-xs sm:text-sm text-rose-950/85 dark:text-rose-200/90 leading-relaxed font-sans">${escapeHtml(desc)}</p>
                ${fixBtnHtml}
              </div>
            </div>
          </div>
        `;
      }).join("");

      warnContainer.innerHTML = warningCardsHtml;
    } else {
      warnContainer.classList.add("hidden");
      warnContainer.innerHTML = "";
    }
  }

  // Render Open-World OOD Diagnostic Banner
  renderOodBanner(evalRes);

  // Render Sample Size & Uncertainty Advisory Banner
  renderSampleAdvisory(evalRes);

  const displayScores = evalRes.independent_fitness || evalRes.posteriors;
  renderForestPlot(
    displayScores,
    evalRes.confidence_intervals_95 || evalRes.confidence_intervals,
    evalRes.log_likelihoods,
    evalRes.posteriors,
    evalRes.confidence_intervals_68 || {},
    evalRes.model_statistics || {},
    evalRes.summary_statistics || {}
  );
  renderClusterCanvas(clusterData);
  renderRobustAttribution(evalRes.robust_attribution);

  const tbody = document.getElementById("parsed-table-body");
  tbody.innerHTML = "";
  evalRes.parsed_submissions.forEach((rec, idx) => {
    const tr = document.createElement("tr");
    tr.className = "hover:bg-slate-50/50 dark:hover:bg-slate-800/30 transition-colors";

    const probeItem = PROBE_I18N[rec.probe_id];
    const probeTitle = probeItem ? (currentLang === "en" ? probeItem.en_title : probeItem.zh_title) : rec.probe_id;

    const tokenBadges = (rec.parsed_tokens || []).map(tok =>
      `<span class="px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-800 dark:text-slate-200 border border-slate-200 dark:border-slate-700 font-mono text-xs font-semibold">${escapeHtml(formatDisplayToken(tok))}</span>`
    ).join("");

    const isDup = rec.is_duplicate;
    const dupBadge = isDup
      ? `<span class="inline-flex items-center gap-1 text-amber-700 dark:text-amber-300 font-semibold font-mono text-xs ml-1.5 px-1.5 py-0.5 rounded bg-amber-500/15 border border-amber-500/30">⚠ ${escapeHtml(t("comp_duplicate"))}</span>`
      : "";

    tr.innerHTML = `
      <td class="p-2.5 whitespace-nowrap font-mono text-xs">
        <span class="font-bold text-slate-400 dark:text-slate-500 mr-1.5">#${idx + 1}</span>
        <span class="font-semibold text-slate-800 dark:text-slate-200" title="${escapeHtml(probeTitle)}">${escapeHtml(rec.probe_id)}</span>
      </td>
      <td class="p-2.5">
        <div class="flex flex-wrap gap-1 items-center max-w-full">
          ${tokenBadges}
        </div>
      </td>
      <td class="p-2.5 whitespace-nowrap text-center text-xs">
        <div class="inline-flex items-center gap-1.5 justify-center">
          ${rec.strictly_complied
            ? `<span class="inline-flex items-center gap-1 text-emerald-600 dark:text-emerald-400 font-semibold font-mono">✓ ${escapeHtml(t("comp_json"))}</span>`
            : (rec.is_valid
                ? `<span class="inline-flex items-center gap-1 text-amber-600 dark:text-amber-400 font-semibold font-mono">⚠ ${escapeHtml(t("comp_codeblock"))}</span>`
                : `<span class="inline-flex items-center gap-1 text-rose-600 dark:text-rose-400 font-semibold font-mono">✗ ${escapeHtml(t("comp_invalid"))}</span>`)}
          ${dupBadge}
        </div>
      </td>
    `;
    tbody.appendChild(tr);
  });
}

/**
 * Render Sample Size & Uncertainty Advisory Banner
 */
function renderSampleAdvisory(evalRes) {
  const container = document.getElementById("sample-size-advisory-container");
  if (!container) return;

  const advisory = evalRes.sample_advisory || {};
  const isLow = advisory.is_low_sample !== undefined ? advisory.is_low_sample : (evalRes.sample_count <= 8);
  const count = evalRes.sample_count || (evalRes.parsed_submissions ? evalRes.parsed_submissions.length : 1);

  container.classList.remove("hidden");
  container.className = "space-y-2";

  // 1. Sample Size & Convergence Tip
  let sampleTipHtml = "";
  if (isLow) {
    const tipText = t("advisory_short_tip");
    sampleTipHtml = `
      <div class="rounded-lg border border-amber-500/30 bg-amber-500/10 dark:border-amber-400/20 dark:bg-amber-950/30 px-3.5 py-2.5 flex items-center justify-between gap-3 text-xs sm:text-sm text-amber-800 dark:text-amber-300 font-sans transition-all duration-200">
        <div class="flex items-center gap-2">
          <svg class="w-4 h-4 text-amber-600 dark:text-amber-400 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"></path>
          </svg>
          <span class="font-medium">${escapeHtml(tipText)}</span>
        </div>
        <button type="button" onclick="switchToTab('tab-theory'); setTimeout(() => document.getElementById('section-ci-formula')?.scrollIntoView({behavior: 'smooth'}), 100);" class="text-slate-400 hover:text-amber-600 dark:hover:text-amber-400 transition cursor-pointer p-0.5 shrink-0" title="${escapeHtml(t('robust_view_theory'))}">
          <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M8.228 9c.549-1.165 2.03-2 3.772-2 2.21 0 4 1.343 4 3 0 1.4-1.278 2.575-3.006 2.907-.542.104-.994.54-.994 1.093m0 3h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"></path></svg>
        </button>
      </div>
    `;
  } else {
    const tipText = t("advisory_sufficient_tip").replace("{count}", count);
    sampleTipHtml = `
      <div class="rounded-lg border border-emerald-500/30 bg-emerald-500/10 dark:border-emerald-400/20 dark:bg-emerald-950/30 px-3.5 py-2.5 flex items-center justify-between gap-3 text-xs sm:text-sm text-emerald-800 dark:text-emerald-300 font-sans transition-all duration-200">
        <div class="flex items-center gap-2">
          <svg class="w-4 h-4 text-emerald-600 dark:text-emerald-400 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7"></path>
          </svg>
          <span class="font-medium">${escapeHtml(tipText)}</span>
        </div>
      </div>
    `;
  }

  // 2. Duplicate Data Detection & Advisory
  let dupTipHtml = "";
  let duplicateGroups = [];
  if (evalRes.duplicate_warnings && evalRes.duplicate_warnings.length > 0) {
    duplicateGroups = evalRes.duplicate_warnings.map(w => w.rows);
  } else {
    // Client-side fallback inspection
    const tokenMap = {};
    (evalRes.parsed_submissions || []).forEach((rec, idx) => {
      if (rec.is_valid && rec.parsed_tokens && rec.parsed_tokens.length > 0) {
        const key = `${rec.probe_id}::${rec.parsed_tokens.map(tok => String(tok).trim().toLowerCase()).join(",")}`;
        if (!tokenMap[key]) tokenMap[key] = [];
        tokenMap[key].push(idx + 1);
      }
    });
    Object.values(tokenMap).forEach(rows => {
      if (rows.length > 1) duplicateGroups.push(rows);
    });
  }

  if (duplicateGroups.length > 0) {
    let rowsStr = "";
    if (currentLang === "en") {
      const parts = duplicateGroups.map(g => "#" + g.join(", #"));
      rowsStr = ` (Probes ${parts.join("; ")})`;
    } else {
      const parts = duplicateGroups.map(g => "#" + g.join("、#"));
      rowsStr = `（如第 ${parts.join(" 题；第 ")} 题）`;
    }
    const dupText = t("advisory_duplicate_tip").replace("{rows}", rowsStr);

    dupTipHtml = `
      <div class="rounded-lg border border-amber-500/30 bg-amber-500/10 dark:border-amber-400/20 dark:bg-amber-950/30 px-3.5 py-2.5 flex items-center justify-between gap-3 text-xs sm:text-sm text-amber-800 dark:text-amber-300 font-sans transition-all duration-200">
        <div class="flex items-center gap-2">
          <svg class="w-4 h-4 text-amber-600 dark:text-amber-400 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"></path>
          </svg>
          <span class="font-medium">${escapeHtml(dupText)}</span>
        </div>
      </div>
    `;
  }

  container.innerHTML = `
    ${sampleTipHtml}
    ${dupTipHtml}
  `;
}

/**
 * Render Robust Calibrated Attribution Card (LOO-CV Log-Linear Pooling & Backward-Compat)
 */
function renderRobustAttribution(robust) {
  const container = document.getElementById("robust-attribution-container");
  if (!container) return;

  const hasProbeBreakdown = robust && Array.isArray(robust.probe_breakdown) && robust.probe_breakdown.length > 0;
  const hasModelBreakdown = robust && Array.isArray(robust.model_breakdown) && robust.model_breakdown.length > 0;
  const hasPosteriors = robust && robust.posteriors && Object.keys(robust.posteriors).length > 0;

  if (!robust || (!hasProbeBreakdown && !hasModelBreakdown && !hasPosteriors)) {
    container.classList.add("hidden");
    container.innerHTML = "";
    return;
  }

  container.classList.remove("hidden");

  // 1. Build Robust Top 5 Rows (Calibrated)
  let robustTop5List = [];
  if (hasModelBreakdown) {
    robustTop5List = robust.model_breakdown.slice(0, 5).map(mb => ({
      modelName: mb.model || mb.model_name || "",
      prob: mb.posterior !== undefined ? mb.posterior : (mb.probability !== undefined ? mb.probability : 0)
    }));
  } else if (hasPosteriors) {
    robustTop5List = Object.entries(robust.posteriors)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 5)
      .map(([modelName, prob]) => ({ modelName, prob }));
  }

  const robustTop5Rows = robustTop5List.map(({ modelName, prob }, idx) => {
    const isTop = idx === 0;
    const probPct = (Number(prob || 0) * 100).toFixed(1);
    const bgStyle = isTop
      ? "bg-emerald-500/10 border border-emerald-500/25 dark:bg-emerald-950/30 dark:border-emerald-800/50"
      : "hover:bg-slate-100/60 dark:hover:bg-slate-800/40 border border-transparent";
    const badgeStyle = isTop
      ? "bg-emerald-600 text-white font-bold"
      : "bg-slate-200 dark:bg-slate-800 text-slate-600 dark:text-slate-400 font-semibold";
    const scoreStyle = isTop
      ? "text-emerald-600 dark:text-emerald-400 font-bold"
      : "text-slate-700 dark:text-slate-300 font-medium";

    return `
      <div class="flex items-center justify-between px-3 py-2 rounded-lg transition-colors ${bgStyle}">
        <div class="flex items-center gap-2.5 min-w-0">
          <span class="w-5 h-5 rounded-full ${badgeStyle} text-xs font-mono flex items-center justify-center shrink-0">${idx + 1}</span>
          <span class="font-mono text-xs sm:text-sm font-bold text-slate-900 dark:text-white truncate" title="${escapeHtml(modelName)}">${escapeHtml(modelName)}</span>
        </div>
        <span class="font-mono text-xs sm:text-sm ${scoreStyle} shrink-0 ml-2">${probPct}%</span>
      </div>
    `;
  }).join("");

  // 2. Build Raw Top 5 Rows (Unweighted / Raw MLE)
  let rawEntries = [];
  if (robust.raw_posteriors && Object.keys(robust.raw_posteriors).length > 0) {
    rawEntries = Object.entries(robust.raw_posteriors);
  } else if (robust.raw_top_model) {
    rawEntries = [[robust.raw_top_model, robust.raw_top_probability || 0]];
  }
  rawEntries.sort((a, b) => b[1] - a[1]);
  const rawTop5 = rawEntries.slice(0, 5);

  const rawTop5Rows = rawTop5.map(([modelName, prob], idx) => {
    const isTop = idx === 0;
    const probPct = (Number(prob || 0) * 100).toFixed(1);
    const bgStyle = isTop
      ? "bg-sky-500/10 border border-sky-500/25 dark:bg-sky-950/30 dark:border-sky-800/50"
      : "hover:bg-slate-100/60 dark:hover:bg-slate-800/40 border border-transparent";
    const badgeStyle = isTop
      ? "bg-sky-600 text-white font-bold"
      : "bg-slate-200 dark:bg-slate-800 text-slate-600 dark:text-slate-400 font-semibold";
    const scoreStyle = isTop
      ? "text-sky-600 dark:text-sky-400 font-bold"
      : "text-slate-700 dark:text-slate-300 font-medium";

    return `
      <div class="flex items-center justify-between px-3 py-2 rounded-lg transition-colors ${bgStyle}">
        <div class="flex items-center gap-2.5 min-w-0">
          <span class="w-5 h-5 rounded-full ${badgeStyle} text-xs font-mono flex items-center justify-center shrink-0">${idx + 1}</span>
          <span class="font-mono text-xs sm:text-sm font-bold text-slate-800 dark:text-slate-200 truncate" title="${escapeHtml(modelName)}">${escapeHtml(modelName)}</span>
        </div>
        <span class="font-mono text-xs sm:text-sm ${scoreStyle} shrink-0 ml-2">${probPct}%</span>
      </div>
    `;
  }).join("");

  // 3. Build Multi-Model Ledger Table (each evaluated probe as a dedicated column)
  let multiModelHtml = "";
  if (hasModelBreakdown) {
    let evaluatedProbes = [];
    if (hasProbeBreakdown) {
      evaluatedProbes = robust.probe_breakdown.map((pb, idx) => ({
        index: idx + 1,
        probe_id: pb.probe_id
      }));
    } else {
      const sampleDeltas = robust.model_breakdown[0]?.probe_deltas || robust.model_breakdown[0]?.probe_contributions || [];
      evaluatedProbes = sampleDeltas.map((pd, idx) => ({
        index: idx + 1,
        probe_id: pd.probe_id
      }));
    }

    const probeHeadersHtml = evaluatedProbes.map(p => {
      return `<th class="p-2.5 text-center font-mono text-xs whitespace-nowrap min-w-[130px]">#${p.index} (${escapeHtml(p.probe_id)})</th>`;
    }).join("");

    const multiRows = robust.model_breakdown.map((mb, rowIndex) => {
      const rankNum = mb.rank !== undefined ? mb.rank : (rowIndex + 1);
      const isChamp = rankNum === 1;
      const deltaVal = mb.delta_ll !== undefined ? mb.delta_ll : (mb.delta_log_likelihood !== undefined ? mb.delta_log_likelihood : 0);
      const deltaText = isChamp
        ? `<span class="text-emerald-600 dark:text-emerald-400 font-bold font-mono">0.00</span>`
        : `<span class="text-rose-600 dark:text-rose-400 font-bold font-mono">${deltaVal <= 0 ? deltaVal.toFixed(2) : '+' + deltaVal.toFixed(2)}</span>`;

      const prob = mb.posterior !== undefined ? mb.posterior : (mb.probability !== undefined ? mb.probability : 0);
      const probText = (Number(prob || 0) * 100).toFixed(1) + "%";
      const modelName = mb.model || mb.model_name || "";

      const deltas = mb.probe_deltas || mb.probe_contributions || [];
      const probeCellsHtml = deltas.map((pd) => {
        if (isChamp) {
          return `<td class="p-2.5 text-center font-mono text-xs text-slate-400 dark:text-slate-500 whitespace-nowrap">0.00</td>`;
        }
        const pDelta = pd.delta !== undefined ? pd.delta : (pd.raw_delta_ll !== undefined ? pd.raw_delta_ll : 0);
        const pW = pd.w !== undefined ? pd.w : (pd.weight !== undefined ? pd.weight : (pd.pairwise_weight !== undefined ? pd.pairwise_weight : 1));
        const pWDelta = pd.weighted_delta !== undefined ? pd.weighted_delta : (pDelta * pW);
        const isPositive = pWDelta > 0;
        const sign = isPositive ? "+" : "";
        const valColor = isPositive
          ? "text-emerald-600 dark:text-emerald-400 font-bold"
          : "text-slate-700 dark:text-slate-300 font-medium";

        const cellTitle = `${pd.probe_id || ""}: Δ=${pDelta >= 0 ? '+' : ''}${Number(pDelta).toFixed(2)}, w=${Number(pW).toFixed(3)}`;
        return `
          <td class="p-2.5 text-center font-mono text-xs whitespace-nowrap" title="${escapeHtml(cellTitle)}">
            <span class="${valColor}">${sign}${Number(pWDelta).toFixed(2)}</span>
            <span class="text-[10px] text-slate-400 dark:text-slate-500 ml-1">(w=${Number(pW).toFixed(2)})</span>
          </td>
        `;
      }).join("");

      const rankClass = isChamp
        ? "font-mono text-xs font-bold text-emerald-600 dark:text-emerald-400"
        : "font-mono text-xs font-medium text-slate-500 dark:text-slate-400";

      return `
        <tr class="border-b border-slate-100 dark:border-slate-800/60 hover:bg-slate-50/50 dark:hover:bg-slate-800/30 transition-colors">
          <td class="p-2.5 text-center ${rankClass}">
            #${rankNum}
          </td>
          <td class="p-2.5 font-mono text-xs sm:text-sm font-bold text-slate-900 dark:text-white whitespace-nowrap">
            ${escapeHtml(modelName)}
          </td>
          <td class="p-2.5 text-center font-mono text-xs sm:text-sm font-semibold text-slate-700 dark:text-slate-300 whitespace-nowrap">
            ${probText}
          </td>
          <td class="p-2.5 text-center font-mono text-xs sm:text-sm whitespace-nowrap">
            ${deltaText}
          </td>
          ${probeCellsHtml}
        </tr>
      `;
    }).join("");

    multiModelHtml = `
      <!-- Full Multi-Model Calibrated Ledger -->
      <div class="space-y-2 pt-1">
        <div class="flex items-center justify-between">
          <h4 class="text-xs font-mono font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300">
            ${escapeHtml(t("robust_multi_title"))}
          </h4>
        </div>
        <div class="overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-800">
          <table class="w-full text-left text-xs sm:text-sm border-collapse whitespace-nowrap min-w-max">
            <thead>
              <tr class="bg-slate-100/70 dark:bg-slate-950 text-slate-600 dark:text-slate-400 border-b border-slate-200 dark:border-slate-800 text-xs font-mono uppercase tracking-wider">
                <th class="p-2.5 text-center w-14 min-w-[56px]">${escapeHtml(t("robust_th_seq"))}</th>
                <th class="p-2.5 min-w-[160px]">${escapeHtml(t("robust_th_model"))}</th>
                <th class="p-2.5 text-center min-w-[90px]">${escapeHtml(t("robust_th_prob"))}</th>
                <th class="p-2.5 text-center min-w-[120px]">${escapeHtml(t("robust_th_delta_ll"))}</th>
                ${probeHeadersHtml}
              </tr>
            </thead>
            <tbody class="divide-y divide-slate-100 dark:divide-slate-800/60">
              ${multiRows}
            </tbody>
          </table>
        </div>
      </div>
    `;
  }

  // 4. Build Top Competitor Head-to-Head Table Rows (when probe_breakdown is provided)
  let breakdownSectionHtml = "";
  if (hasProbeBreakdown) {
    const rowsHtml = robust.probe_breakdown.map((item, idx) => {
      const probeMeta = PROBE_I18N[item.probe_id];
      const probeTitle = probeMeta ? (currentLang === "en" ? probeMeta.en_title : probeMeta.zh_title) : item.probe_id;

      let tierBadge = "";
      if (item.stability_tier === "High") {
        tierBadge = `
          <span class="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-100 text-emerald-800 dark:bg-emerald-950/80 dark:text-emerald-300 border border-emerald-300 dark:border-emerald-800 whitespace-nowrap">
            <svg class="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2.5" d="M5 13l4 4L19 7"></path></svg>
            <span>${escapeHtml(t("robust_tier_high"))}</span>
          </span>
        `;
      } else if (item.stability_tier === "Moderate") {
        tierBadge = `
          <span class="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-sky-100 text-sky-800 dark:bg-sky-950/80 dark:text-sky-300 border border-sky-300 dark:border-sky-800 whitespace-nowrap">
            <span class="w-1.5 h-1.5 rounded-full bg-sky-500"></span>
            <span>${escapeHtml(t("robust_tier_mod"))}</span>
          </span>
        `;
      } else {
        tierBadge = `
          <span class="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-amber-100 text-amber-800 dark:bg-amber-950/80 dark:text-amber-300 border border-amber-300 dark:border-amber-800 whitespace-nowrap">
            <svg class="w-3 h-3 text-amber-600 dark:text-amber-400" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"></path></svg>
            <span>${escapeHtml(t("robust_tier_vol"))}</span>
          </span>
        `;
      }

      const weightVal = Number(item.effective_weight !== undefined ? item.effective_weight : (item.weight !== undefined ? item.weight : 1.0));
      const downsideVal = item.downside_tail_pct !== undefined ? item.downside_tail_pct : 0;
      const weightColor = item.is_volatile
        ? "text-amber-600 dark:text-amber-400 font-bold"
        : "text-slate-800 dark:text-slate-200 font-bold";
      const downsideColor = downsideVal > 30
        ? "text-rose-600 dark:text-rose-400 font-bold"
        : "text-slate-600 dark:text-slate-400";

      const favoredModel = item.favored_model || "-";
      const deltaVal = item.delta_ll !== undefined ? Math.abs(item.delta_ll).toFixed(2) : "0.00";
      const isTopFavored = (favoredModel === robust.top_model);
      const favoredClass = isTopFavored
        ? "text-emerald-700 dark:text-emerald-400 font-semibold"
        : "text-indigo-600 dark:text-indigo-400 font-semibold";

      return `
        <tr class="border-b border-slate-100 dark:border-slate-800/60 hover:bg-slate-50/50 dark:hover:bg-slate-800/30 transition-colors">
          <td class="p-2.5 text-center font-mono text-xs text-slate-400 dark:text-slate-500 font-bold whitespace-nowrap">
            #${idx + 1}
          </td>
          <td class="p-2.5 font-mono text-xs sm:text-sm whitespace-nowrap">
            <span class="font-bold text-slate-800 dark:text-slate-200" title="${escapeHtml(probeTitle)}">${escapeHtml(item.probe_id)}</span>
            <span class="text-xs text-slate-400 dark:text-slate-500 font-sans ml-1.5">(${escapeHtml(probeTitle)})</span>
          </td>
          <td class="p-2.5 text-center font-mono text-xs sm:text-sm ${favoredClass} whitespace-nowrap">
            <span>${escapeHtml(favoredModel)}</span>
            <span class="text-[11px] opacity-80 ml-1">(+${deltaVal})</span>
          </td>
          <td class="p-2.5 text-center font-mono text-xs sm:text-sm ${downsideColor} whitespace-nowrap">
            ${escapeHtml(downsideVal)}%
          </td>
          <td class="p-2.5 text-center font-mono text-xs sm:text-sm ${weightColor} whitespace-nowrap">
            ${weightVal.toFixed(3)}
          </td>
          <td class="p-2.5 text-center whitespace-nowrap">
            ${tierBadge}
          </td>
        </tr>
      `;
    }).join("");

    breakdownSectionHtml = `
      <!-- Top Competitor Breakdown Table -->
      <div class="space-y-2 pt-1">
        <h4 class="text-xs font-mono font-bold uppercase tracking-wider text-slate-600 dark:text-slate-400">
          ${escapeHtml(t("robust_breakdown_title"))}
        </h4>
        <div class="overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-800">
          <table class="w-full text-left text-xs sm:text-sm border-collapse whitespace-nowrap min-w-max">
            <thead>
              <tr class="bg-slate-100/70 dark:bg-slate-950 text-slate-600 dark:text-slate-400 border-b border-slate-200 dark:border-slate-800 text-xs font-mono uppercase tracking-wider">
                <th class="p-2.5 text-center w-12">${escapeHtml(t("robust_th_seq"))}</th>
                <th class="p-2.5">${escapeHtml(t("robust_th_probe_id"))}</th>
                <th class="p-2.5 text-center">${escapeHtml(t("robust_th_favored"))}</th>
                <th class="p-2.5 text-center">${escapeHtml(t("robust_th_downside"))}</th>
                <th class="p-2.5 text-center">${escapeHtml(t("robust_th_weight"))}</th>
                <th class="p-2.5 text-center">${escapeHtml(t("robust_th_tier"))}</th>
              </tr>
            </thead>
            <tbody>
              ${rowsHtml}
            </tbody>
          </table>
        </div>
      </div>
    `;
  }

  const statusBadgeHtml = robust.is_verdict_flipped
    ? `<span class="text-xs px-2.5 py-0.5 rounded-full font-sans font-semibold bg-amber-500/15 text-amber-700 dark:text-amber-300 border border-amber-500/30">${escapeHtml(t("robust_badge_flipped"))}</span>`
    : `<span class="text-xs px-2.5 py-0.5 rounded-full font-sans font-semibold bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30">${escapeHtml(t("robust_badge_confirmed"))}</span>`;

  const methodBadgeHtml = (robust.calibration_method === "loo_cv_log_linear_pooling" || robust.calibration_method === "log_linear_pooling")
    ? `<span class="hidden sm:inline-flex text-[11px] font-mono px-2 py-0.5 rounded bg-indigo-50 dark:bg-indigo-950/60 text-indigo-700 dark:text-indigo-300 border border-indigo-200 dark:border-indigo-800">${escapeHtml(t("robust_method_llp"))}</span>`
    : "";

  const explanationText = currentLang === "en" ? robust.explanation_en : robust.explanation_zh;
  const explanationHtml = explanationText
    ? `<p class="text-xs sm:text-sm text-slate-600 dark:text-slate-300 bg-slate-50 dark:bg-slate-950/70 border border-slate-200 dark:border-slate-800 rounded-lg px-3.5 py-2.5 leading-relaxed font-sans">${escapeHtml(explanationText)}</p>`
    : "";

  container.innerHTML = `
    <div class="bg-white dark:bg-slate-900/90 border border-slate-200 dark:border-slate-800 rounded-xl p-5 sm:p-6 space-y-5 shadow-xs transition-colors duration-200">
      <!-- Header row -->
      <div class="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 dark:border-slate-800/80 pb-3">
        <div class="flex items-center gap-2">
          <h3 class="text-base sm:text-lg font-bold text-slate-900 dark:text-white">
            ${escapeHtml(t("robust_title"))}
          </h3>
          <button type="button" onclick="window.switchToTab('tab-theory'); setTimeout(() => document.getElementById('section-robust-tournament')?.scrollIntoView({behavior: 'smooth'}), 100);" class="text-slate-400 hover:text-indigo-600 dark:hover:text-indigo-400 transition cursor-pointer p-0.5" title="${escapeHtml(t('robust_view_theory'))}">
            <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M8.228 9c.549-1.165 2.03-2 3.772-2 2.21 0 4 1.343 4 3 0 1.4-1.278 2.575-3.006 2.907-.542.104-.994.54-.994 1.093m0 3h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"></path></svg>
          </button>
        </div>
        <div class="flex items-center gap-2">
          ${methodBadgeHtml}
          ${statusBadgeHtml}
        </div>
      </div>

      ${explanationHtml}

      <!-- Comparison Columns: Robust Top 5 vs Raw Top 5 -->
      <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
        <!-- Robust Verdict Card (Top 5) -->
        <div class="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/50 dark:bg-slate-900/40 p-4 flex flex-col justify-between">
          <div class="space-y-2">
            <div class="flex items-start justify-between border-b border-slate-200/60 dark:border-slate-800/60 pb-2 gap-2">
              <div>
                <h4 class="text-xs font-mono font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300">
                  ${escapeHtml(t("robust_col_title"))}
                </h4>
                <p class="text-[11px] text-slate-500 dark:text-slate-400 font-sans mt-0.5">
                  ${escapeHtml(t("robust_col_sub"))}
                </p>
              </div>
              <span class="text-[11px] font-mono font-semibold px-2 py-0.5 rounded bg-emerald-100 dark:bg-emerald-950/80 text-emerald-800 dark:text-emerald-300 border border-emerald-200 dark:border-emerald-800 shrink-0">Top 5</span>
            </div>
            <div class="space-y-1.5 pt-1">
              ${robustTop5Rows}
            </div>
          </div>
        </div>

        <!-- Raw Verdict Card (Top 5) -->
        <div class="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/50 dark:bg-slate-900/40 p-4 flex flex-col justify-between">
          <div class="space-y-2">
            <div class="flex items-start justify-between border-b border-slate-200/60 dark:border-slate-800/60 pb-2 gap-2">
              <div>
                <h4 class="text-xs font-mono font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300">
                  ${escapeHtml(t("robust_raw_col_title"))}
                </h4>
                <p class="text-[11px] text-slate-500 dark:text-slate-400 font-sans mt-0.5">
                  ${escapeHtml(t("robust_raw_col_sub"))}
                </p>
              </div>
              <span class="text-[11px] font-mono font-semibold px-2 py-0.5 rounded bg-slate-200/60 dark:bg-slate-800 text-slate-600 dark:text-slate-400 shrink-0">Top 5</span>
            </div>
            <div class="space-y-1.5 pt-1">
              ${rawTop5Rows}
            </div>
          </div>
        </div>
      </div>

      <!-- Multi-Model Calibrated Ledger -->
      ${multiModelHtml}

      <!-- Top Competitor Breakdown Table -->
      ${breakdownSectionHtml}
    </div>
  `;
}

/**
 * Forest Plot Error Bar Rows (Academic Statistical Box Plot)
 * Dual-theme & bilingual adaptive
 */
function renderForestPlot(
  fitnessScores,
  confidenceIntervals,
  logLikelihoods,
  posteriors = {},
  ci68Map = {},
  modelStats = {},
  summaryStats = {}
) {
  const container = document.getElementById("forest-plot-container");
  if (!container) return;

  const modelColorMap = {};
  MODELS_DATA.forEach(m => { modelColorMap[m.name] = sanitizeColor(m.color); });

  const sortedEntries = Object.entries(fitnessScores).sort((a, b) => b[1] - a[1]);

  let html = `
    <!-- Forest Plot Axis Scale Header & Interval Legend -->
    <div class="px-4 py-2.5 grid grid-cols-12 gap-4 text-xs text-slate-500 dark:text-slate-400 font-mono border-b border-slate-200 dark:border-slate-800/80 items-center">
      <div class="col-span-12 sm:col-span-5 font-semibold flex items-center justify-between">
        <span>${escapeHtml(t("forest_col_model"))}</span>
        <div class="flex items-center gap-2.5 text-[11px] font-normal">
          <span class="inline-flex items-center gap-1.5 text-slate-600 dark:text-slate-300">
            <span class="w-3 h-2 rounded-xs bg-sky-500/40 border border-sky-500 inline-block"></span>
            <span>${escapeHtml(t("ci_legend_68"))}</span>
          </span>
          <span class="inline-flex items-center gap-1.5 text-slate-400">
            <span class="w-3 h-0.5 bg-slate-400 inline-block"></span>
            <span>${escapeHtml(t("ci_legend_95"))}</span>
          </span>
        </div>
      </div>
      <div class="col-span-12 sm:col-span-7 relative">
        <div class="flex justify-between w-full text-xs px-1">
          <span>0%</span>
          <span>25%</span>
          <span>50%</span>
          <span>75%</span>
          <span>100%</span>
        </div>
      </div>
    </div>
    <div class="space-y-3 pt-1.5">
  `;

  sortedEntries.forEach(([model, prob]) => {
    const color = sanitizeColor(modelColorMap[model], "#0284c7");
    const probPct = (prob * 100).toFixed(1);

    // 95% Confidence Interval (full outer bounds)
    const ci95 = confidenceIntervals[model] || [prob, prob];
    const ci95LowPct = Math.max(0, ci95[0] * 100);
    const ci95HighPct = Math.min(100, ci95[1] * 100);
    const ci95WidthPct = Math.max(0.6, ci95HighPct - ci95LowPct);

    // 68% Confidence Interval (core central probability mass)
    const ci68 = ci68Map[model] || [prob, prob];
    const ci68LowPct = Math.max(0, ci68[0] * 100);
    const ci68HighPct = Math.min(100, ci68[1] * 100);
    const ci68WidthPct = Math.max(0.8, ci68HighPct - ci68LowPct);

    const centerPct = Math.min(100, Math.max(0, prob * 100));
    const ll = logLikelihoods && logLikelihoods[model] !== undefined ? logLikelihoods[model].toFixed(2) : "-";
    const mStat = modelStats[model] || {};
    const seVal = mStat.standard_error !== undefined ? mStat.standard_error : "-";
    const deltaVal = mStat.delta_ll !== undefined ? (mStat.delta_ll > 0 ? `+${mStat.delta_ll}` : `${mStat.delta_ll}`) : "-";
    const refN = mStat.ref_samples || "-";

    const tooltipText = `${model}: ${t("forest_tooltip_fit")} ${probPct}% | 68% CI: [${ci68LowPct.toFixed(1)}%, ${ci68HighPct.toFixed(1)}%] | 95% CI: [${ci95LowPct.toFixed(1)}%, ${ci95HighPct.toFixed(1)}%] | ΔLL: ${deltaVal} | SE: ${seVal} | N_ref: ${refN}`;
    const safeModel = escapeHtml(model);
    const safeTooltip = escapeHtml(tooltipText);

    html += `
      <div class="bg-white dark:bg-slate-900/70 border border-slate-200 dark:border-slate-800/90 rounded-lg p-3.5 sm:p-4 grid grid-cols-12 gap-3 sm:gap-4 items-center hover:border-slate-300 dark:hover:border-slate-700 transition shadow-2xs">
        <!-- Model Info Column: Only display model name, point estimate, and 95% CI -->
        <div class="col-span-12 sm:col-span-5 flex items-center justify-between gap-2 min-w-0">
          <div class="flex items-center gap-2 min-w-0">
            <span class="w-3.5 h-3.5 rounded-full shrink-0 shadow-xs" style="background-color: ${color}"></span>
            <span class="font-bold text-slate-900 dark:text-white text-sm truncate" title="${safeModel}">${safeModel}</span>
          </div>
          <div class="flex items-center gap-2 font-mono shrink-0">
            <span class="text-sm font-bold text-sky-600 dark:text-sky-400">${probPct}%</span>
            <!-- Clean single 95% interval pill badge with hover explanation -->
            <span class="text-xs font-semibold text-slate-700 dark:text-slate-300 bg-slate-100 dark:bg-slate-950 px-2 py-0.5 rounded border border-slate-200 dark:border-slate-800 shadow-2xs cursor-help" title="${escapeHtml(t("ci_legend_95"))}: [${ci95LowPct.toFixed(1)}% ~ ${ci95HighPct.toFixed(1)}%] (${escapeHtml(t("ci_legend_68"))}: [${ci68LowPct.toFixed(1)}% ~ ${ci68HighPct.toFixed(1)}%])">
              [${ci95LowPct.toFixed(1)}% ~ ${ci95HighPct.toFixed(1)}%]
            </span>
          </div>
        </div>

        <!-- Statistical Error Bar Coordinate Strip (0% to 100%) -->
        <div class="col-span-12 sm:col-span-7">
          <div class="relative w-full h-9 bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-800/90 rounded-md flex items-center px-1 group cursor-default" title="${safeTooltip}">
            <!-- Vertical Grid Reference Lines at 0%, 25%, 50%, 75%, 100% -->
            <div class="absolute inset-0 flex justify-between pointer-events-none opacity-25">
              <div class="border-r border-slate-400 dark:border-slate-600 h-full w-0"></div>
              <div class="border-r border-slate-400 dark:border-slate-600 h-full w-0"></div>
              <div class="border-r border-slate-400 dark:border-slate-600 h-full w-0"></div>
              <div class="border-r border-slate-400 dark:border-slate-600 h-full w-0"></div>
              <div class="border-r border-slate-400 dark:border-slate-600 h-full w-0"></div>
            </div>

            <!-- 95% Confidence Interval Whisker Line (Thin Whisker) -->
            <div class="absolute h-1 rounded-full cursor-help hover:h-1.5 transition-all z-0" style="left: ${ci95LowPct}%; width: ${ci95WidthPct}%; background-color: ${color}; opacity: 0.7;" title="${escapeHtml(t("ci_legend_95"))}: [${ci95LowPct.toFixed(1)}% ~ ${ci95HighPct.toFixed(1)}%]"></div>

            <!-- Left Whisker End Cap -->
            <div class="absolute w-1 h-3.5 rounded-xs cursor-help hover:w-1.5 transition-all z-0" style="left: ${ci95LowPct}%; background-color: ${color}; top: 50%; transform: translateY(-50%); opacity: 0.85;" title="${escapeHtml(t("ci_legend_95"))}: [${ci95LowPct.toFixed(1)}% ~ ${ci95HighPct.toFixed(1)}%]"></div>

            <!-- Right Whisker End Cap -->
            <div class="absolute w-1 h-3.5 rounded-xs cursor-help hover:w-1.5 transition-all z-0" style="left: ${ci95HighPct}%; background-color: ${color}; top: 50%; transform: translateY(-50%); opacity: 0.85;" title="${escapeHtml(t("ci_legend_95"))}: [${ci95LowPct.toFixed(1)}% ~ ${ci95HighPct.toFixed(1)}%]"></div>

            <!-- 68% Core Confidence Interval Pill Band (Thick Band) -->
            <div class="absolute h-3.5 rounded-full cursor-help transition-all shadow-2xs hover:h-4.5 hover:opacity-60 z-10" style="left: ${ci68LowPct}%; width: ${ci68WidthPct}%; background-color: ${color}; opacity: 0.38; border: 1.5px solid ${color}90;" title="${escapeHtml(t("ci_legend_68"))}: [${ci68LowPct.toFixed(1)}% ~ ${ci68HighPct.toFixed(1)}%]"></div>

            <!-- Point Estimate Marker (Center Circle) -->
            <div class="absolute w-4 h-4 rounded-full border-2 border-white dark:border-slate-950 shadow-md z-20 cursor-help transition-transform hover:scale-135" style="left: ${centerPct}%; background-color: ${color}; top: 50%; transform: translate(-50%, -50%);" title="${escapeHtml(t("ci_point_tip"))}: ${probPct}% (LL: ${escapeHtml(ll)})"></div>
          </div>
        </div>
      </div>
    `;
  });

  html += `</div>`;

  // Render Collapsible Full Statistical Diagnostics Table
  if (Object.keys(modelStats).length > 0) {
    html += `
      <div class="pt-3">
        <button type="button" onclick="toggleStatDetails()" class="inline-flex items-center gap-1.5 text-xs font-mono font-semibold text-sky-600 hover:text-sky-500 dark:text-sky-400 dark:hover:text-sky-300 transition cursor-pointer select-none">
          <svg id="stat-details-arrow" class="w-3.5 h-3.5 transition-transform duration-200" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 9l-7 7-7-7"></path></svg>
          <span>${escapeHtml(t("stat_details_toggle"))}</span>
        </button>

        <div id="stat-details-panel" class="hidden mt-2.5 overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 shadow-2xs">
          <table class="w-full text-xs font-mono text-left divide-y divide-slate-200 dark:divide-slate-800">
            <thead class="bg-slate-50 dark:bg-slate-950 text-slate-600 dark:text-slate-400">
              <tr>
                <th class="p-2.5">${escapeHtml(t("th_stat_model"))}</th>
                <th class="p-2.5">${escapeHtml(t("th_stat_fitness"))}</th>
                <th class="p-2.5">${escapeHtml(t("th_stat_ci68"))}</th>
                <th class="p-2.5">${escapeHtml(t("th_stat_ci95"))}</th>
                <th class="p-2.5">${escapeHtml(t("th_stat_delta_ll"))}</th>
                <th class="p-2.5">${escapeHtml(t("th_stat_ll"))}</th>
                <th class="p-2.5">${escapeHtml(t("th_stat_se"))}</th>
                <th class="p-2.5">${escapeHtml(t("th_stat_nref"))}</th>
              </tr>
            </thead>
            <tbody class="divide-y divide-slate-100 dark:divide-slate-800/60 text-slate-700 dark:text-slate-300">
    `;

    sortedEntries.forEach(([model, prob]) => {
      const color = sanitizeColor(modelColorMap[model], "#0284c7");
      const probPct = (prob * 100).toFixed(1);
      const ci95 = confidenceIntervals[model] || [prob, prob];
      const ci68 = ci68Map[model] || [prob, prob];
      const mStat = modelStats[model] || {};
      const deltaVal = mStat.delta_ll !== undefined ? (mStat.delta_ll > 0 ? `+${mStat.delta_ll}` : `${mStat.delta_ll}`) : "-";
      const llVal = mStat.log_likelihood !== undefined ? mStat.log_likelihood : "-";
      const seVal = mStat.standard_error !== undefined ? mStat.standard_error : "-";
      const refN = mStat.ref_samples !== undefined ? mStat.ref_samples : "-";

      html += `
        <tr class="hover:bg-slate-50/70 dark:hover:bg-slate-800/30 transition">
          <td class="p-2.5 font-bold flex items-center gap-1.5">
            <span class="w-2.5 h-2.5 rounded-full shrink-0" style="background:${color}"></span>
            <span class="truncate">${escapeHtml(model)}</span>
          </td>
          <td class="p-2.5 font-bold text-sky-600 dark:text-sky-400">${probPct}%</td>
          <td class="p-2.5 text-slate-800 dark:text-slate-200 font-semibold">[${(ci68[0] * 100).toFixed(1)}% ~ ${(ci68[1] * 100).toFixed(1)}%]</td>
          <td class="p-2.5 text-slate-500">[${(ci95[0] * 100).toFixed(1)}% ~ ${(ci95[1] * 100).toFixed(1)}%]</td>
          <td class="p-2.5 ${mStat.delta_ll > 0 ? 'text-emerald-600 dark:text-emerald-400 font-bold' : 'text-slate-400'}">${escapeHtml(deltaVal)}</td>
          <td class="p-2.5 text-slate-500">${escapeHtml(llVal)}</td>
          <td class="p-2.5 text-slate-600 dark:text-slate-400">${escapeHtml(seVal)}</td>
          <td class="p-2.5 text-slate-600 dark:text-slate-400">${escapeHtml(refN)}</td>
        </tr>
      `;
    });

    html += `
            </tbody>
          </table>
        </div>
      </div>
    `;
  }

  container.innerHTML = html;
}

function toggleStatDetails() {
  const panel = document.getElementById("stat-details-panel");
  const arrow = document.getElementById("stat-details-arrow");
  if (!panel) return;
  panel.classList.toggle("hidden");
  if (arrow) {
    arrow.classList.toggle("rotate-180");
  }
}

/**
 * Draw True Five-Pointed Star on Canvas
 */
function drawStar(ctx, cx, cy, spikes = 5, outerRadius = 9.5, innerRadius = 4.8, fillStyle = "#f59e0b", strokeStyle = "#ffffff", lineWidth = 2.0) {
  let rot = (Math.PI / 2) * 3;
  let x = cx;
  let y = cy;
  const step = Math.PI / spikes;

  ctx.beginPath();
  ctx.moveTo(cx, cy - outerRadius);
  for (let i = 0; i < spikes; i++) {
    x = cx + Math.cos(rot) * outerRadius;
    y = cy + Math.sin(rot) * outerRadius;
    ctx.lineTo(x, y);
    rot += step;

    x = cx + Math.cos(rot) * innerRadius;
    y = cy + Math.sin(rot) * innerRadius;
    ctx.lineTo(x, y);
    rot += step;
  }
  ctx.lineTo(cx, cy - outerRadius);
  ctx.closePath();

  if (fillStyle) {
    ctx.fillStyle = fillStyle;
    ctx.fill();
  }
  if (strokeStyle) {
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = lineWidth;
    ctx.stroke();
  }
}

// 2D PCA Interactive Highlight State
let pcaHighlightedModel = null;
let pcaLockedModel = null;
let pcaInteractiveElements = [];
let pcaListenersSetup = false;

/**
 * 2D PCA Cluster Canvas with Adaptive Scaling, Confidence Regions, Interactive Legend & Highlights
 */
function renderClusterCanvas(clusterData, overrideHighlight = undefined) {
  if (!clusterData || !clusterData.clusters) return;
  const canvas = document.getElementById("cluster-canvas");
  if (!canvas) return;

  const isDark = document.documentElement.classList.contains("dark");
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;

  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  const w = rect.width;
  const h = rect.height;

  // Active highlighted model (null if all active)
  const activeModel = overrideHighlight !== undefined ? overrideHighlight : (pcaHighlightedModel || pcaLockedModel);

  // Update PCA badge with total explained variance if provided
  const pcaBadgeEl = document.getElementById("pca-variance-badge");
  const evr = Array.isArray(clusterData.explained_variance_ratio) && clusterData.explained_variance_ratio.length >= 2
    ? clusterData.explained_variance_ratio
    : null;
  if (pcaBadgeEl) {
    if (evr) {
      const totalVar = (Number(evr[0]) + Number(evr[1])).toFixed(1);
      pcaBadgeEl.textContent = `2D PCA · ${totalVar}%`;
    } else {
      pcaBadgeEl.textContent = "2D PCA";
    }
  }

  // Handle clusterData.user_point === null cleanly after an evaluation
  const pcaNoticeEl = document.getElementById("pca-user-point-notice");
  if (pcaNoticeEl) {
    if (cachedEvaluationData !== null && !clusterData.user_point) {
      const serverNotice = clusterData.user_point_notice && clusterData.user_point_notice[currentLang];
      pcaNoticeEl.textContent = serverNotice || t("pca_null_user_notice");
      pcaNoticeEl.classList.remove("hidden");
    } else {
      pcaNoticeEl.classList.add("hidden");
      pcaNoticeEl.textContent = "";
    }
  }

  // Background
  ctx.fillStyle = isDark ? "#090d16" : "#f8fafc";
  ctx.fillRect(0, 0, w, h);

  // Subtle coordinate grid
  ctx.strokeStyle = isDark ? "rgba(30, 41, 59, 0.6)" : "rgba(226, 232, 240, 0.9)";
  ctx.lineWidth = 1;
  for (let x = 0; x < w; x += 40) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
  }
  for (let y = 0; y < h; y += 40) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  // 1. True Adaptive Bounding Box
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  clusterData.clusters.forEach(c => {
    (c.points || []).forEach(p => {
      minX = Math.min(minX, p[0]);
      maxX = Math.max(maxX, p[0]);
      minY = Math.min(minY, p[1]);
      maxY = Math.max(maxY, p[1]);
    });
    if (c.center) {
      minX = Math.min(minX, c.center[0]);
      maxX = Math.max(maxX, c.center[0]);
      minY = Math.min(minY, c.center[1]);
      maxY = Math.max(maxY, c.center[1]);
    }
  });

  if (clusterData.user_point) {
    minX = Math.min(minX, clusterData.user_point[0]);
    maxX = Math.max(maxX, clusterData.user_point[0]);
    minY = Math.min(minY, clusterData.user_point[1]);
    maxY = Math.max(maxY, clusterData.user_point[1]);
  }

  if (!isFinite(minX) || !isFinite(maxX) || minX === maxX) {
    minX = -0.5; maxX = 0.5; minY = -0.5; maxY = 0.5;
  }

  // Generous padding so ellipses and axis labels never clip
  const spanX = Math.max(maxX - minX, 0.1);
  const spanY = Math.max(maxY - minY, 0.1);
  const padX = spanX * 0.28;
  const padY = spanY * 0.28;
  minX -= padX; maxX += padX;
  minY -= padY; maxY += padY;

  const marginLeft = 38;
  const marginRight = 24;
  const marginTop = 22;
  const marginBottom = 34;
  const plotW = Math.max(40, w - marginLeft - marginRight);
  const plotH = Math.max(40, h - marginTop - marginBottom);

  function toScreen(x, y) {
    const sx = ((x - minX) / (maxX - minX)) * plotW + marginLeft;
    const sy = h - marginBottom - (((y - minY) / (maxY - minY)) * plotH);
    return [sx, sy];
  }

  const scaleX = plotW / (maxX - minX);
  const scaleY = plotH / (maxY - minY);

  // Helper: compute 95% confidence ellipse directly in SCREEN PIXEL coordinates
  // via exact covariance transform C_px = S * C_data * S (S = diag(scaleX, scaleY))
  // BEFORE eigen-decomposition, eliminating anisotropic aspect/rotation distortion.
  function computeScreenConfidenceEllipse(points) {
    if (!points || points.length < 3) return null;
    const n = points.length;
    let mx = 0, my = 0;
    for (const p of points) { mx += p[0]; my += p[1]; }
    mx /= n; my /= n;

    let sxx = 0, syy = 0, sxy = 0;
    for (const p of points) {
      const dx = p[0] - mx;
      const dy = p[1] - my;
      sxx += dx * dx;
      syy += dy * dy;
      sxy += dx * dy;
    }
    sxx /= n; syy /= n; sxy /= n;

    // Transform 2x2 data covariance to pixel space: C_px = S * C_data * S
    const pxx = scaleX * scaleX * sxx;
    const pyy = scaleY * scaleY * syy;
    const pxy = scaleX * scaleY * sxy;

    const trace = pxx + pyy;
    const det = pxx * pyy - pxy * pxy;
    const disc = Math.sqrt(Math.max(0, (trace * trace) / 4 - det));
    const l1 = Math.max(1e-6, trace / 2 + disc);
    const l2 = Math.max(1e-6, trace / 2 - disc);
    const angle = 0.5 * Math.atan2(2 * pxy, pxx - pyy);

    const chi95Scale = 2.4477; // sqrt(chi2_{2, 0.95} = 5.9915)
    return {
      mx, my,
      rxPx: Math.max(2, Math.sqrt(l1) * chi95Scale),
      ryPx: Math.max(2, Math.sqrt(l2) * chi95Scale),
      angle: angle
    };
  }

  // Draw crisp PC1 / PC2 axes and explained variance labels
  const pc1Label = evr ? `PC1 (${Number(evr[0]).toFixed(1)}%)` : "PC1";
  const pc2Label = evr ? `PC2 (${Number(evr[1]).toFixed(1)}%)` : "PC2";
  ctx.save();
  ctx.strokeStyle = isDark ? "rgba(100, 116, 139, 0.45)" : "rgba(148, 163, 184, 0.65)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(marginLeft, marginTop);
  ctx.lineTo(marginLeft, h - marginBottom);
  ctx.lineTo(w - marginRight, h - marginBottom);
  ctx.stroke();

  ctx.font = "600 11px JetBrains Mono, Menlo, monospace";
  ctx.fillStyle = isDark ? "#94a3b8" : "#475569";
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(pc1Label, marginLeft + plotW / 2, h - 8);

  ctx.translate(14, marginTop + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(pc2Label, 0, 0);
  ctx.restore();

  pcaInteractiveElements = [];

  // 2. Pass 1: Draw Confidence Region (95% screen-space ellipse)
  clusterData.clusters.forEach(c => {
    const isSelected = activeModel === c.model_name;
    const isMuted = activeModel !== null && !isSelected;
    const baseColor = sanitizeColor(c.color, "#0284c7");

    const ell = computeScreenConfidenceEllipse(c.points);
    if (ell) {
      const [csx, csy] = toScreen(ell.mx, ell.my);
      const sRx = ell.rxPx;
      const sRy = ell.ryPx;

      ctx.save();
      ctx.translate(csx, csy);
      ctx.rotate(-ell.angle);

      if (isMuted) {
        ctx.fillStyle = isDark ? "rgba(100, 116, 139, 0.04)" : "rgba(203, 213, 225, 0.15)";
        ctx.beginPath();
        ctx.ellipse(0, 0, sRx, sRy, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = isDark ? "rgba(71, 85, 105, 0.15)" : "rgba(203, 213, 225, 0.35)";
        ctx.lineWidth = 1.0;
        ctx.setLineDash([3, 4]);
        ctx.stroke();
      } else if (isSelected) {
        ctx.fillStyle = baseColor + "38"; // ~22% opacity
        ctx.beginPath();
        ctx.ellipse(0, 0, sRx, sRy, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = baseColor;
        ctx.lineWidth = 2.0;
        ctx.setLineDash([]);
        ctx.stroke();
      } else {
        // Normal all-active state
        ctx.fillStyle = baseColor + "18"; // ~10% opacity
        ctx.beginPath();
        ctx.ellipse(0, 0, sRx, sRy, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = baseColor + "66"; // ~40% opacity
        ctx.lineWidth = 1.2;
        ctx.setLineDash([4, 4]);
        ctx.stroke();
      }

      ctx.restore();
    }
  });

  // 3. Pass 2: Draw Individual Scatter Points (点)
  clusterData.clusters.forEach(c => {
    const isSelected = activeModel === c.model_name;
    const isMuted = activeModel !== null && !isSelected;
    const baseColor = c.color || "#0284c7";

    if (isMuted) {
      ctx.fillStyle = isDark ? "rgba(100, 116, 139, 0.25)" : "rgba(203, 213, 225, 0.5)";
      c.points.forEach(p => {
        const [sx, sy] = toScreen(p[0], p[1]);
        ctx.beginPath();
        ctx.arc(sx, sy, 1.5, 0, Math.PI * 2);
        ctx.fill();
      });
    } else if (isSelected) {
      ctx.fillStyle = baseColor + "ff";
      c.points.forEach(p => {
        const [sx, sy] = toScreen(p[0], p[1]);
        ctx.beginPath();
        ctx.arc(sx, sy, 2.5, 0, Math.PI * 2);
        ctx.fill();
      });
    } else {
      ctx.fillStyle = baseColor + "aa";
      c.points.forEach(p => {
        const [sx, sy] = toScreen(p[0], p[1]);
        ctx.beginPath();
        ctx.arc(sx, sy, 2.0, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    // Centroid Anchor Point
    const [cx, cy] = toScreen(c.center[0], c.center[1]);
    pcaInteractiveElements.push({
      type: "model",
      name: c.model_name,
      color: baseColor,
      sx: cx,
      sy: cy,
      x: c.center[0],
      y: c.center[1],
      points_len: c.sample_count || (c.points || []).length
    });

    if (isMuted) {
      ctx.beginPath();
      ctx.arc(cx, cy, 3.0, 0, Math.PI * 2);
      ctx.fillStyle = isDark ? "rgba(71, 85, 105, 0.4)" : "rgba(203, 213, 225, 0.7)";
      ctx.fill();
    } else if (isSelected) {
      ctx.beginPath();
      ctx.arc(cx, cy, 6.0, 0, Math.PI * 2);
      ctx.fillStyle = baseColor;
      ctx.fill();
      ctx.strokeStyle = isDark ? "#ffffff" : "#0f172a";
      ctx.lineWidth = 2.0;
      ctx.stroke();

      // Show floating label badge ONLY for highlighted/selected model to keep canvas clean!
      ctx.font = "bold 12px Inter, sans-serif";
      const textWidth = ctx.measureText(c.model_name).width;
      const offsetX = cx > w * 0.5 ? 12 : -textWidth - 16;
      const offsetY = cy > h * 0.5 ? 16 : -10;
      const labelX = cx + offsetX;
      const labelY = cy + offsetY;

      ctx.fillStyle = isDark ? "rgba(15, 23, 42, 0.92)" : "rgba(255, 255, 255, 0.96)";
      ctx.fillRect(labelX - 4, labelY - 13, textWidth + 8, 18);
      ctx.strokeStyle = baseColor;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(labelX - 4, labelY - 13, textWidth + 8, 18);

      ctx.fillStyle = isDark ? "#f8fafc" : "#0f172a";
      ctx.fillText(c.model_name, labelX, labelY);
    } else {
      ctx.beginPath();
      ctx.arc(cx, cy, 4.2, 0, Math.PI * 2);
      ctx.fillStyle = baseColor;
      ctx.fill();
      ctx.strokeStyle = isDark ? "#ffffff" : "#0f172a";
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }
  });

  // 4. Pass 3: Draw User Test Sample Point (★ True Star on the TOPMOST layer)
  if (clusterData.user_point) {
    const [ux, uy] = toScreen(clusterData.user_point[0], clusterData.user_point[1]);
    pcaInteractiveElements.push({
      type: "user",
      name: t("pca_user_point"),
      color: "#f59e0b",
      sx: ux,
      sy: uy,
      x: clusterData.user_point[0],
      y: clusterData.user_point[1]
    });

    // Outer gentle glowing pulse aura ring
    ctx.fillStyle = "rgba(245, 158, 11, 0.22)";
    ctx.beginPath();
    ctx.arc(ux, uy, 16, 0, Math.PI * 2);
    ctx.fill();

    // Central crisp golden 5-pointed STAR
    drawStar(
      ctx,
      ux,
      uy,
      5,
      9.5,   // outer radius
      4.5,   // inner radius
      "#f59e0b",
      isDark ? "#ffffff" : "#0f172a",
      2.0
    );

    // Callout pill tag (ALWAYS on top)
    ctx.font = "bold 12px Inter, sans-serif";
    const userText = t("pca_user_point");
    const uWidth = ctx.measureText(userText).width;
    const uX = Math.max(10, Math.min(w - uWidth - 22, ux - uWidth / 2));
    const uY = uy > 42 ? uy - 18 : uy + 28;

    ctx.fillStyle = isDark ? "rgba(15, 23, 42, 0.95)" : "rgba(255, 255, 255, 0.98)";
    ctx.fillRect(uX - 6, uY - 13, uWidth + 12, 18);
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1.8;
    ctx.strokeRect(uX - 6, uY - 13, uWidth + 12, 18);

    ctx.fillStyle = isDark ? "#fbbf24" : "#b45309";
    ctx.fillText(userText, uX, uY);
  }

  // 5. Update Interactive Legend Bar
  renderClusterLegend(clusterData, activeModel);

  // 6. Setup Mouse Listeners (Once)
  setupPcaCanvasListeners(canvas, clusterData);
}

/**
 * Render Interactive Legend Chips above PCA Canvas
 */
function renderClusterLegend(clusterData, activeModel) {
  const container = document.getElementById("pca-legend-container");
  if (!container) return;

  const isAllActive = activeModel === null;

  // Build chips if not already built
  if (container.children.length === 0) {
    let html = `
      <button type="button" class="pca-legend-chip px-2.5 py-1 rounded-md text-xs font-mono font-bold transition flex items-center gap-1.5 cursor-pointer border shadow-2xs" data-model="__ALL__">
        <span class="w-2 h-2 rounded-full chip-dot"></span>
        <span>${escapeHtml(t("pca_legend_all"))}</span>
      </button>
    `;

    clusterData.clusters.forEach(c => {
      const color = sanitizeColor(c.color, "#0284c7");
      const safeName = escapeHtml(c.model_name);
      html += `
        <button type="button" class="pca-legend-chip px-2.5 py-1 rounded-md text-xs font-mono font-medium transition flex items-center gap-1.5 cursor-pointer border shadow-2xs" data-model="${safeName}" data-color="${color}">
          <span class="w-2.5 h-2.5 rounded-full shrink-0 shadow-2xs" style="background-color: ${color};"></span>
          <span class="truncate max-w-[130px]">${safeName}</span>
        </button>
      `;
    });

    if (clusterData.user_point) {
      html += `
        <button type="button" class="pca-legend-chip px-2.5 py-1 rounded-md text-xs font-mono font-bold transition flex items-center gap-1.5 cursor-pointer border border-amber-500/60 bg-amber-50 dark:bg-amber-950/40 text-amber-600 dark:text-amber-400" data-model="__USER__">
          <span>${escapeHtml(t("pca_user_point"))}</span>
        </button>
      `;
    }

    container.innerHTML = html;

    container.querySelectorAll(".pca-legend-chip").forEach(chip => {
      const mName = chip.getAttribute("data-model");

      chip.addEventListener("mouseenter", () => {
        if (mName === "__ALL__") {
          renderClusterCanvas(clusterData, null);
        } else {
          renderClusterCanvas(clusterData, mName);
        }
      });

      chip.addEventListener("mouseleave", () => {
        renderClusterCanvas(clusterData, pcaLockedModel);
      });

      chip.addEventListener("click", () => {
        if (mName === "__ALL__") {
          pcaLockedModel = null;
        } else {
          pcaLockedModel = (pcaLockedModel === mName ? null : mName);
        }
        renderClusterCanvas(clusterData, pcaLockedModel);
      });
    });
  }

  // Update styles of existing chips based on activeModel
  container.querySelectorAll(".pca-legend-chip").forEach(chip => {
    const mName = chip.getAttribute("data-model");
    const color = chip.getAttribute("data-color") || "#0284c7";

    if (mName === "__ALL__") {
      const dot = chip.querySelector(".chip-dot");
      if (isAllActive) {
        chip.className = "pca-legend-chip px-2.5 py-1 rounded-md text-xs font-mono font-bold transition flex items-center gap-1.5 cursor-pointer border bg-slate-800 text-white dark:bg-white dark:text-slate-900 border-transparent shadow-xs";
        if (dot) dot.className = "w-2 h-2 rounded-full chip-dot bg-sky-400";
      } else {
        chip.className = "pca-legend-chip px-2.5 py-1 rounded-md text-xs font-mono font-medium transition flex items-center gap-1.5 cursor-pointer border bg-slate-100 text-slate-600 dark:bg-slate-800/80 dark:text-slate-400 border-slate-200 dark:border-slate-700/80 hover:bg-slate-200 dark:hover:bg-slate-700 shadow-2xs";
        if (dot) dot.className = "w-2 h-2 rounded-full chip-dot bg-slate-400";
      }
    } else if (mName === "__USER__") {
      const isUserSelected = activeModel === "__USER__";
      if (isUserSelected) {
        chip.className = "pca-legend-chip px-2.5 py-1 rounded-md text-xs font-mono font-bold transition flex items-center gap-1.5 cursor-pointer border border-amber-500 ring-2 ring-amber-500/30 bg-amber-100 dark:bg-amber-950/60 text-amber-700 dark:text-amber-300 shadow-xs";
      } else {
        chip.className = "pca-legend-chip px-2.5 py-1 rounded-md text-xs font-mono font-bold transition flex items-center gap-1.5 cursor-pointer border border-amber-500/60 bg-amber-50 dark:bg-amber-950/40 text-amber-600 dark:text-amber-400";
      }
    } else {
      const isSelected = activeModel === mName;
      const isMuted = activeModel !== null && !isSelected;

      if (isSelected) {
        chip.className = "pca-legend-chip px-2.5 py-1 rounded-md text-xs font-mono font-bold transition flex items-center gap-1.5 cursor-pointer border border-sky-500 shadow-xs ring-2 ring-sky-500/20";
        chip.style.backgroundColor = `${color}1a`;
        chip.style.borderColor = color;
        chip.style.color = color;
      } else if (isMuted) {
        chip.className = "pca-legend-chip px-2.5 py-1 rounded-md text-xs font-mono font-medium transition flex items-center gap-1.5 cursor-pointer border opacity-35 hover:opacity-100 border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-900 text-slate-500 shadow-2xs";
        chip.style.backgroundColor = "";
        chip.style.borderColor = "";
        chip.style.color = "";
      } else {
        chip.className = "pca-legend-chip px-2.5 py-1 rounded-md text-xs font-mono font-medium transition flex items-center gap-1.5 cursor-pointer border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-700 shadow-2xs";
        chip.style.backgroundColor = "";
        chip.style.borderColor = "";
        chip.style.color = "";
      }
    }
  });
}

/**
 * Setup Mouse Hover / Crosshair Listeners on PCA Canvas
 */
function setupPcaCanvasListeners(canvas, clusterData) {
  if (pcaListenersSetup) return;
  pcaListenersSetup = true;

  const tooltip = document.getElementById("pca-tooltip");

  canvas.addEventListener("mousemove", (e) => {
    if (!currentClusterData) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    let nearest = null;
    let minDist = 26;

    for (const el of pcaInteractiveElements) {
      const dist = Math.hypot(el.sx - mx, el.sy - my);
      if (dist < minDist) {
        minDist = dist;
        nearest = el;
      }
    }

    if (nearest) {
      if (tooltip) {
        tooltip.classList.remove("hidden");
        const tipX = Math.min(rect.width - 160, Math.max(10, mx + 14));
        const tipY = my > 50 ? my - 45 : my + 18;
        tooltip.style.left = `${tipX}px`;
        tooltip.style.top = `${tipY}px`;

        if (nearest.type === "user") {
          tooltip.className = "absolute pointer-events-none px-3 py-1.5 rounded-lg text-xs font-mono shadow-xl border z-30 transition-all duration-75 bg-amber-50 dark:bg-slate-900 border-amber-500 text-amber-700 dark:text-amber-400";
          tooltip.innerHTML = `<span class="font-bold">${escapeHtml(t("pca_user_point"))}</span><div class="text-[11px] text-slate-500 dark:text-slate-400">${escapeHtml(t("pca_coord_label"))}(${nearest.x.toFixed(3)}, ${nearest.y.toFixed(3)})</div>`;
        } else {
          tooltip.className = "absolute pointer-events-none px-3 py-1.5 rounded-lg text-xs font-mono shadow-xl border z-30 transition-all duration-75 bg-white dark:bg-slate-900 border-slate-300 dark:border-slate-700 text-slate-800 dark:text-slate-200";
          tooltip.innerHTML = `
            <div class="flex items-center gap-1.5 font-bold">
              <span class="w-2.5 h-2.5 rounded-full" style="background:${sanitizeColor(nearest.color)}"></span>
              <span>${escapeHtml(nearest.name)}</span>
            </div>
            <div class="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
              ${escapeHtml(t("pca_coord_label"))}(${nearest.x.toFixed(3)}, ${nearest.y.toFixed(3)}) | ${escapeHtml(t("pca_samples_label"))}${escapeHtml(nearest.points_len)}
            </div>
          `;
        }
      }
      renderClusterCanvas(currentClusterData, nearest.name);
    } else {
      if (tooltip) tooltip.classList.add("hidden");
      renderClusterCanvas(currentClusterData, pcaLockedModel);
    }
  });

  canvas.addEventListener("mouseleave", () => {
    if (tooltip) tooltip.classList.add("hidden");
    renderClusterCanvas(currentClusterData, pcaLockedModel);
  });
}

/**
 * Refresh Benchmark Database Tab
 */
async function refreshDbStats() {
  try {
    const [statsRes, tokenRes] = await Promise.all([
      fetch("/api/stats"),
      fetch("/api/token-usage")
    ]);
    const stats = await statsRes.json();
    const tokenUsage = await tokenRes.json();
    cachedStats = stats;
    updateHeaderStats(stats);

    document.getElementById("db-total-samples").innerText =
      typeof stats.total_samples === "number" ? stats.total_samples.toLocaleString() : "—";
    const totalTok = stats.token_usage?.grand_total_tokens ?? tokenUsage.overall?.grand_total_tokens;
    document.getElementById("db-total-tokens").innerText =
      typeof totalTok === "number" ? totalTok.toLocaleString() : "—";
    const apiCalls = stats.token_usage?.recorded_api_calls;
    document.getElementById("db-api-calls").innerText =
      typeof apiCalls === "number" ? apiCalls.toLocaleString() : "—";
    const posEl = document.getElementById("db-pos-tokens");
    if (posEl) posEl.innerText = formatPositionalTokenCount(stats);
    
    const tbody = document.getElementById("db-model-table-body");
    tbody.innerHTML = "";
    (tokenUsage.by_model || []).forEach(row => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td class="p-3 font-bold font-sans text-slate-800 dark:text-slate-200">${escapeHtml(row.model_name)}</td>
        <td class="p-3 text-slate-700 dark:text-slate-300 font-mono">${Number(row.sample_count || 0).toLocaleString()}</td>
        <td class="p-3 text-slate-500 dark:text-slate-400 font-mono">${Number(row.prompt_tokens || 0).toLocaleString()}</td>
        <td class="p-3 text-slate-500 dark:text-slate-400 font-mono">${Number(row.completion_tokens || 0).toLocaleString()}</td>
        <td class="p-3 text-sky-600 dark:text-sky-400 font-mono font-bold">${Number(row.total_tokens || 0).toLocaleString()}</td>
      `;
      tbody.appendChild(tr);
    });
  } catch (err) {
    console.error("Failed to refresh db stats", err);
  }
}

/**
 * Archive Export & Import System
 */
async function exportArchiveZip() {
  const btn = document.getElementById("btn-export-archive");
  const origText = btn ? btn.innerHTML : "";
  showToast(t("toast_exporting"), "info");

  try {
    if (btn) btn.classList.add("opacity-60", "pointer-events-none");
    const response = await fetch("/api/archive/export");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);

    const disposition = response.headers.get("Content-Disposition");
    let filename = `statllm_archive_${new Date().toISOString().slice(0, 10)}.zip`;
    if (disposition && disposition.includes("filename=")) {
      const match = disposition.match(/filename[^;=\n]*=((['"]).*?\2|[^;\n]*)/);
      if (match && match[1]) filename = match[1].replace(/['"]/g, '');
    }

    const blob = await response.blob();
    const downloadUrl = window.URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = downloadUrl;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.URL.revokeObjectURL(downloadUrl);
  } catch (err) {
    showToast(t("toast_export_fail") + err.message, "error");
  } finally {
    if (btn) {
      btn.classList.remove("opacity-60", "pointer-events-none");
      btn.innerHTML = origText;
    }
  }
}

function openImportModal() {
  const modal = document.getElementById("import-modal");
  if (modal) modal.style.display = "flex";
}

function closeImportModal() {
  const modal = document.getElementById("import-modal");
  if (modal) modal.style.display = "none";
  const input = document.getElementById("archive-file-input");
  if (input) input.value = "";
  const tokenInput = document.getElementById("import-admin-token");
  if (tokenInput) tokenInput.value = "";
}

async function onArchiveFileSelected(inputEl) {
  const file = inputEl.files && inputEl.files[0];
  if (!file) return;

  const mode = document.getElementById("import-mode-select")?.value || "merge";
  const adminToken = (document.getElementById("import-admin-token")?.value || "").trim();
  closeImportModal();
  showToast(t("toast_importing"), "info");

  try {
    const headers = { "Content-Type": "application/zip" };
    if (adminToken) {
      headers["X-Admin-Token"] = adminToken;
    }
    const res = await fetch(`/api/archive/import?mode=${encodeURIComponent(mode)}`, {
      method: "POST",
      headers,
      body: file
    });
    const data = await res.json();
    if (!res.ok || data.status !== "success") {
      throw new Error(data.detail || "Import error");
    }

    const successMsg = t("toast_import_success")
      .replace("{n}", data.imported_samples)
      .replace("{skip}", data.skipped_duplicates || 0);
    showToast(successMsg, "success");

    // Refresh database statistics and headers
    await refreshDbStats();
    updateHeaderStats({ total_samples: data.total_samples });
  } catch (err) {
    showToast(t("toast_import_fail") + err.message, "error");
  } finally {
    inputEl.value = "";
  }
}

function showToast(msg, type = "info") {
  const container = document.getElementById("toast-container");
  if (!container) return;

  const toast = document.createElement("div");
  const bg = type === "error" 
    ? "bg-rose-600 text-white" 
    : type === "success" 
      ? "bg-emerald-600 text-white" 
      : "bg-slate-800 text-white dark:bg-slate-100 dark:text-slate-900";

  toast.className = `pointer-events-auto px-4 py-2.5 rounded-xl shadow-lg text-xs sm:text-sm font-semibold flex items-center gap-2 transition transform translate-y-2 opacity-0 duration-200 ${bg}`;
  toast.textContent = msg;

  container.appendChild(toast);
  requestAnimationFrame(() => {
    toast.classList.remove("translate-y-2", "opacity-0");
  });

  setTimeout(() => {
    toast.classList.add("opacity-0", "translate-y-2");
    setTimeout(() => toast.remove(), 300);
  }, 3500);
}

function populateKnownModelsDatalist() {
  const datalist = document.getElementById("known-models-datalist");
  if (!datalist || !MODELS_DATA) return;
  datalist.innerHTML = "";
  MODELS_DATA.forEach(m => {
    const opt = document.createElement("option");
    opt.value = m.name;
    opt.textContent = m.display_name ? `${m.display_name} (${m.provider || "Lab"})` : m.name;
    datalist.appendChild(opt);
  });
}

function toggleClaimedModelInput() {
  const checkbox = document.getElementById("consent-checkbox");
  const container = document.getElementById("claimed-model-container");
  const input = document.getElementById("claimed-model-input");
  if (!checkbox || !container) return;
  if (checkbox.checked) {
    container.classList.remove("hidden");
    populateKnownModelsDatalist();
    if (input) input.focus();
  } else {
    container.classList.add("hidden");
  }
}

function openContributeModal() {
  const modal = document.getElementById("contribute-modal");
  if (!modal) return;
  modal.style.display = "flex";
  populateKnownModelsDatalist();

  const probeSelect = document.getElementById("modal-contribute-probe");
  if (probeSelect && PROBES_DATA) {
    probeSelect.innerHTML = "";
    PROBES_DATA.forEach(p => {
      const item = PROBE_I18N[p.id];
      const title = item ? (currentLang === "en" ? item.en_title : item.zh_title) : p.title;
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = title;
      probeSelect.appendChild(opt);
    });
  }

  const modelInput = document.getElementById("modal-contribute-model");
  if (modelInput) modelInput.focus();
}

function closeContributeModal() {
  const modal = document.getElementById("contribute-modal");
  if (modal) modal.style.display = "none";
}

async function submitDirectContribution() {
  const modelInput = document.getElementById("modal-contribute-model");
  const probeSelect = document.getElementById("modal-contribute-probe");
  const rawTextarea = document.getElementById("modal-contribute-raw");
  const modelName = (modelInput?.value || "").trim();
  const probeId = probeSelect?.value;
  const rawText = (rawTextarea?.value || "").trim();

  if (!modelName) {
    alert(t("alert_claimed_model_required"));
    if (modelInput) modelInput.focus();
    return;
  }
  if (!rawText) {
    alert(t("alert_no_input"));
    if (rawTextarea) rawTextarea.focus();
    return;
  }

  const btn = document.getElementById("btn-submit-contribution");
  if (btn) btn.disabled = true;

  try {
    const res = await fetch("/api/contribute", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_name: modelName,
        probe_id: probeId,
        raw_text: rawText,
        weight: 0.2
      })
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Contribution failed");
    }
    const data = await res.json();
    closeContributeModal();
    const msg = t("toast_contribution_saved")
      .replace("{count}", "1")
      .replace("{model}", modelName);
    showToast(msg, "success");
    if (rawTextarea) rawTextarea.value = "";
    loadInitialData();
  } catch (err) {
    alert(err.message);
  } finally {
    if (btn) btn.disabled = false;
  }
}

// Expose modal and toggle functions to window for HTML handlers
window.toggleClaimedModelInput = toggleClaimedModelInput;
window.openContributeModal = openContributeModal;
window.closeContributeModal = closeContributeModal;
window.submitDirectContribution = submitDirectContribution;

/**
 * ============================================================================
 * Single-Probe Discrimination & Quantile Lab (单题透视实验室)
 * ============================================================================
 */
let currentMatrixData = null;
let currentMatrixProbeId = "arr_pseudo_cvc5";

/**
 * Modern Custom Dropdown System
 * Replaces unstyled native OS popups with Tailwind-styled, rounded, dark/light theme aware floating menus
 */
function initCustomDropdown(selectId) {
  const sel = document.getElementById(selectId);
  if (!sel) return;
  
  const wrapper = sel.parentElement;
  if (!wrapper) return;

  sel.classList.add("sr-only");

  // Remove existing static chevrons in the wrapper if any
  const oldChevrons = wrapper.querySelectorAll(":scope > .pointer-events-none");
  oldChevrons.forEach(c => c.remove());

  let trigger = wrapper.querySelector(":scope > .custom-dropdown-trigger");
  let menu = wrapper.querySelector(":scope > .custom-dropdown-menu");

  if (!trigger) {
    trigger = document.createElement("button");
    trigger.type = "button";
    trigger.id = `${selectId}-custom-trigger`;
    trigger.className = "custom-dropdown-trigger w-full flex items-center justify-between bg-slate-50 dark:bg-slate-950 border border-slate-300 dark:border-slate-800 hover:border-indigo-400 dark:hover:border-indigo-500 rounded-xl px-3.5 py-2.5 text-xs sm:text-sm font-medium text-slate-800 dark:text-slate-200 shadow-2xs focus:outline-none focus:ring-2 focus:ring-indigo-500/20 focus:border-indigo-500 transition cursor-pointer text-left";

    const labelDiv = document.createElement("div");
    labelDiv.className = "flex items-center gap-2 truncate pr-2";
    labelDiv.id = `${selectId}-custom-label`;

    const chevron = document.createElement("div");
    chevron.className = "custom-chevron pointer-events-none flex-shrink-0 text-slate-400 dark:text-slate-500 transition-transform duration-200";
    chevron.innerHTML = `<svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 9l-7 7-7-7"></path></svg>`;

    trigger.appendChild(labelDiv);
    trigger.appendChild(chevron);
    wrapper.appendChild(trigger);
  }

  if (!menu) {
    menu = document.createElement("div");
    menu.id = `${selectId}-custom-menu`;
    menu.className = "custom-dropdown-menu hidden absolute left-0 right-0 z-50 mt-1.5 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl shadow-2xl max-h-72 overflow-y-auto p-1.5 space-y-0.5 backdrop-blur-md";
    wrapper.appendChild(menu);

    trigger.onclick = (e) => {
      e.stopPropagation();
      const isHidden = menu.classList.contains("hidden");
      // Close other open custom menus
      document.querySelectorAll(".custom-dropdown-menu:not(.hidden)").forEach(m => {
        if (m !== menu) {
          m.classList.add("hidden");
          const c = m.parentElement?.querySelector(".custom-chevron");
          if (c) c.classList.remove("rotate-180");
        }
      });
      if (isHidden) {
        renderMenu();
        menu.classList.remove("hidden");
        const c = trigger.querySelector(".custom-chevron");
        if (c) c.classList.add("rotate-180");
      } else {
        menu.classList.add("hidden");
        const c = trigger.querySelector(".custom-chevron");
        if (c) c.classList.remove("rotate-180");
      }
    };

    document.addEventListener("click", (e) => {
      if (!wrapper.contains(e.target)) {
        menu.classList.add("hidden");
        const c = trigger.querySelector(".custom-chevron");
        if (c) c.classList.remove("rotate-180");
      }
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        menu.classList.add("hidden");
        const c = trigger.querySelector(".custom-chevron");
        if (c) c.classList.remove("rotate-180");
      }
    });
  }

  function renderMenu() {
    menu.innerHTML = "";
    const children = Array.from(sel.children);

    children.forEach(child => {
      if (child.tagName === "OPTGROUP") {
        const groupHeader = document.createElement("div");
        groupHeader.className = "px-3 py-1.5 text-[11px] font-bold text-slate-500 dark:text-slate-400 uppercase tracking-wider bg-slate-100/70 dark:bg-slate-800/50 rounded-md my-1 flex items-center gap-1.5";
        groupHeader.textContent = child.label;
        menu.appendChild(groupHeader);

        Array.from(child.children).forEach(opt => appendOptionItem(opt));
      } else if (child.tagName === "OPTION") {
        appendOptionItem(child);
      }
    });

    updateTriggerLabel();
  }

  function appendOptionItem(opt) {
    const isSelected = opt.value === sel.value;
    const itemBtn = document.createElement("button");
    itemBtn.type = "button";
    itemBtn.className = `w-full text-left px-3 py-2 rounded-lg text-xs sm:text-sm transition flex items-center justify-between cursor-pointer ${
      isSelected
        ? "bg-indigo-50 dark:bg-indigo-950/60 text-indigo-700 dark:text-indigo-300 font-semibold"
        : "text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800/70"
    }`;

    // Format text
    const rawText = opt.textContent || opt.value;
    let mainText = rawText;
    let subText = "";
    const match = rawText.match(/^(.*?)\s*\((.*?)\)$/);
    if (match) {
      mainText = match[1];
      subText = match[2];
    }

    const textWrap = document.createElement("div");
    textWrap.className = "flex flex-col sm:flex-row sm:items-center gap-1 sm:gap-2 truncate";

    const titleSpan = document.createElement("span");
    titleSpan.className = "truncate font-medium";
    titleSpan.textContent = mainText;
    textWrap.appendChild(titleSpan);

    if (subText) {
      const codeSpan = document.createElement("span");
      codeSpan.className = "text-[11px] font-mono text-slate-400 dark:text-slate-500 truncate";
      codeSpan.textContent = `(${subText})`;
      textWrap.appendChild(codeSpan);
    }

    itemBtn.appendChild(textWrap);

    if (isSelected) {
      const checkIcon = document.createElement("span");
      checkIcon.className = "text-indigo-600 dark:text-indigo-400 flex-shrink-0 ml-2 font-bold";
      checkIcon.innerHTML = `<svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2.5" d="M5 13l4 4L19 7"></path></svg>`;
      itemBtn.appendChild(checkIcon);
    }

    itemBtn.onclick = (e) => {
      e.stopPropagation();
      sel.value = opt.value;
      menu.classList.add("hidden");
      const c = trigger.querySelector(".custom-chevron");
      if (c) c.classList.remove("rotate-180");
      renderMenu();
      sel.dispatchEvent(new Event("change", { bubbles: true }));
    };

    menu.appendChild(itemBtn);
  }

  function updateTriggerLabel() {
    const labelDiv = trigger.querySelector(`#${selectId}-custom-label`);
    if (!labelDiv) return;
    const selOpt = sel.options[sel.selectedIndex];
    if (!selOpt) {
      labelDiv.innerHTML = `<span class="text-slate-400">${escapeHtml(t("dropdown_select_placeholder"))}</span>`;
      return;
    }
    const rawText = selOpt.textContent || selOpt.value;
    const match = rawText.match(/^(.*?)\s*\((.*?)\)$/);
    if (match) {
      labelDiv.innerHTML = `<span class="font-medium text-slate-800 dark:text-slate-200 truncate">${escapeHtml(match[1])}</span><span class="text-[11px] font-mono text-slate-400 dark:text-slate-500 hidden sm:inline truncate">(${escapeHtml(match[2])})</span>`;
    } else {
      labelDiv.innerHTML = `<span class="font-medium text-slate-800 dark:text-slate-200 truncate">${escapeHtml(rawText)}</span>`;
    }
  }

  sel._refreshCustom = renderMenu;
  renderMenu();
}

function refreshCustomDropdown(selOrId) {
  const sel = typeof selOrId === "string" ? document.getElementById(selOrId) : selOrId;
  if (!sel) return;
  if (sel._refreshCustom) {
    sel._refreshCustom();
  } else {
    initCustomDropdown(sel.id);
  }
}

function getModelDisplayName(name) {
  if (!name) return "";
  const found = (MODELS_DATA || []).find(m => m.name === name);
  return (found && found.display_name) || name;
}

async function initMatrixTab() {
  if (!PROBES_DATA || PROBES_DATA.length === 0) {
    try {
      const res = await fetch("/api/probes");
      PROBES_DATA = await res.json();
    } catch (err) {
      console.error("Failed to load probes:", err);
    }
  }
  populateMatrixProbeSelect();
  await loadProbeMatrixData(currentMatrixProbeId);
}

function populateMatrixProbeSelect() {
  const sel = document.getElementById("matrix-probe-select");
  if (!sel) return;
  sel.innerHTML = buildProbeOptionsHtml(currentMatrixProbeId);
  initCustomDropdown("matrix-probe-select");
}

async function onMatrixProbeChange() {
  const sel = document.getElementById("matrix-probe-select");
  if (!sel) return;
  currentMatrixProbeId = sel.value;
  await loadProbeMatrixData(currentMatrixProbeId);
}

async function loadProbeMatrixData(probeId) {
  try {
    const res = await fetch(`/api/probes/${probeId}/matrix`);
    if (!res.ok) throw new Error("Failed to load probe matrix");
    currentMatrixData = await res.json();

    // Render KPI Cards
    const kpiMdi = document.getElementById("matrix-kpi-mdi");
    const kpiMean = document.getElementById("matrix-kpi-mean");
    const kpiMedian = document.getElementById("matrix-kpi-median");
    const kpiWin = document.getElementById("matrix-kpi-winrate");
    const kpiBneck = document.getElementById("matrix-kpi-bottleneck");
    const kpiInv = document.getElementById("matrix-kpi-inversions");

    if (kpiMdi) {
      const mdiVal = currentMatrixData.mdi !== undefined ? currentMatrixData.mdi : "--";
      const tierVal = currentMatrixData.tier || "";
      const tierColor = tierVal === "S" ? "text-purple-600 dark:text-purple-400" :
                        (tierVal === "A" ? "text-emerald-600 dark:text-emerald-400" :
                        (tierVal === "B" ? "text-sky-600 dark:text-sky-400" :
                        (tierVal === "C" ? "text-amber-600 dark:text-amber-400" : "text-rose-600 dark:text-rose-400")));
      kpiMdi.innerHTML = `<span class="${tierColor}">${escapeHtml(mdiVal)}</span> <span class="text-xs px-2 py-0.5 rounded-full font-bold uppercase tracking-wider bg-slate-100 dark:bg-slate-800 ${tierColor} ml-1">${escapeHtml(tierVal)}</span>`;
    }

    if (kpiMean) kpiMean.textContent = `+${(currentMatrixData.overall_avg_margin * 100).toFixed(1)}%`;
    if (kpiMedian) kpiMedian.textContent = `+${(currentMatrixData.overall_median_margin * 100).toFixed(1)}%`;
    if (kpiWin) kpiWin.textContent = Number(currentMatrixData.overall_win_rate).toFixed(2);
    if (kpiBneck) {
      const p = currentMatrixData.bottleneck_pair || [];
      const m1 = getModelDisplayName(p[0]) || "--";
      const m2 = getModelDisplayName(p[1]) || "--";
      const val = (currentMatrixData.min_bottleneck_margin * 100).toFixed(1);
      kpiBneck.innerHTML = `<span>${escapeHtml(m1)} vs ${escapeHtml(m2)}</span><span class="block text-[11px] font-normal text-slate-500 dark:text-slate-400 mt-0.5">(${escapeHtml(val)}%)</span>`;
      kpiBneck.title = `${p[0] || "--"} vs ${p[1] || "--"} (${val}%)`;
    }
    if (kpiInv) kpiInv.textContent = `${currentMatrixData.inversions_count}`;

    // Populate model select dropdowns A and B
    populateMatrixModelSelectors();
    renderFocusPairDetails();
    renderMatrixHeatmapTable();
  } catch (err) {
    console.error("Error loading matrix data:", err);
  }
}

function populateMatrixModelSelectors() {
  if (!currentMatrixData || !currentMatrixData.models) return;
  const selA = document.getElementById("matrix-model-a");
  const selB = document.getElementById("matrix-model-b");
  if (!selA || !selB) return;

  const prevA = selA.value;
  const prevB = selB.value;
  selA.innerHTML = "";
  selB.innerHTML = "";

  currentMatrixData.models.forEach(m => {
    const dName = getModelDisplayName(m);
    const optA = document.createElement("option");
    optA.value = m;
    optA.textContent = `${dName} (${m})`;
    selA.appendChild(optA);

    const optB = document.createElement("option");
    optB.value = m;
    optB.textContent = `${dName} (${m})`;
    selB.appendChild(optB);
  });

  const models = currentMatrixData.models;
  let defaultA = models.find(m => m.includes("deepseek")) || models[0];
  let defaultB = models.find(m => m.includes("gpt") || m.includes("openai")) || models[1] || models[0];

  if (prevA && models.includes(prevA)) defaultA = prevA;
  if (prevB && models.includes(prevB)) defaultB = prevB;

  selA.value = defaultA;
  selB.value = defaultB;

  initCustomDropdown("matrix-model-a");
  initCustomDropdown("matrix-model-b");
}

function renderFocusPairDetails() {
  if (!currentMatrixData || !currentMatrixData.matrix) return;
  const selA = document.getElementById("matrix-model-a");
  const selB = document.getElementById("matrix-model-b");
  if (!selA || !selB) return;

  const mA = selA.value;
  const mB = selB.value;
  const pair = currentMatrixData.matrix?.[mA]?.[mB];

  const nEl = document.getElementById("matrix-pair-samples");
  const winEl = document.getElementById("focus-win-rate");
  const medEl = document.getElementById("focus-median-delta");
  const meanEl = document.getElementById("focus-mean-delta");

  const q05El = document.getElementById("focus-q-p05");
  const q25El = document.getElementById("focus-q-p25");
  const q50El = document.getElementById("focus-q-p50");
  const q75El = document.getElementById("focus-q-p75");
  const q95El = document.getElementById("focus-q-p95");

  const iqrEl = document.getElementById("focus-iqr-range");
  const r90El = document.getElementById("focus-p05-p95-range");

  if (!pair) {
    if (mA === mB) {
      if (winEl) winEl.textContent = "0.50";
      if (medEl) medEl.textContent = "+0.0%";
      if (meanEl) meanEl.textContent = "+0.0%";
      [q05El, q25El, q50El, q75El, q95El].forEach(el => { if (el) el.textContent = "0.0%"; });
      if (iqrEl) iqrEl.textContent = "[0.0%, 0.0%]";
      if (r90El) r90El.textContent = "[0.0%, 0.0%]";
    }
    return;
  }

  if (nEl) nEl.textContent = `N=${pair.samples_count}`;
  if (winEl) winEl.textContent = Number(pair.win_rate).toFixed(2);
  if (medEl) medEl.textContent = `${pair.median_margin >= 0 ? "+" : ""}${(pair.median_margin * 100).toFixed(1)}%`;
  if (meanEl) meanEl.textContent = `${pair.mean_margin >= 0 ? "+" : ""}${(pair.mean_margin * 100).toFixed(1)}%`;

  const q = pair.quantiles || {};
  if (q05El) q05El.textContent = `${q.p05 !== undefined ? (q.p05 * 100).toFixed(1) + "%" : "--"}`;
  if (q25El) q25El.textContent = `${q.p25 !== undefined ? (q.p25 * 100).toFixed(1) + "%" : "--"}`;
  if (q50El) q50El.textContent = `${q.p50 !== undefined ? (q.p50 * 100).toFixed(1) + "%" : "--"}`;
  if (q75El) q75El.textContent = `${q.p75 !== undefined ? (q.p75 * 100).toFixed(1) + "%" : "--"}`;
  if (q95El) q95El.textContent = `${q.p95 !== undefined ? (q.p95 * 100).toFixed(1) + "%" : "--"}`;

  if (iqrEl) {
    iqrEl.textContent = pair.iqr_range ? `[${(pair.iqr_range[0] * 100).toFixed(1)}%, ${(pair.iqr_range[1] * 100).toFixed(1)}%]` : "--";
  }
  if (r90El) {
    r90El.textContent = pair.p05_p95_range ? `[${(pair.p05_p95_range[0] * 100).toFixed(1)}%, ${(pair.p05_p95_range[1] * 100).toFixed(1)}%]` : "--";
  }
}

function selectPairFromTable(mA, mB) {
  const selA = document.getElementById("matrix-model-a");
  const selB = document.getElementById("matrix-model-b");
  if (selA && selB) {
    selA.value = mA;
    selB.value = mB;
    refreshCustomDropdown("matrix-model-a");
    refreshCustomDropdown("matrix-model-b");
    renderFocusPairDetails();
    selA.scrollIntoView({ behavior: "smooth", block: "center" });
  }
}

function renderMatrixHeatmapTable() {
  const table = document.getElementById("matrix-heatmap-table");
  if (!table || !currentMatrixData || !currentMatrixData.models) return;

  if (!matrixHeatmapClickBound) {
    matrixHeatmapClickBound = true;
    table.addEventListener("click", (e) => {
      const cell = e.target.closest("td.matrix-pair-cell");
      if (!cell) return;
      const mA = cell.getAttribute("data-model-a");
      const mB = cell.getAttribute("data-model-b");
      if (mA && mB) {
        selectPairFromTable(mA, mB);
      }
    });
  }

  const models = currentMatrixData.models;
  const matrix = currentMatrixData.matrix;
  const tipMedLabel = t("matrix_tip_median");
  const tipWinLabel = t("matrix_tip_winrate");
  const tipSpread50Label = t("matrix_tip_spread50");
  const tipSpread90Label = t("matrix_tip_spread90");

  // Header
  let html = `<thead class="bg-slate-100 dark:bg-slate-800/80 text-[11px] sticky top-0 z-10">`;
  html += `<tr>`;
  html += `<th class="p-2 text-left font-bold text-slate-700 dark:text-slate-300 border border-slate-200 dark:border-slate-700 sticky left-0 bg-slate-100 dark:bg-slate-800">${escapeHtml(t("matrix_th_corner"))}</th>`;
  models.forEach(m => {
    const shortName = getModelDisplayName(m).split(" ")[0];
    html += `<th class="p-1.5 text-center font-semibold text-slate-700 dark:text-slate-300 border border-slate-200 dark:border-slate-700 min-w-[70px]" title="${escapeHtml(m)}">${escapeHtml(shortName)}</th>`;
  });
  html += `</tr></thead>`;

  // Body
  html += `<tbody class="divide-y divide-slate-200 dark:divide-slate-800 text-[11px]">`;
  models.forEach(mA => {
    const dNameA = getModelDisplayName(mA).split(" ")[0];
    html += `<tr>`;
    html += `<td class="p-2 font-bold text-slate-800 dark:text-slate-200 border border-slate-200 dark:border-slate-700 sticky left-0 bg-slate-50 dark:bg-slate-900 truncate max-w-[120px]" title="${escapeHtml(mA)}">${escapeHtml(dNameA)}</td>`;

    models.forEach(mB => {
      if (mA === mB) {
        html += `<td class="p-1.5 text-center bg-slate-100/60 dark:bg-slate-800/30 text-slate-400 border border-slate-200 dark:border-slate-800">-</td>`;
      } else {
        const pair = matrix?.[mA]?.[mB];
        if (!pair) {
          html += `<td class="p-1.5 text-center text-slate-400 border border-slate-200 dark:border-slate-800">--</td>`;
        } else {
          const med = pair.median_margin;
          const win = pair.win_rate;
          let bgClass = "bg-white dark:bg-slate-900";

          if (med < 0) {
            bgClass = "bg-rose-100 dark:bg-rose-950/60 text-rose-700 dark:text-rose-300 font-bold";
          } else if (win >= 0.90) {
            bgClass = "bg-emerald-50 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300 font-semibold";
          } else if (win >= 0.75) {
            bgClass = "bg-sky-50 dark:bg-sky-950/40 text-sky-700 dark:text-sky-300";
          } else {
            bgClass = "bg-amber-50 dark:bg-amber-950/40 text-amber-700 dark:text-amber-300";
          }

          const medPct = (med * 100).toFixed(0);
          const winDec = Number(win).toFixed(2);
          const iqr0 = pair.iqr_range ? (pair.iqr_range[0] * 100).toFixed(1) : "--";
          const iqr1 = pair.iqr_range ? (pair.iqr_range[1] * 100).toFixed(1) : "--";
          const p05 = pair.p05_p95_range ? (pair.p05_p95_range[0] * 100).toFixed(1) : "--";
          const p95 = pair.p05_p95_range ? (pair.p05_p95_range[1] * 100).toFixed(1) : "--";
          const cellTitle = `${mA} vs ${mB}\n${tipMedLabel}: ${(med * 100).toFixed(1)}%\n${tipWinLabel}: ${winDec}\n${tipSpread50Label}: [${iqr0}%, ${iqr1}%]\n${tipSpread90Label}: [${p05}%, ${p95}%]`;

          html += `<td data-model-a="${escapeHtml(mA)}" data-model-b="${escapeHtml(mB)}" class="matrix-pair-cell p-1.5 text-center cursor-pointer hover:ring-2 hover:ring-indigo-500 border border-slate-200 dark:border-slate-800 transition ${bgClass}" title="${escapeHtml(cellTitle)}">
            <span class="block">${med >= 0 ? "+" : ""}${medPct}%</span>
            <span class="block text-[10px] opacity-75 font-mono">${winDec}</span>
          </td>`;
        }
      }
    });
    html += `</tr>`;
  });
  html += `</tbody>`;

  table.innerHTML = html;
}

async function runSingleProbeTest() {
  const inputEl = document.getElementById("matrix-live-input");
  const rawText = inputEl ? inputEl.value.trim() : "";
  if (!rawText) {
    alert(t("alert_no_input"));
    if (inputEl) inputEl.focus();
    return;
  }

  const selA = document.getElementById("matrix-model-a");
  const selB = document.getElementById("matrix-model-b");
  const mA = selA ? selA.value : "";
  const mB = selB ? selB.value : "";

  const btn = document.getElementById("matrix-live-btn");
  if (btn) btn.disabled = true;

  try {
    const res = await fetch("/api/evaluate/single-probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        probe_id: currentMatrixProbeId,
        raw_text: rawText,
        model_A: mA,
        model_B: mB
      })
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Single probe evaluation failed");
    }

    const data = await res.json();
    const resultCard = document.getElementById("matrix-live-result");
    if (!resultCard) return;
    resultCard.classList.remove("hidden");

    const invalidWarnEl = document.getElementById("live-invalid-warning");
    const validBodyEl = document.getElementById("live-valid-body");

    if (data.is_valid === false) {
      if (invalidWarnEl) {
        invalidWarnEl.textContent = t("matrix_live_invalid_warn");
        invalidWarnEl.classList.remove("hidden");
      }
      if (validBodyEl) validBodyEl.classList.add("hidden");
      return;
    }

    if (invalidWarnEl) {
      invalidWarnEl.classList.add("hidden");
      invalidWarnEl.textContent = "";
    }
    if (validBodyEl) validBodyEl.classList.remove("hidden");

    const topModelEl = document.getElementById("matrix-live-top-model");
    const paEl = document.getElementById("live-pa");
    const pbEl = document.getElementById("live-pb");
    const fitAEl = document.getElementById("live-fit-a");
    const fitBEl = document.getElementById("live-fit-b");
    const deltaEl = document.getElementById("live-delta");
    const outlierEl = document.getElementById("live-outlier-tag");

    const fitnessMap = data.fitness || {};
    const topFitVal = data.top_model && fitnessMap[data.top_model] !== undefined
      ? ` (${(Number(fitnessMap[data.top_model]) * 100).toFixed(1)}%)`
      : "";

    if (topModelEl) {
      topModelEl.textContent = `${getModelDisplayName(data.top_model)}${topFitVal}`;
      topModelEl.title = data.top_model || "";
    }

    if (fitAEl) {
      fitAEl.textContent = mA && fitnessMap[mA] !== undefined ? `${(Number(fitnessMap[mA]) * 100).toFixed(1)}%` : "--";
    }
    if (fitBEl) {
      fitBEl.textContent = mB && fitnessMap[mB] !== undefined ? `${(Number(fitnessMap[mB]) * 100).toFixed(1)}%` : "--";
    }

    const diag = data.pairwise_diagnostic;
    if (diag) {
      if (paEl) paEl.textContent = `${(diag.pA * 100).toFixed(1)}%`;
      if (pbEl) pbEl.textContent = `${(diag.pB * 100).toFixed(1)}%`;
      const sign = diag.instant_delta >= 0 ? "+" : "";
      if (deltaEl) deltaEl.textContent = `${sign}${(diag.instant_delta * 100).toFixed(1)}%`;

      if (outlierEl) {
        const d = diag.instant_delta;
        const iqr = diag.historical_iqr_50 || [];
        if (diag.is_outlier) {
          outlierEl.textContent = currentLang === "en" ? "⚠️ Outside 90% Spread (Outlier)" : "⚠️ 落在 90% 散布区间外 (离群样本)";
          outlierEl.className = "text-[11px] font-semibold text-rose-600 dark:text-rose-400";
        } else if (iqr.length === 2 && d >= iqr[0] && d <= iqr[1]) {
          outlierEl.textContent = currentLang === "en" ? "✓ Within 50% Spread" : "✓ 处于 50% 散布区间内";
          outlierEl.className = "text-[11px] font-semibold text-emerald-600 dark:text-emerald-400";
        } else {
          outlierEl.textContent = currentLang === "en" ? "✓ Within 90% Spread" : "✓ 处于 90% 散布区间内";
          outlierEl.className = "text-[11px] font-semibold text-sky-600 dark:text-sky-400";
        }
      }
    }
  } catch (err) {
    alert(err.message);
  } finally {
    if (btn) btn.disabled = false;
  }
}

// Expose matrix lab functions to window
window.initMatrixTab = initMatrixTab;
window.onMatrixProbeChange = onMatrixProbeChange;
window.renderFocusPairDetails = renderFocusPairDetails;
window.selectPairFromTable = selectPairFromTable;
window.runSingleProbeTest = runSingleProbeTest;



