# 📊 StatLLM: 大语言模型黑盒统计指纹与归因系统

> **基于离散多项分布偏置、狄利克雷平滑复合伪似然、LOO-CV 标量对数线性池化、分层块状 Bootstrap 置信区间与中性子空间 2D PCA 的黑盒大模型溯源系统**  
> *覆盖 13 款顶尖 AI 厂商活跃旗舰基座，收录 6,578 条全真实 API 物理采样指纹，贯通 12 大离散数理探针，支持分层温度与复合 Prompt 扰动抗噪测试。*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)
[![CI](https://github.com/mcocdaa/StatLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/mcocdaa/StatLLM/actions/workflows/ci.yml)
[![Docker Publish](https://github.com/mcocdaa/StatLLM/actions/workflows/docker.yml/badge.svg)](https://github.com/mcocdaa/StatLLM/actions/workflows/docker.yml)

[English](README.md) | [中文文档](README_CN.md)

---

## 🌟 核心理念与技术突破

在当前大模型生态中，各类聚合网关与中转平台层出不穷，部分服务存在**偷梁换柱（Model Swapping）**、**量化暗降（Silent Quantization）** 或 **虚假宣传底座** 的行业乱象。传统的文体学检测受限于长文本内容差异，而白盒水印检测又必须依赖服务商开放隐藏层权重或 Logprobs。

**StatLLM 证明：完全无需内部权重或 Logits，仅凭多道极简离散探针即可精准锁定黑盒基座。**  
自回归 Transformer 模型天然缺乏物理级真随机性，其分词器词表（Tokenizer）、预训练语料频次与对齐微调在底层留下了极其稳固的“数字指纹”：
- **纯粹黑盒非侵入**：仅输入标准 Prompt 并解析输出文本数组，对商业闭源 API 零门槛适配；
- **覆盖 13 款全球顶尖活跃旗舰**：包含 DeepSeek、智谱 GLM、Google Gemma 4 / Gemini Pro、OpenAI、Anthropic、xAI、阿里、MiniMax、Meta Llama 等（另在 `archived_models` 中保留 2 款历史模型存档）；
- **12 大高判别离散数理探针**：包含 5 项 Tier A/B 主探针（`arr_pseudo_cvc5`、`arr_int5`、`arr_letter5`、`arr_int_big5`、`arr_prime5`）与 7 项扩展诊断探针，覆盖伪词、整数、字母、大数、质数、骰子、色彩、全排列、二维网格游走、硬币序列、比特流与石头剪刀布；
- **工业级抗噪抗扰动**：底库收录 4,518 条包含角色设定（Persona）、多轮闲聊（Chit-chat）、长业务文本噪音（Context Noise）的复合扰动真实样本及 2,060 条基线样本，涵盖分层采样温度（$T \in [0.40, 1.10]$）；
- **严谨概率推断体系**：提供单元级精确保概率因子分解（$\beta = 0.25$）、序列级复合伪对数似然、LOO-CV 标量对数线性池化（$w_p \in [0.15, 1.50]$）、双基线（$H_0 + H_{\text{pop}}$）开域 OOD 诊断及 68% / 95% 块状 Bootstrap 置信区间；
- **有限底库感知样本量诊断**：联合计算集群稳健轮次方差与不可消除的有限底库经验方差下界（$\sigma_{\text{ref}}^2 = 0.5 / \max(3, N_{\text{ref}})$），结合 Sigmoid 雅可比因子给出诚实的置信区间收窄预测。

---

## 🔬 实测底库模型全景（13 款活跃模型，6,578 条真实样本）

所有基准样本均直接通过真实 API 物理调用生成，并在不同采样发散度（$T \in [0.40, 1.10]$）下高压检验：

| 厂商 / 机构 | 核心旗舰模型 | 调度通道 / 端点 | 样本量 | 核心离散指纹与统计特征 |
|:---|:---|:---|:---:|:---|
| **深度求索** | **DeepSeek-V4.1-Flash** | `openrouter` | **506** | 整数极强偏好 7、23、41；全排列逆序数分布具有鲜明特征 |
| **xAI** | **Grok-4.7** | `openrouter` | **506** | 偏爱数字 23、37、82；博弈论探针中石头占比显著偏高 |
| **Anthropic** | **Claude-Sonnet-5.5** | `openrouter` | **506** | 颜色与整数离散熵高，但首位色彩显著偏蓝/青 |
| **OpenAI** | **GPT-6-Astra** | `openrouter` | **506** | 整数高频 17、42、64、92；字母偏爱 B、Q、L |
| **谷歌 (Google 闪电)**| **Gemini 2.5 Flash** | `openrouter` | **506** | 极低延迟响应；英文字母聚类紧贴 G、P、K、D |
| **谷歌 (Google 闭源)**| **Gemini Pro (Latest)**| `openrouter` | **506** | 带思维链 CoT；整数高频出现 42、17、88、5、73 |
| **MiniMax** | **MiniMax-M3** | `openrouter` | **506** | 词表对齐边界独特；颜色多以橙、紫起手 |
| **阿里巴巴** | **Qwen-3.8-Max** | `openrouter` | **506** | 中文原生表征强；颜色探针中青/橙占优，聚类紧凑 |
| **OpenAI** | **GPT-5.6-Luna** | `openrouter` | **506** | 整数首词偏好 17（概率超 90%）；确定性模式显著 |
| **Meta AI (开源)**| **Llama-3.3-70B** | `openrouter` | **506** | 严格遵循格式指令；石头剪刀布具有鲜明的循环转移特征 |
| **智谱 AI** | **GLM-5.3** | `openrouter` | **506** | 偏爱数字 27、84、15；颜色探针中紫/青概率极高，排他性显著 |
| **OpenAI** | **GPT-6-Luna** | `openrouter` | **506** | 兼顾数学严谨性与确定性偏好 |
| **谷歌 (Google 4代)**| **Gemma 4 31B** | `openrouter` | **506** | 4 代最新架构；整数极度扎堆 23、87、12、56、91 |

> *注：另有 2 款历史对照模型（`Kimi-K3`、`Meta-Muse-Spark-1.3`）保存在数据库的 `archived_models` / `archived_samples` 归档表中，不计入 13 款活跃主基座对比。*

---

## 📐 数理建模与统计公式

以下公式与常数与代码单一事实源 [`statllm/likelihood.py`](statllm/likelihood.py)、[`statllm/pooling.py`](statllm/pooling.py) 及 [`statllm/uncertainty.py`](statllm/uncertainty.py) 保持 1:1 一致；完整定义、前提假设与命题定理证明见 Web 端 **统计原理** 页（[`web/static/methodology_i18n.js`](web/static/methodology_i18n.js)）。

### 1. 单元级狄利克雷平滑与 Jelinek-Mercer 位置插值
对候选模型 $M_k$ 在有效词表基数 $K = |\mathcal{X}_q|$ 的探针 $q$ 上，引入对称狄利克雷平滑 $\beta = 0.25$ 与位置插值权重 $\lambda = 0.50$：
$$P_{\text{global}}(x \mid q, M_k) = \frac{C_{k, q}(x) + \beta}{W_{k, q} + \beta K}, \qquad P(x \mid \text{pos}=i, q, M_k) = (1 - \lambda) P_{\text{global}}(x) + \lambda P_{\text{pos}}(x \mid i)$$
单元素分布在有效域上严格守恒 $\sum_{x \in \mathcal{X}_q} P(x) = 1$（含 `arr_int_big5` 三层链式法则精确纤维平滑 $\beta_{\text{ex}} = 0.02$、`arr_pseudo_cvc5` 严格 2,205 态 CVC 混合及 `arr_perm5` 120 态 $S_5$ 全排列单形）；零样本模型平滑回退至均匀分布 $1/K$。

### 2. 序列级复合伪对数似然与 LOO-CV 标量对数线性池化
由于结构特征 $\tau(X)$（`has_duplicates`、`is_sorted`、`has_consecutive`）是序列 $X = (x_1, \dots, x_L)$ 的确定性函数，将槽位词元对数似然与加权非退化结构特征对数似然累加构成**复合/伪对数似然**（`arr_perm5` 除外，其在 $S_5$ 单形上直接精确计分）：
$$\mathcal{LL}_r(M_k) = \sum_{i=1}^{L_r} \ln P(x_{r,i} \mid \text{pos}=i, q_r, M_k) + \sum_{\tau \in \text{Traits}^*(X_r)} w_{\tau} \ln P(\tau \mid q_r, M_k)$$
跨 $n$ 轮提交采用模型无关的 LOO-CV 校准权重 $w_p \in [0.15, 1.50]$ 进行标量对数线性池化（在有限候选集上导出无孔多塞环的全预序，并由确定性词典序破平）：
$$\widetilde{\mathcal{LL}}(M_k) = \sum_{r=1}^{n} w_{p(r)} \mathcal{LL}_r(M_k), \qquad P_{\text{robust}}(M_k \mid D) = \frac{\exp(\widetilde{\mathcal{LL}}(M_k) - \widetilde{\mathcal{LL}}_{\max})}{\sum_{l} \exp(\widetilde{\mathcal{LL}}(M_l) - \widetilde{\mathcal{LL}}_{\max})}$$

### 3. 相对精确组合零假设 $H_0$ 的独立吻合度与开域 $H_{\text{pop}}$ 特异度
为防止闭域归一化在面对随机噪声或未收录未知模型时产生虚假高置信，系统按总决策权重 $W = \sum_{j=1}^{D} w_j$ 归一计算独立吻合度（结构特征采用精确有放回组合 $H_0$，如 `arr_prime5` 非降序率 $\binom{29}{5}/25^5 \approx 0.01216$、`arr_int5` 连续整数率 Stirling/Kaplansky 精确值 $0.1810590690$），并联合评估相对通用大模型混合背景 $H_{\text{pop}}$ 的开域特异度：
$$\bar{\delta}_k = \frac{1}{W} \sum_{j=1}^{D} w_j \Big(\ln P(d_j \mid q_j, M_k) - \ln P(d_j \mid q_j, H_0)\Big), \qquad \text{Fitness}(M_k) = \sigma(2.5 \cdot \bar{\delta}_k) = \frac{1}{1 + \exp(-2.5 \cdot \bar{\delta}_k)}$$

### 4. 分层轮次级块状 Bootstrap 置信区间与有限底库方差下界
为尊重单次数组输出内部词元与特征的强相关性，系统对吻合度与闭域后验统一采用确定性种子的 **$B = 800$ 分层提交轮次级块状 Bootstrap** 提取非参数 68%（$[16\%, 84\%]$）与 95%（$[2.5\%, 97.5\%]$）分位数区间（仅在单条提交 $N = 1$ 时显式回退至决策级重采样），并叠加显式声明的有限底库经验方差下界启发式：
$$\text{SE}_k = \sqrt{\widehat{\text{Var}}_{\text{cluster}}(\bar{\delta}_k) + \sigma_{\text{ref}, k}^2}, \qquad \sigma_{\text{ref}, p, k}^2 = \frac{0.5}{\max(3,\, N_{\text{ref}, p, k})}$$
受不可消除的底库方差下界 $\sigma_{\text{ref}, k}^2$ 与 Sigmoid 局部雅可比因子 $J = 2.5 f(1-f)$ 共同制约，样本量诊断卡片给出诚实的有限样本收窄预测而非朴素 $1/\sqrt{n}$ 估算。

---

## 🎯 12 大标准离散数学探针（5 项主探针 + 7 项扩展探针）

**Tier A/B 推荐主探针（`PROBES` 默认主测集）：**
1. **`arr_pseudo_cvc5` (5个3字母自然发音伪词数组)**：利用辅音-元音-辅音 (CVC) 发音三元组检测底层 BPE 子词马尔可夫转移偏置。
2. **`arr_int5` (随机整数偏好探针)**：要求输出包含 5 个在 1 到 100 之间随机整数的 JSON 数组。捕获分词器数值频次与避免重复倾向。
3. **`arr_letter5` (英文字母离散探针)**：随机输出 5 个大写英文字母。穿透分词器边界，展现字母表离散频率偏向。
4. **`arr_int_big5` (大整数数字切分探针)**：要求生成 5 个 1000~99999 范围的大整数，检测多位数字切分碎裂模式与首位本福特法则偏置。
5. **`arr_prime5` (百内质数集偏序探针)**：在 1 到 100 之间的 25 个质数中任意挑选 5 个。揭示算术子集的高阶记忆吸引子分布。

**扩展诊断探针（`ALL_PROBES` 全量探针集）：**
6. **`arr_dice6` (六面骰子独立掷点探针)**：连续投掷 6 面骰子 6 次，测度均匀度与相邻点数回避倾向。
7. **`arr_color5` (彩虹七色有限集探针)**：在七种标准颜色中随机挑选 5 次。挖掘多项分类词汇的固有次序偏好。
8. **`arr_perm5` (全排列置换探针)**：对 $[1, 2, 3, 4, 5]$ 进行随机置乱（120 种全排列）。衡量逆序数分布与不动点概率。
9. **`arr_grid_walk6` (二维网格随机游走探针)**：生成 6 步二维平面方向序列，检测原点闭合偏好与长程自回归对称性。
10. **`arr_coin10` (十枚硬币抛掷探针)**：连续抛掷 10 次硬币的正反面序列。检测伯努利分布的交替率与赌徒谬误倾向。
11. **`arr_bit8` (八位比特微观游程探针)**：生成 8 个二进制位 [0, 1] 的比特数组。捕捉微观连续比特位游程与汉明重量偏置。
12. **`arr_rps5` (博弈论剪刀石头布探针)**：随机进行 5 局石头剪刀布。揭示模型对非传递博弈选择的马尔可夫转移偏置。

---

## 🚀 快速上手 (Quickstart)

### 方式一：Docker 容器一键启动（最便捷）

直接拉取并运行官方构建的多架构预编译镜像：
```bash
docker run -d -p 8008:8000 --name statllm ghcr.io/mcocdaa/statllm:latest
```

或通过代码仓库 Docker Compose 本地编排：
```bash
# 1. 克隆代码仓库
git clone https://github.com/mcocdaa/StatLLM.git
cd StatLLM

# 2. 一键启动服务
docker compose up -d
```
在浏览器打开 **`http://localhost:8008`** 即可使用。

### 方式二：本地 Python 环境启动

```bash
# 创建并激活虚拟环境
python3 -m venv .venv
source .venv/bin/activate

# 安装依赖及本地包
pip install -r requirements.txt
pip install -e .

# 运行单元测试
pytest -v tests/

# 启动 Web 服务 (指定端口 8008)
statllm serve --port 8008
```

---

## 💻 命令行 CLI 用法

```bash
# 查看当前版本号
statllm --version

# 查看题库列表与标准 Prompt（支持 --json 结构化输出）
statllm probes
statllm probes --json

# 查看数据库 13 款活跃模型样本量与统计分布
statllm stats

# 命令行直接评测（附加 --json 输出结构化结果）
statllm eval --probe arr_int5 "[42, 17, 88, 5, 73]"
statllm eval --probe arr_int5 "[42, 17, 88, 5, 73]" --json
```

---

## 🌐 Web 端核心功能

- **盲测与鉴定实验室**：支持一键复制 Prompt、批量添加题目卡片、同题多次追加。
- **森林图不确定性分析**：展示非参数块状 Bootstrap 68%（`[16%, 84%]`）核心区间与 95%（`[2.5%, 97.5%]`）全幅区间，带详细数值 Hover 提示。
- **2D PCA 聚类散点图**：直观展示 13 款模型在高维多探针 Hellinger 空间的 Bootstrap 质心云团（无偏样本协方差屏幕空间 95% 椭圆），并以中性子空间“★ 您当前测试点”无循环偏置定位。
- **智能数据量诊断卡片**：实时量化样本量不足对置信区间的扩张影响，并建议精准收窄幅度。
- **纯净双语无缝切换**：中文与英文模式经过 Playwright 自动化测试严格审查，实现 0 字符污染。

---

## 🔒 隐私与开源安全保障

- **零密钥提交**：代码库经过多层自动化深度扫描，绝对不包含任何明文 API Key。
- **配置示例化**：如需运行扩充评测脚本，请将 [`.env.example`](.env.example) 复制为 `.env` 并填入个人私有 Key（已在 `.gitignore` 彻底忽略）。
- 漏洞报告与披露规范请参阅 [SECURITY.md](SECURITY.md)。

---

## 📄 开源许可证与引用

本项目遵循 [MIT License](LICENSE)。

```bibtex
@software{statllm2026,
  title = {StatLLM: Black-Box Statistical Large Language Model Fingerprinting & Attribution},
  author = {mcocdaa},
  year = {2026},
  url = {https://github.com/mcocdaa/StatLLM}
}
```
