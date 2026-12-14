# StatLLM — Instructions for AI Coding Agents

面向在 **StatLLM** 仓库协作的 AI Coding Agent（`CLAUDE.md` 为本文件的相对软链）。人类开发者文档请参阅 [README.md](README.md)、[README_CN.md](README_CN.md) 与 [CONTRIBUTING.md](CONTRIBUTING.md)。

---

## 1. Mission & Non-Negotiable Invariants (核心定位与硬不变量)

StatLLM 是**黑盒大语言模型统计指纹与归因框架**：仅依赖公开 Prompt 与离散数组文本解析（零权重/Logprobs 假定），结合单元级精确保概率因子分解、序列级复合伪对数似然、LOO-CV 标量对数线性池化、双基线（$H_0 + H_{\text{pop}}$）开域 OOD 诊断与分层块状 Bootstrap 置信区间完成溯源。

1. **Zero-Synthetic Empirical & Strict `statllm.db` Preservation Invariant**：
   - `statllm.db` 收录的基准样本必须 100% 源自真实 API 物理调用，**严禁**向其写入合成/虚构样本。
   - **日常重构、单元测试与 i18n 审计严禁修改、覆盖或写入 `statllm.db`**；所有测试与 `scripts/audit_i18n.py` 必须使用隔离的临时 SQLite 数据库（并在非采样任务前后核对 `sha256sum statllm.db` 零变更）。
2. **Mathematical Single-Source-of-Truth Invariant**：
   - 概率常数（$\beta=0.25$、$\lambda=0.50$、$\beta_{\text{ex}}=0.02$）与精确组合 $H_0$ 仅定义于 `statllm/likelihood.py`；校准权重范围（$w_p \in [0.15, 1.50]$）与四项复合目标仅定义于 `statllm/pooling.py`；分层块状 Bootstrap 与经验底库方差下界启发式仅定义于 `statllm/uncertainty.py`。
   - 任何公式或算法改动必须同步更新 `web/static/methodology_i18n.js`、`README.md`、`README_CN.md` 及 `tests/test_math_invariants.py`。
3. **Strict Bilingual Separation Invariant**：
   - 学术方法论双语文案统一维护于 `web/static/methodology_i18n.js`（勿在 `index.html` 与 `app.js` 重复抄写）。
   - `lang=en` 下严禁出现任何中文字符泄露，UI 改动后必须通过 `./.venv/bin/python scripts/audit_i18n.py`（退出码 `0`）。
4. **Zero Secret & Host-Path Leakage Invariant**：
   - 严禁硬编码 API Key（统一通过环境变量 `OPENROUTER_KEY` 或 gitignored `.env` 读取）。
   - Git 追踪文件严禁包含宿主机绝对路径（`/home/`、`/Users/`、`C:\Users\`、`C:\ALLFileDir`）。
5. **SQLite WAL Checkpoint Invariant (仅实测采样写入后)**：
   - 仅当经授权通过 `scripts/collect.py` 向目标库写入真实 API 样本后，必须执行 `db.checkpoint_wal()`（`PRAGMA wal_checkpoint(TRUNCATE)`）并重新拟合 `ClusterProjector(db).fit()`。
6. **Explicit Authorization for Push, Tags & Releases**：
   - 严禁擅自执行 `git push`、打 Git Tag 或创建 GitHub Release；仅在人类明确指示时操作。

---

## 2. Repository Layout (当前模块地图)

```text
StatLLM/
├── statllm/
│   ├── probes.py          # ArrayProbe 基类、12 项全量探针 (ALL_PROBES) 与 5 项核心探针 (PROBES)
│   ├── database.py        # SQLite 加权样本库与预聚合 token_counts / probe_matrices
│   ├── likelihood.py      # 单元级 Dirichlet (β=0.25) / 3层 big5 / S_5 / CVC 似然与精确组合 H0
│   ├── pooling.py         # LOO-CV 标量对数线性池化 (w_p ∈ [0.15, 1.50]) 与 H_pop OOD 诊断
│   ├── uncertainty.py     # 分层轮次级 B=800 块状 Bootstrap、启发式底库下界与 Sigmoid-Jacobian 建议
│   ├── engine.py          # LikelihoodEvaluator 外观编排层与向后兼容重导出
│   ├── matrix.py          # 权重感知 LOO 两两概率优势矩阵与 K-不变 2-class MDI
│   ├── stability_data.py  # 预计算的 LOO-CV 探针权重与两两下尾稳定度矩阵
│   ├── cluster.py         # Hellinger 单位球中性子空间 2D PCA 投影器（严禁后验循环收缩）
│   ├── perturbations.py   # 多轴扰动引擎与分层温度网格 T ∈ [0.40, 1.10]
│   ├── archive.py         # ZIP 归档导出/校验/导入
│   ├── seed_data.py       # 仅供临时测试数据库使用的合成夹具（CLI 需 --force）
│   └── cli.py             # statllm CLI (probes / stats / eval / serve / seed)
├── web/
│   ├── app.py             # FastAPI REST 路由与校验层
│   └── static/            # index.html、app.js、methodology_i18n.js（方法论单一源）、style.css
├── scripts/
│   ├── collect.py         # 统一参数化真实 API 采样 CLI（支持 --dry-run / --config / 余额熔断）
│   ├── audit_i18n.py      # Playwright 端到端双语纯净性门禁（默认临时库离线自启，不碰 statllm.db）
│   ├── build_stability_data.py  # LOO-CV 四项复合目标校准权重与稳定度矩阵生成器
│   └── precompute_matrices.py   # 预计算 probe_matrices 表缓存
└── tests/                 # test_engine, test_math_invariants, test_matrix, test_cluster, test_probes, test_web_app
```

---

## 3. Essential Verification Commands (必跑验证命令)

```bash
# 1. 全量单元与数学不变量测试（纯临时库，零修改 statllm.db）
./.venv/bin/pytest -v tests/

# 2. Playwright 双语纯净性端到端审计（自动启临时库服务，零修改 statllm.db）
./.venv/bin/python scripts/audit_i18n.py

# 3. 核验 statllm.db 只读完整性与 SHA-256 未变更
sha256sum statllm.db
./.venv/bin/python -c "
import sqlite3
conn = sqlite3.connect('file:statllm.db?mode=ro', uri=True)
assert conn.execute('PRAGMA quick_check;').fetchall() == [('ok',)]
print('samples:', conn.execute('SELECT COUNT(*) FROM samples').fetchone()[0],
      'models:', conn.execute('SELECT COUNT(*) FROM models').fetchone()[0])
"

# 4. 校验统一采集 CLI 干跑计划（只读不发请求）
./.venv/bin/python scripts/collect.py --models Grok-4.7 --probes core --rounds 2 --dry-run --json
```

---

## 4. Inference Architecture (推断流水线)

```mermaid
flowchart TD
    Query["用户多轮探针回答"] --> Parse["ArrayProbe 解析与去重检测 (probes.py)"]
    Parse --> Score["单元级精确保概率 + 序列级复合伪对数似然 (likelihood.py)"]
    DB[("SQLite 指纹库 (statllm.db)")] --> Score

    Score --> Pool["LOO-CV 标量对数线性池化 w_p ∈ [0.15,1.50] (pooling.py)"]
    Score --> Fit["精确组合 H0 独立吻合度 σ(2.5·δ̄)"]
    Score --> OOD["H_pop 通用大模型背景特异度 OOD 判别 (pooling.py)"]
    Score --> Boot["分层轮次级 B=800 块状 Bootstrap + 启发式底库方差下界 (uncertainty.py)"]
    Boot --> Adv["Sigmoid-Jacobian 样本量收窄建议"]

    Parse --> PCA["Hellinger 中性子空间 2D PCA (cluster.py)"]
    PCA --> Canvas["屏幕空间无偏协方差 Bootstrap 质心椭圆"]
```

---

## 5. Extension Workflows (扩展操作规程)

### 5.1 接入新模型（需真实 API 密钥）
1. 在独立 JSON 配置中声明模型元数据（`name`, `display_name`, `provider`, `color`, `channel`, `model_id`）。
2. 先执行 `scripts/collect.py --config <cfg.json> --probes all --target-per-probe 41 --dry-run` 核对计划；确认后再真实采样（自动使用 `statllm/perturbations.py` 多轴扰动与分层温度网格 $T \in [0.40, 1.10]$，并自动执行 WAL checkpoint 与 PCA 重拟合）。
3. 视需要运行 `scripts/precompute_matrices.py` 与 `scripts/build_stability_data.py`，最后运行全量 `pytest` 与 `audit_i18n.py`。

### 5.2 扩展新离散数学探针
1. 在 `statllm/probes.py` 中继承 **`ArrayProbe`**，实现 `_parse_elements` / `parse`，并在 `compute_probe_traits`、`extract_token_features` 及 `ALL_PROBES`（以及必要时的 `PROBES`）中注册。
2. 在 `statllm/likelihood.py` 更新 `EXACT_PROBE_VOCAB_SIZES`、精确组合 $H_0$ 规则（若有结构特征），并在 `tests/test_math_invariants.py` 与 `tests/test_probes.py` 增补解析与组合恒等式单测。
3. 在 `web/static/app.js` 的 `PROBE_I18N` 中同步添加中英文标签，并通过 `scripts/audit_i18n.py`。
