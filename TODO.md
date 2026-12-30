# Gloam AI 化 TODO

目标：把 gloam 从"日志分析脚本语言"往 AI 方向推进。核心原则是 **确定性内核 + 可选 AI 能力**——不把模型调用写进语言核心，AI 相关能力以可选标准库/外部工具的形式提供。

三个层次：
- **A. 面向 AI 作者**：让 LLM 更容易写对 gloam、更容易自我纠错（设计约束，优先做）
- **B. 语言内置 AI 能力**：`ai.ask` / `ai.extract` / `ai.judge` 等可选模块（主攻）
- **C. AI 基础设施的胶水与验证层**：与 Vesper 生态打通，做 MCP 工具、沙箱执行、eval、训练验证（主攻，最有差异化）

---

# 成长型语言与 gloam-ai 模块

**需求**：把 gloam 做成"成长型语言"——调用 AI 时自己也能成长，但成长必须是**经过验证、可回滚的资产持续积累**，而不是运行时随意改写自己。原则：**AI 提出 → 编译器和测试把关 → 技能沉淀 → 下次优先复用 → 失败反例回流训练**。

**代码位置**：`gloam-ai/`（workspace 成员 crate，零依赖），CLI 入口 `gloam skills ...`。

## 成长四层

| 层次 | 含义 | 可行性 | 状态 |
| --- | --- | --- | --- |
| **L1 技能积累** | AI 写的脚本沉淀为带类型、测试、能力清单的可复用模块 | ✅ 完全可行 | 技能库/缓存/溯源/CLI 已落地 |
| **L2 AI 蒸馏** | 反复调用的 `ai.extract`/`ai.classify` 固化为确定性代码，AI 只做兜底 | ⚠️ 窄任务可行，需留出集验证 | 晋升规则已实现，归纳器待做 |
| **L3 语言扩展** | 用 gloam 自身写库/宏/DSL 生长新能力（不改语法、不改编译器） | ✅ 可行 | 靠 `macro` + 包 |
| **L4 模型进化** | 修复语料、技能、失败样例回流训练 Vesper，benchmark 门禁 | ✅ 可行，必须离线 | 依赖 P3 |

**红线**：未验证不入库；AI 永远是可选效果；一切可回滚（源码哈希 / 模型版本 / prompt 版本 / 缓存）；提示注入隔离；不运行时自改编译器/语法。

## gloam-ai 模块实现清单

- [x] workspace 成员 crate `gloam-ai/`（零依赖，不引入外部库，`gloam` 仍是单文件 exe）
- [x] `gloam-ai/src/skill.rs`：`Skill` / `SkillStatus`（draft / verified / reviewed）/ `SkillStore`
  - 目录 `.gloam/skills/<name>.glm` + `<name>.json`；save / load / list / verify（源码哈希漂移检测）/ promote / remove / search
  - 技能名同时是文件名和未来模块名：仅小写字母、数字、`_`
- [x] `gloam-ai/src/provenance.rs`：`Provenance`（model / prompt_version / generated_at / source_hash / origin=ai|human|learned）
- [x] `gloam-ai/src/cache.rs`：`AiCache`（`.gloam/ai-cache/`，key = 模型 + prompt 版本 + prompt + 输入，支持录制/回放）
- [x] `gloam-ai/src/distill.rs`：`Specialization` 晋升规则（留出集 ≥ 20 且通过率 ≥ 0.95 才允许升级为确定性实现）
- [x] `gloam-ai/src/growth.rs`：`GrowthMetrics`（`.gloam/growth.json`；覆盖率 / AI 调用比 / 一次通过率 / 缓存命中率）
- [x] `gloam-ai/src/provider.rs`：`Provider` trait + `VesperProvider`（OpenAI 兼容 `/chat/completions`，默认 `http://127.0.0.1:8000/v1`，纯 HTTP 传输，HTTPS 需本地代理）
- [x] `gloam-ai/src/json.rs`：零依赖最小 JSON 解析/序列化
- [x] CLI：`gloam skills list | show <name> | verify <name> | remove <name>`；`.gitignore` 忽略 `.gloam/`
- [ ] 技能入库前自动跑 `gloam check` + spec（把 `gloam-lang` 接入 `gloam-ai` 的保存流程）
- [ ] `gloam do`：自然语言 → 生成脚本 + spec → check → 沙箱运行 → 自动修复 → 保存为技能
- [ ] 技能检索优先：任务先查技能库（当前 `search` 为子串匹配，后续接 `std/vec` 向量检索），命中则直接复用不调 AI
- [ ] 技能调用/复用 API：把技能作为带类型模块加载进脚本（`import "skills/xxx.glm"` 或自动导出工具 schema）
- [ ] L2 归纳器：录制 `ai.*` 输入输出 → 规则/`match` 模板归纳 → 留出集验证 → 晋升为 `learned` 技能（保留 AI 兜底与一键撤销）
- [ ] 失败反例库：judge 失败自动最小化并固化为确定性回归用例
- [ ] 成长指标接入 `gloam do` / 运行时并写入 `GrowthMetrics`
- [ ] `gloam skills` 扩展到 `promote` / `search` / `stats`；`gloam skills verify --all`
- [ ] 将技能库与 Vesper 训练流水线打通（成功技能 → 工具调用 SFT 数据；修复轨迹 → 修复语料）

---

## P0 — 面向 LLM 的基础设施（先做，成本最低）

- [ ] **结构化诊断**：`gloam check --json` / `gloam run --json`
  - 输出 `{code, kind, message, file, line, col, end, help, trace}`
  - 涉及：`src/error.rs`、`src/main.rs`
- [ ] **稳定错误码**：每条错误带 `E_TYPE_BINOP` 之类的码，便于 Agent 分支处理
  - 涉及：`src/error.rs`
- [ ] **"did you mean" 建议**：未定义变量/字段名/未知类型时给出最接近的候选
  - 涉及：`src/types.rs`、`src/resolve.rs`
- [ ] **LLM 精简文档**：`llms.txt` 或 `docs/LLM_GUIDE.md`（语法速查 + 内置函数一行签名 + 常见任务示例，保持短小完整）
- [ ] **`gloam doc`**：`gloam doc --json` 从 `src/builtins.rs` 的 `NATIVES` 自动导出函数签名，避免文档与实现漂移
- [ ] **`gloam fmt`**：规范化格式，减少 LLM 生成代码的 token 抖动和 diff 噪音

## P1 — 系统能力与安全执行（LLM 生成代码的前提）

- [ ] **沙箱模式**：`gloam --sandbox`
  - 限制可读目录、禁止写文件、禁止进程执行、CPU/内存/时间上限、默认离线
  - 涉及：`src/main.rs`、`src/lib.rs`、`src/builtins.rs`
- [ ] **gloam-mcp**：stdio JSON-RPC MCP 服务（参考 Vesper 的 `vesper-mcp.rs`）
  - tools：`gloam_check`、`gloam_run`（走沙箱）、`gloam_repl`（持久会话）
  - resources：语言参考 / 示例脚本；prompts："写 gloam 脚本"模板
  - 新增：`src/bin/gloam-mcp.rs`
- [ ] **常用系统内置函数**：`env()`、当前时间/日期格式化、目录列举、`fail` 之外的结构化错误、正则
  - 涉及：`src/builtins.rs`（`NATIVES` + `check_call` 类型规则）

## P2 — 可选 `std/ai` 模块

- [ ] **模块与配置**：`import "std/ai";`，`gloam.toml` 增加 `[ai]` 配置（provider / base_url / model / api_key 环境变量）
  - 兼容 Vesper：`base_url = "http://127.0.0.1:8000/v1"`
- [ ] **基础调用**：`ai.ask(prompt)`、`ai.classify(text, labels: [...])`
- [ ] **类型驱动结构化抽取**：`ai.extract(text, schema: Incident) -> Incident`
  - `struct` / `enum` 生成 JSON Schema；模型返回后按 gloam 类型校验
  - 涉及：`src/types.rs`、`src/value.rs`、新 `ai` 模块
- [ ] **工具调用**：`ai.agent(goal, tools: [fn ...])`，把 gloam 函数暴露成工具
- [ ] **可复现缓存**：AI 响应录制到 `.gloam/ai-cache/`，`--offline` 只读缓存不联网
- [ ] **超时 / 重试 / token 上限 / 流式输出**，错误区分"模型返回格式不对"与"网络失败"
- [ ] **测试断言**：`expect ai.judge("...", reply)` 模糊断言（确定性断言继续用 `expect timeline`）

## P3 — 与 Vesper 生态打通

- [ ] **Vesper 调用 gloam 做日志分析**：通过 MCP 工具，在 10 万行日志里精确抽取/断言，而不是让模型猜
- [ ] **eval / 数据处理脚本**：JSONL 数据集读取 → 批量提示 → 结构化抽取 → 断言统计 → 报告；放在 `examples/` 或 `evals/`
- [ ] **`expect trajectory`**：类似 `expect timeline`，断言 Agent 的步骤序列
- [ ] **verifier-in-the-loop 训练**：`gloam check --json` + 测试集作为程序正确性信号，复用 Vesper 的 `gen_agent_sft.py` / `eval_agent.py` / `tool_sft_train.py` 模式
- [ ] **任务集与评测基准**：扩展 `examples/` 为「任务 + 预期输出」，同时服务 `gloam-mcp` 和 Vesper

---

## 不做 / 避免

- 不把 AI 调用写进核心语法或默认内置（破坏确定性、离线、缓存可复现、成本与密钥安全）
- 不做"自然语言直接当代码"的语法糖
- 不把"给语言加个 `ask()`"当终点——差异在类型驱动抽取 + 可复现缓存 + 沙箱 + 与 Vesper 的 MCP 闭环

---

# 补充想法（第二批）

## S1 — 语言语义层：让 AI 行为可被类型系统约束

- [ ] **效果 / 能力标注**：函数签名标注 `pure` / `with net` / `with ai`；默认 pure，AI 调用必须显式标注
  - 可静态检查（纯函数里调 AI 报错）、按效果授权沙箱、让模型看清副作用
- [ ] **`secret` 类型**：`secret("OPENAI_API_KEY")` 不能 `print`、不能拼进 f-string、报错时不泄漏
- [ ] **污点标记 taint**：日志/网页/AI 输出为 tainted；进入 `ai.ask` 只能作数据块插入（防提示注入），进入 `write_file` 等需显式 `trust(...)`
- [ ] **类型化空洞 `??`**：`fn f(x: str) -> Incident => ??`
  - `gloam check --holes --json` 输出空洞的期望类型、可用变量、上下文，供 LLM/人补全
- [ ] **结构化值模式匹配**：`match` 支持对 JSON/嵌套结构的解构（`{kind: "error", service: name}`、`[first, ..rest]`），配合带负载 enum
- [ ] **命名参数 / 默认值**：`ai.extract(text, schema: Incident, temperature: 0.0)` 减少顺序错误
- [ ] **管道操作符 `|>`**：`read_lines(p) |> map(from_json) |> filter(fn(x) => x.score > 0.8) |> len()`

## S2 — 编译器 / 运行时作为反馈器

- [ ] **一次报全部错误**：类型检查不再遇错即停，输出全部诊断
- [ ] **最小修复建议 + `gloam check --fix`**：did you mean、补分号、类型转换建议，可机械修复的直接改写
- [ ] **失败现场转储**：`gloam run --json --on-error dump` 输出出错语句的局部变量、栈帧、最近 N 步调用
- [ ] **轨迹记录与回放**：`--trace trace.jsonl` 记录内置调用与 AI 调用，`gloam replay` 精确复现
- [ ] **`gloam outline`**：输出签名 + 结构 + 行号的压缩摘要，给 LLM 当上下文省 token
- [ ] **`gloam repl --json`**：逐条输入返回 `{stdout, value, type, error}`，供 Agent 分步试跑/检查变量

## S3 — Agent 交互模式

- [ ] **`gloam do "<自然语言任务>"`**：任务 → 生成脚本（Vesper/远端模型）→ `check` → 沙箱运行 → 失败带诊断自动修复重试 → 返回结果与最终脚本（可 `--save`）
- [ ] **模块即工具集**：带类型注解的模块自动导出 Agent 工具 schema（`fn` 签名 + `struct`/`enum` → JSON Schema），`ai.agent(goal, tools: mod)` 直接用
- [ ] **声明式契约测试块**：
  ```
  spec "提取结果必须包含服务名和毫秒数" {
      let inc = extract_incident(sample);
      check inc.service != "" && inc.ms > 0ms;   // 确定性检查
      judge "根因描述与日志一致";                 // 模糊检查，仅测试期，离线模式拒绝
  }
  ```

## S4 — 可复现、成本与安全

- [ ] **注入式时钟与随机源**：`now()` / 随机数在测试/回放时由运行时注入
- [ ] **预算块**：`with budget tokens: 20000, cost: 0.05 { ... }` 与 `--budget`，超限立即失败并报告各调用花费
- [ ] **版本化 prompt 模板**：`prompt Explain = "..." with {log: str}`，编译期检查占位符；模型版本与模板一起进缓存 key
- [ ] **置信度 / 弃权**：`ai.extract` 可返回置信度或 `nil`，`require(conf > 0.8)` 才继续
- [ ] **多数投票 / 一致性**：`ai.vote(prompt, n: 3)` / `ai.consensus`
- [ ] **能力清单**：`gloam.toml` 的 `[capabilities]`（`fs.read = ["logs/**"]`, `net = false`, `ai = true`），沙箱按清单授权

## S5 — AI 数据处理标准库扩展

- [ ] `std/csv`、`std/jsonl`（流式读写数据集）
- [ ] `std/md`（Markdown 解析，适合 RAG/文档任务）
- [ ] `std/vec`：`embed(text)` + 内存向量检索（`nearest`、余弦相似度），接 Vesper 知识库做本地 RAG
- [ ] `std/dataset`：`split(train/val)`、`map/filter`、统计报告
- [ ] `std/eval`：用例集 + 断言 + 通过率统计，写一次 eval 脚本对比不同模型/prompt
- [ ] `std/http`：可选网络能力，配合能力清单控制

## S6 — 训练闭环

- [ ] **语法约束解码**：把 gloam 语法导出为 CFG/GBNF，让 Vesper 本地 1.5B 模型在解码时受 gloam 语法约束，保证可解析，再靠 `check` 修语义
- [ ] **修复语料**：自动收集 `(错误脚本, 诊断, 修复后脚本)` 三元组（编译器+测试是免费标注器），用于 SFT 与 `gloam repair` 基准
- [ ] **从真实日志自动出题**：日志 + `expect timeline`/断言 → 任务与测试；模型生成脚本、编译器与测试判分，形成 RL/偏好数据环境

## 优先级（如果只挑三个）

1. **效果/能力标注 + `secret`/taint 类型** —— 把 AI 脚本的安全与确定性做进类型系统
2. **类型化空洞 `??` + 全量错误带修复建议** —— 把编译器和 LLM 的协作界面做细
3. **语法约束解码 + 修复语料** —— 让 Vesper 小模型稳定产出 gloam，再用检查/测试反向验证

## 相关文件

- 语言核心：`src/lexer.rs`、`src/parser.rs`、`src/ast.rs`、`src/types.rs`、`src/resolve.rs`、`src/compile.rs`、`src/vm.rs`、`src/interp.rs`
- 内置函数：`src/builtins.rs`（`NATIVES`、`check_call`、文档表）
- CLI：`src/main.rs`
- 文档：`README.md`、`MANUAL.md`
- 示例：`examples/`
