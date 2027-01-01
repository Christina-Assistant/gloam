# Gloam AI 化 TODO

目标：把 gloam 从"日志分析脚本语言"往 AI 方向推进。核心原则是 **确定性内核 + 可选 AI 能力**——不把模型调用写进语言核心，AI 相关能力以可选标准库/外部工具的形式提供。

三个层次：
- **A. 面向 AI 作者**：让 LLM 更容易写对 gloam、更容易自我纠错（设计约束，优先做）
- **B. 语言内置 AI 能力**：`ai.ask` / `ai.extract` / `ai.judge` 等可选模块（主攻）
- **C. AI 基础设施的胶水与验证层**：与 Vesper 生态打通，做 MCP 工具、沙箱执行、eval、训练验证（主攻，最有差异化）

---

# 通用化路线：从「日志分析脚本」到「通用脚本语言」

**需求**：gloam 不应该只为分析日志和做启动检查而存在。保留单文件、零依赖、渐进类型、确定性内核这些特点，把语言和标准库补成能写**运维自动化、数据处理、配置生成、CLI 小工具、API 集成**等日常脚本的通用语言。

**原则**：
- 核心语法保持小：新能力优先放进标准库模块（`std/*`），不往核心堆关键字
- 不追求替代 Python / JS / Go：定位是「比 shell 规范、比 Python 轻、能单文件分发」的胶水脚本语言
- 日志分析是第一个杀手级场景，不是唯一场景：`match` 模板、`duration`、`expect timeline` 保持一等能力，不退化
- 标准库同样受能力清单约束（与下文 P1 沙箱、S1 效果标注统一）：文件系统、进程、网络按模块授权

## 现状缺口（对照通用脚本需求）

| 领域 | 现状 | 需要 |
| --- | --- | --- |
| 字符串 | `split`/`trim`/`replace`/`starts_with`/`contains` | 切片、`ends_with`、大小写、`find`/`index_of`、`join`、字符码、正则 |
| 集合 | `push`/`pop`/`keys`/`sort`/`sum`/`avg`/`min`/`max`/`map`/`filter`/`reduce` | 删键、`values`/`entries`、切片 `xs[1..3]`、去重、`zip`/`enumerate`、比较器排序 |
| 数值 | `int`/`float` 四则与取模、`to_int`/`to_float` | 位运算、`abs`/`floor`/`ceil`/`round`/`sqrt`/`pow` |
| 时间 | 只有 `duration`（ms/s/min/h） | `datetime` 值、当前时间、`sleep`、解析/格式化、时区 |
| 文件 | `read_lines`/`write_file`/`append_file` | 列目录/递归遍历、存在性与 stat、mkdir/rm/rename/copy、路径拼接、二进制读写 |
| 系统 | 只有 `args()` | `env`、退出码、stdin 读取、cwd、受控执行子进程 |
| 数据格式 | `to_json`/`from_json` | CSV/TSV、JSONL、TOML/YAML 读取、压缩包 |
| 网络 | 无（`gloam fetch` 除外） | 可选 `std/http` 客户端与最小服务端，受能力清单控制 |
| 错误处理 | `try`/`catch e`（字符串） | 结构化错误、`defer`/`finally`、自定义错误 |
| 模块 | 文件级 `import` + `gloam.toml` 依赖 | 命名空间模块、`std/*` 标准库、语义化版本约束 |
| 工具链 | `run`/`check`/`repl`/`fetch` | `fmt`、`test`、`doc`、`new` 脚手架、包索引、LSP/编辑器支持 |

## 阶段 v0.3 — 让日常脚本写得动（语言核心）

- [x] **字符串补全**：`s[i..j]` 切片、`ends_with`、`upper`/`lower`、`find`/`index_of`、`join(xs, sep)`、`chars(s)`、`repeat`、`ord`/`chr`（`pad` 待补）
- [x] **正则**：`std/regex` 模块（`is_match`/`find`/`find_all`/`replace`/`split`，派克 VM 线性时间，无回溯爆炸），不放进核心语法
- [x] **集合补全**：`delete(m, k)`、`values(m)`、`entries(m)`、列表切片 `xs[1..3]`、`concat`、`unique`、`zip`、`enumerate`、`sort_by(xs, cmp)`
- [x] **数学内置**：`abs`、`floor`、`ceil`、`round`、`sqrt`、`pow`，位运算 `& | ^ << >>`
- [x] **`datetime` 类型**：像 `duration` 一样独立于数字；`now()`、`parse_time`/`format_time`、`sleep(d)`（`duration` 增加 `us`/`day` 待补）
- [x] **命名参数与默认值**：`fn serve(port: int = 8080, host: str = "127.0.0.1")`（`struct` 构造与 `std/*` 模块的 Gloam 包装函数同样支持命名参数；原生内置函数不支持）
- [x] **管道操作符 `|>`**：`read_lines(p) |> filter(fn(l) => l.contains("ERROR")) |> len()`
- [x] **结构化 `match`**：在现有日志行模板之外支持值模式：字面量、列表 `[first, ..rest]`、字典/struct 解构、带负载 enum（穷尽性检查；守卫/或模式待做）
- [ ] **资源释放**：`defer { ... }` 或 `try ... finally`，保证文件句柄等在出错时也关闭
- [ ] **流式读取**：`for line in file_lines(path)`（或迭代器协议），大文件不再整份读入内存
- [ ] **错误信息更友好**：未定义键/索引/越界统一带代码位置与候选建议（与 P0 错误码共用）

## 阶段 v0.4 — 标准库成形（`std/*`）

标准库以 `.glm` 源码或轻量 Rust 内置随二进制分发，不联网、不引入外部依赖；能力清单可审计。

- [ ] `std/fs`：`list_dir`、`walk`（递归 + glob）、`exists`、`stat`（大小/修改时间）、`mkdir`、`remove`、`rename`、`copy`、`path_join`/`basename`/`dirname`/`ext`
- [ ] `std/os`：`env(name)`、`env_all()`、`set_exit_code`、`cwd()`、`read_stdin()`、`exec(cmd, args)` 返回 `{code, stdout, stderr}`（沙箱下默认禁用，需授权）
- [ ] `std/time`：配合 `datetime` 的解析/格式化/时区
- [ ] `std/csv` / `std/jsonl`：带表头解析为 struct 列表、流式行读写
- [ ] `std/encoding`：base64、hex、URL encode/decode、sha256、gzip 压缩解压
- [ ] `std/rand`：`rand_int`/`rand_float`/`shuffle`，支持显式种子（与 S4 注入式随机源统一）
- [ ] `std/http`：`http.get`/`http.post`（JSON 请求体）+ 最小 `http.serve`；受能力清单、`--offline` 与超时/重试约束
- [ ] `std/cli`：`flag("--port", default: 8080)`、位置参数、自动 `--help`
- [ ] `std/toml`：读取 `gloam.toml` 同款语法，脚本可读自己的配置
- [ ] `std/log`：文本 / JSON 行结构化输出
- [ ] `std/test`：`test "名字" { ... assert(...) }` 与 `expect` 风格断言，跑在 `gloam test`
- [ ] 标准库清单与 `gloam doc --json` 对接，自动生成文档避免漂移

## 阶段 v0.5 — 工具链与生态

- [ ] **`gloam fmt`**：统一格式，减少 diff 噪音（与 P0 同项，通用化后优先级提高）
- [ ] **`gloam test`**：跑 `*_test.glm`，输出通过/失败统计；可选 `--filter`、`--json`
- [ ] **`gloam new <模板>`**：`script` / `cli` / `lib` 项目脚手架（含 `gloam.toml`、示例、测试）
- [ ] **包管理增强**：语义化版本约束、本地 registry 索引；或明确只支持 git 仓库 + lock，保持简单
- [ ] **LSP**：补全、跳转、诊断、格式化；提供 VS Code 扩展与 TextMate 语法高亮
- [ ] **调试**：`gloam --inspect` 断点/单步（基于 VM 指令到源码位置的映射），至少支持出错时查看栈帧和局部变量
- [ ] **任务运行器**：`gloam.toml` 写 `[tasks] build = "..."`，`gloam task build`，覆盖常见 Makefile 场景
- [x] **性能**：循环环境复用、调用快速路径/环境池化、内联算术、AVX2 GEMM（f64/f32）、`nn.f32()`；百万行日志/CSV 已达秒级
- [ ] **并发（后置）**：`spawn` + channel 或 async，等真实需求出现再做，不提前复杂化

## 典型场景示例（补齐 `examples/`）

- [ ] **运维自动化**：批量重命名、按日期归档文件、清理旧文件、汇总多个服务状态
- [ ] **数据处理**：CSV 清洗/去重/分组聚合/生成报表，JSONL 统计分析
- [ ] **配置生成**：模板渲染生成 nginx / k8s / JSON 配置
- [ ] **API 集成**：调 JSON REST API、分页拉取、格式化输出
- [ ] **CLI 小工具**：带参数解析与 `--help` 的小命令（如 `gloam-grep`、`gloam-count`）
- [ ] **集成测试**：起服务 → 等日志/端口（复用 `expect timeline`）→ 发请求 → 断言
- [ ] **日志分析主线保留**：现有三个示例保留，并扩展「多服务启动时序 + 超时报告」

## 明确不做

- 不做通用 Web 框架、ORM、GUI 框架（AI 训练能力见 `gloam-train` 方向）
- 不引入重型运行时依赖，保持单文件 exe、无第三方运行时
- 不在核心语法里堆特殊语法，新能力优先标准库模块
- 不为了「通用」牺牲日志分析体验：`match` 模板、`duration`、`expect timeline` 不退化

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
- [x] 技能入库前自动跑 `gloam check`（`skills add` / `promote` / `distill` / `do --save`）；spec 块尚未实现
- [x] `gloam do`：自然语言 → 生成脚本 → check → 沙箱运行 → 自动修复（3 轮）→ `--save` 保存为 verified 技能（spec 块待做）
- [x] 技能检索优先：`gloam do` 先查技能库，命中且沙箱运行有输出就直接复用不调 AI（子串匹配；向量检索待做）
- [x] 技能调用/复用 API：`import "skills/<name>.glm"` 加载已保存技能（自动导出工具 schema 待做）
- [x] L2 归纳器：录制 `ai.classify`/`ai.extract` 输入输出 → 精确表/关键词规则归纳 → 留出集验证 → 晋升为 `learned` 技能（调用方回退 AI；`skills remove` 撤销）
- [x] 失败反例库：`ai.judge` 判否时按行去空去重最小化并固化到 `.gloam/counterexamples/`，`skills counterexamples` 查看/清空
- [x] 成长指标接入 `gloam do` / 运行时并写入 `GrowthMetrics`（regressions / human_edits 计数器已定义，尚无写入方）
- [x] `gloam skills` 扩展到 `promote` / `search` / `stats` / `distill` / `counterexamples`；`gloam skills verify --all`
- [ ] 将技能库与 Vesper 训练流水线打通（成功技能 → 工具调用 SFT 数据；修复轨迹 → 修复语料）

---

# 训练语言方向（gloam-train）

**需求**：用 gloam 写训练代码去训模型——把 gloam 专门设计为"训练 AI 的语言"。

**定位**：Rust 原生、单文件、渐进类型的 **AI 训练 / 微调 DSL**——gloam 负责描述模型、训练循环、数据、评测和实验，算力交给 Rust 后端（Candle / CUDA）。目标是小模型训练、LoRA 微调与训练编排，**不替代 PyTorch 训练大模型或分布式训练**。

**原则**：VM 只负责调度与求导记录，**逐元素计算不能走解释器**；张量算子整体下沉到 Rust/CUDA。核心 `gloam-lang` 保持轻量：训练能力放在独立 crate（`gloam-train`）或 `std/nn` + candle feature。

## 现状缺口

| 缺口 | 现状 | 需要 |
| --- | --- | --- |
| 数值计算 | 只有标量 `int`/`float` + list/map | 一等公民 **Tensor**：dtype（f16/bf16/f32）+ shape，算子下沉 |
| 自动求导 | 无 | tape 或计算图反向传播；`grad(loss, params)` |
| 类型系统 | 渐进类型 + 槽位解析 | **形状类型** `Tensor[[B, T, D], f32]`、广播检查；动态维用 `any`/符号维 |
| 算子 / 网络层 | 约 30 个字符串/集合内置 | matmul、softmax、layer_norm、attention、embedding、cross_entropy 等；`linear`/`relu` 等层 |
| 优化器 | 无 | AdamW / Muon（算法参考 Vesper `forge/micro_forge.py`） |
| 数据 / 检查点 | 只有 `read_lines` | DataLoader/batch、tokenizer、safetensors 存取、随机种子与确定性 |
| 性能 | 字节码 VM 解释执行 | 张量算子整体下沉（Candle / CUDA），gloam 只构图与调度 |
| 设备 / 并发 | 单线程 | CPU / CUDA 切换；多卡、数据并行后置 |

## 设计蓝图

### 语言层（目标写法示意）

```
import "std/nn";
import "std/train";

struct Config { hidden: int, lr: float, epochs: int }

let data = dataset.csv("iris.csv", label: "species");
let net = nn.sequential([
    nn.linear(4, 32),
    nn.relu(),
    nn.linear(32, 3),
]);

let opt = opt.adamw(net.params(), lr: 1e-3, weight_decay: 0.01);
for epoch in 0..config.epochs {
    for batch in data.batches(64).shuffle(seed: 42) {
        let logits: Tensor[[64, 3], f32] = net(batch.x);
        let loss = nn.cross_entropy(logits, batch.y);
        opt.step(grad(loss, net.params()));
    }
    print(f"epoch {epoch} loss {loss}");
}
```

语言特性清单：

- **Tensor 类型与形状检查**：`Tensor[[B, 4], f32]`，`B` 可为符号维或 `any`；形状不匹配在执行前报 `error[type]`（带 span）
- **可微函数**：`fn forward(x: Tensor) -> Tensor` 由张量算子组合即可微分；`grad(loss, params)` 类似 JAX 的 `grad`
- **设备与 dtype 标注**：`with device: cuda, dtype: bf16 { ... }`，CPU/CUDA 同一份代码
- **确定性训练**：种子、数据顺序、算子确定性开关进配置，可回放
- **效果 / 能力标注**：`with gpu`、`with net`，训练脚本能力清单可审计，适合沙箱运行 AI 生成的训练代码
- **类型化检查点**：`save_safetensors(path, net)` 按参数类型/形状校验，加载不匹配直接报错
- **实验即值**：`run = train(net, data, opt, epochs: 3)` 记录超参、种子、数据哈希、loss 曲线，便于对比复现
- **复用现有语法**：`struct` 定义超参/配置、`match` 处理实验日志、f-string 打印指标

### 运行时架构

```
gloam 源码（训练脚本 / 模型定义）
   │ 编译为字节码 + 张量算子调用
   ▼
gloam VM：调度、自动求导 tape、形状 / 类型检查、标量控制流
   │ 张量算子整体下沉
   ▼
Rust 后端：Candle + CUDA（线代 / 卷积 / attention / 归约）
   ▼
设备（CPU / GPU） · safetensors 检查点 · tokenizer / 数据集
```

- 自动求导两条路线：**tape 式**（算子执行时记录，`grad` 逆序回放，适合原型）→ **计算图/融合**（图优化、内存复用、混合精度，性能路线）
- 与 Vesper 衔接：gloam 写 LoRA 微调 / 小模型训练，Vesper 提供本地推理、权重目录 `C:\Vesper-model`；也可用 Vesper 当教师生成训练数据

## 定位与差异化

对比 Mojo、Triton、JAX、tinygrad、Burn、Candle，gloam 的组合差异：

1. **单文件、零依赖、可嵌入**：一条命令跑训练/微调/评测脚本，不依赖 Python 环境
2. **渐进类型 + 形状检查 + 效果标注**：执行前发现形状错、设备错，适合 AI 生成训练代码
3. **可复现与可审计**：种子、数据哈希、配置/模型版本、trace 回放
4. **与 Vesper 一体**：同一生态里做数据生成、训练、评测、部署推理

## 实施阶段

- [x] **M0 训练编排 DSL**（1～2 周）：不做张量计算，只描述实验（模型结构配置、数据集、超参、评测、checkpoint、调用 Vesper/Python 训练脚本），`gloam train run recipe.glm`
  - 已落地：`import "std/train"`（`train.start/exec/metric/finish/metrics/runs/run`）、`exec`、`read_csv`/`read_jsonl`/`write_jsonl`、`env`/`exists`/`mkdir`/`read_text`、`gloam train run|list`、`examples/train_recipe.glm`；评测/checkpoint 约定由外部脚本约定，暂无专门语法
- [x] **M1 Tensor + autograd 原型**（纯 Rust 实现，未引入 Candle；Candle/CUDA 后置到 M3）
  - 已落地（M1-lite）：`gloam-ai/src/model.rs` 纯 Rust 零依赖 MLP 分类器（ReLU/Tanh、softmax 交叉熵、AdamW、seed 确定性、留出集），`std/train` 的 `train.fit/predict/models/model/weights/layer_weights`，模型存 `.gloam/models/<name>.json`（含权重/超参/指标/数据与配置哈希），`gloam model list|show|params [--json]` 查看模型参数等信息，示例 `examples/train_iris.glm`
  - 已落地（`std/nn`）：`src/tensor.rs` 的 `Tensor` 值（`Value::Tensor`、静态类型 `Tensor`）与隐式计算图反向传播；逐元素 `+ - * /`（NumPy 广播）、一元 `-`、`nn.matmul`、`nn.transpose`、`nn.relu`、`nn.tanh`、`nn.softmax`、`nn.cross_entropy`（类别索引 / one-hot）；`nn.linear`/`nn.sequential`/`nn.forward`/`nn.params`、`nn.grad(loss, params)`、`nn.sgd`/`nn.adamw`/`nn.step`、`nn.table`/`nn.select`/`nn.randperm`、`nn.save`（导出到 `.gloam/models/`，与 `gloam model show|params` 打通）；训练循环由 gloam 脚本自己写，VM 与树遍历后端结果一致；`src/tensor.rs` 单元测试用有限差分对照解析梯度（gradcheck）
  - 已落地（M1+ 深度网络层）：`nn.dropout(p)` 与 `nn.train(model)` / `nn.eval(model)`；`nn.conv2d(in, out, k)`；`nn.gelu` / `nn.flatten`；`nn.layer_norm(d)`、`nn.embedding(vocab, dim)`、`nn.attention(d_model, heads, causal)`（多头自注意力）、`nn.transformer_block(d_model, heads, ff, causal)`（pre-LN + 因果掩码 + GELU FFN）；字符级 tokenizer `nn.tokenizer/encode/decode/save_tokenizer/load_tokenizer`；safetensors 读写 `gloam_ai::safetensors` + `nn.save_safetensors/load_safetensors` + `gloam model export <name> [--out file]`（可按任意层结构保存，F32）
  - 尚未做：形状类型 `Tensor[[B, T, D], f32]`（目前只有 `Tensor` 类型，形状在运行时检查）、对任意 gloam 函数求导的 `grad`（目前按 `std/nn` 算子构图）、Candle/CUDA 后端（M3，需 CUDA 工具链或引入 candle 依赖，本机无 CUDA toolkit）、回归/MSE 等其他损失、RoPE/LoRA/Muon、BPE tokenizer、f16/bf16、`nn` 模块的静态 `check_call` 类型规则（目前运行时检查参数）
- [ ] **M2 小 Transformer 自包含训练**（数月）：LayerNorm / RoPE / Attention / LoRA / AdamW / Muon + tokenizer + safetensors + seed 回放；单 exe 训练 `micro_forge.py` 规模模型
  - 已落地：LayerNorm、多头自注意力（含因果掩码）、Transformer block、Embedding、dropout（train/eval）、字符级 tokenizer、safetensors 存取、seed 确定性；尚未做：RoPE/位置编码、LoRA、Muon、BPE tokenizer、按序列的 next-token 训练工具（reshape/pooling 等便利层）、与 `micro_forge.py` 规模对齐
- [ ] **M3 GPU / 微调**：Candle CUDA 后端、bf16、LoRA 微调小模型（如 Qwen 1.5B adapter），与 Vesper 权重/推理互通
  - 已落地：可选 Cargo feature `cuda`（`cargo build --release --features cuda`，Candle 0.11.1，默认构建仍零依赖）+ `std/gpu` GPU 张量库：`GpuTensor` 值/类型、`from_list/upload/download/dims/value/to_list`、`mm`、`activation(relu/tanh/gelu/softmax)`、`normalize`、`loss`、`view`、`t`、`+ - * /`/一元 `-`/`==` 运算符，RTX 4070 Laptop（CUDA 12.2）实测通过
  - 已落地 GPU 训练：Candle `Var` 可训练参数 + 自动求导；`gpu.set_seed/dense/norm/conv/embed/self_attention/block/drop/set_training/net/fwd/trainable/opt_sgd/opt_adamw/update/score/dataset/batch/perm`；`examples/train_gpu.glm`（MLP，RTX 4070 上 iris 60 轮 loss 1.006→0.012、准确率 100%）、`examples/train_gpu_transformer.glm`（embedding + causal transformer_block + dense，10 步 loss 1.595→0.001）、CNN（conv + flatten + dense）实测通过
  - 尚未做：`std/nn` 层自动路由 GPU、bf16、LoRA、与 Vesper 权重互通
- [ ] **M4 可微编程**：任意 gloam 函数可 `grad`，图优化、混合精度、kernel DSL（研究方向，长期）

各阶段需要落地的改造点：

- [x] `value.rs` / `types.rs`：新增 `Tensor` 值与 `Tensor` 静态类型（`Tensor[[...], dtype]` 形状类型与 dtype 待做）
- [x] `builtins.rs` + `src/tensor.rs` / `src/nn.rs` / `gloam-ai/src/safetensors.rs`：张量算子、卷积/Transformer 层、优化器、数据加载、字符 tokenizer、safetensors 存取
- [x] `interp.rs` / `vm.rs`：算子调度与 autograd 图（两个后端共用 `interp::binary` 与 `tensor` 模块；设备上下文待做）
- [x] 测试：数值梯度对照（`src/tensor.rs` 单元测试，覆盖 conv2d/layer_norm/embedding/gelu/batched_matmul/permute/dropout）、形状/广播错误用例、小模型与 Transformer 块训练、tokenizer、safetensors 往返（`tests/nn.rs`，VM 与树后端逐位一致）

## 风险与不做

- **不替代 PyTorch 训练大模型 / 分布式训练**：kernel 生态、通信库、FSDP/ZeRO 等是团队级投入，不是语言设计能解决的
- **不逐标量解释执行张量运算**：热路径必须下沉到 Candle/CUDA，否则只是玩具
- **不把 GPU 依赖塞进核心**：训练能力放 `gloam-train` / feature，`gloam` 单文件 exe 保持轻量
- **数值正确性优先**：每个算子都要有 `gradcheck` 和混合精度数值稳定性测试
- **AI 生成的训练代码要受控**：沙箱、能力清单、预算、数据/结果可复现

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
- [ ] **常用系统内置函数**：`env()`、当前时间/日期格式化、目录列举、`fail` 之外的结构化错误、正则（`env`/`exec`/`mkdir`/`exists`/`read_csv`/`read_jsonl`/`write_jsonl`/`std/regex` 已加；目录列举待做）
  - 涉及：`src/builtins.rs`（`NATIVES` + `check_call` 类型规则）

## P2 — 可选 `std/ai` 模块

- [x] **模块与配置**：`import "std/ai";`，`gloam.toml` 增加 `[ai]` 配置（base_url / model / api_key_env / temperature / max_tokens / timeout_secs / retries / prompt_version）
  - 兼容 Vesper：`base_url = "http://127.0.0.1:8000/v1"`
- [x] **基础调用**：`ai.ask(prompt)`、`ai.classify(text, labels: [...])`
- [x] **类型驱动结构化抽取**：`ai.extract(text, Incident)`：struct 生成 JSON Schema，模型返回后按字段类型校验
  - `struct` / `enum` 生成 JSON Schema；模型返回后按 gloam 类型校验
  - 涉及：`src/types.rs`、`src/value.rs`、新 `ai` 模块
- [ ] **工具调用**：`ai.agent(goal, tools: [fn ...])`，把 gloam 函数暴露成工具
- [x] **可复现缓存**：AI 响应录制到 `.gloam/ai-cache/`，`--offline` 只读缓存不联网
- [x] **超时 / 重试 / token 上限**，错误区分"模型返回格式不对"与"网络失败"（流式输出待做）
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
- [x] **结构化值模式匹配**：`match` 支持对 JSON/嵌套结构的解构（`{kind: "error", service: name}`、`[first, ..rest]`），配合带负载 enum
- [x] **命名参数 / 默认值**：`ai.extract(text: text, schema: Incident)` 减少顺序错误（`std/ai` 等模块的 Gloam 包装函数已支持）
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
- [ ] **置信度 / 弃权**：`ai.extract` 可返回置信度或 `nil`，`require(conf > 0.8)` 才继续（已加 `ai.vote` 多数投票）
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

## 性能优化（剩余项，2027-01 复盘）

> 已完成：日志模板 DP 匹配 + 模板缓存、`unique`/`join` 原生化、`GEMM` AVX2+FMA（f64/f32）+ 线程、融合 `linear`、`without_grad`/因果 mask 缓存、`for` 循环无闭包时复用作用域、函数调用快速路径 + 环境池化、`nn.f32()` 存储模式、`std/regex` Pike VM。以下为实测仍落后的点，按收益排序。

### Vesper GPT 训练对比记录（Gloam vs Python micro_forge，2027-01-02）

- 同一配置（vocab 48、2 层、dim 48、4 头 / 2 KV 头 GQA、FFN 96、max_seq 80）、22 条问答语料、全量小批量 AdamW + cosine-warmup、100 epoch：
  - loss：Gloam f64 `3.8757 → 0.0586`；Gloam f32 `3.8757 → 0.0585`；Python micro_forge `3.8687 → 0.0597`
  - 8/8 问答输出一致（如 `what is gloam?` → `gloam is a small scripting language.`）
  - 训练耗时：Gloam f64 24.3 s → **9.5 s**（融合算子 + 零拷贝 reshape + 原地 AdamW 后）；Gloam f32 11.85 s → **8.9 s**；Python micro_forge **11.46 s**
  - `ask` 8 问（含启动 + 加载 0.9 MB JSON）：Gloam 0.36 s；Python 仅生成 0.41 s
- 相关文件：`examples/vesper_gpt_lib.glm`、`examples/vesper_gpt.glm`、`F:/AI/Vesper/forge/micro_forge.py`

### 解释器 / 运行时

- [ ] **`while` / 块作用域复用**：`while` 带 `let` 的循环体仍每轮 `PushScope` 分配环境（实测 200 万轮 370 ms vs Python 192 ms，0.52×）；把 `for` 的 `block_has_closure` 复用逻辑套用到 `while`/`if` 的 `own_scope`（`src/compile.rs`、`src/interp.rs`）
- [ ] **高阶函数原生化**：`sort_by`（2 万条带比较闭包 129 ms vs Python 36 ms，0.28×）、`map`/`filter`/`reduce` 仍是 Gloam prelude 实现，每元素一次 VM 闭包调用、`sort_by` 每次 `slice` 复制列表；需要让原生函数能回调 Gloam 闭包（给 `NativeFn` 加解释器句柄/专用调用约定），保留稳定排序语义
- [ ] **`for x in list` 免快照**：`iter_items` 对整个 list `borrow().clone()`（10 万元素约 0.8 MB 复制）；纯遍历且循环体不修改原列表时按索引迭代，或写时复制
- [ ] **常量折叠 + 死代码消除**：单表达式函数尾部 `Return` 后多余的 `Nil`/`Return`；常量算术/字符串拼接、常量 `if` 折叠（`src/compile.rs`）
- [ ] **闭包捕获扁平化**：跨作用域 `Load/Store` 逐层 `RefCell::borrow()` 递归；编译期把外层变量捕获进闭包自身槽位（fib 已基本追平 46.7 vs 41.9 ms，嵌套闭包仍可再快）
- [ ] **release 构建调优**：`Cargo.toml` 加 `[profile.release] lto = "thin", codegen-units = 1`（预计跨模块内联再拿 5–10%，需回归测试确认）

### 张量 / 训练

> 2027-01-02 已完成：融合 `nn.rms_norm` / `nn.rope` / `nn.swiglu`（解析 VJP，单图节点）、零拷贝 `reshape`（共享 `Rc<RefCell<Storage>>`）、`nn.step` 的 SGD/AdamW 原地更新（`sgd_in_place` / `adamw_in_place`，f64/f32 快速路径 + 混合回退）。GPU 侧已补 Vesper 架构层（`gpu.rms_norm` / `gpu.vesper_block`（RMSNorm+GQA+RoPE+SwiGLU）/ `gpu.tied_head`），`examples/vesper_gpt_gpu.glm` 在 RTX 4070 Laptop 上训练 QA 模型 250 epoch（loss 3.89 → 0.04，8/8 问答正确，约 8.5 s）；GPU 侧性能优化（mask 缓存、foreach/融合 kernel、bf16、generate 免建图）仍待做。Vesper GPT 问答模型（22 条语料、100 epoch）训练时间：f64 24.3 s → 9.5 s，f32 11.85 s → 8.9 s（Python micro_forge 同配置为 11.46 s，Gloam f64 现已快约 1.2×）；loss 0.0586 与对照 0.0597 基本一致，8/8 问答输出相同。

- [ ] **f32 模式下逐元素算子直算 f32**：融合算子与逐元素算子仍 `values()` 扩成 f64 计算、`raw()` 再转回 f32；给 LayerNorm/RMSNorm/GELU/softmax/残差加法/融合算子加 f32 内核或泛型 dtype（当前小模型上 f32 训练只比 f64 快约 6%）
- [ ] **融合 `layer_norm` / `gelu` / `silu` / 残差加法**：`rms_norm`/`rope`/`swiglu` 已融合；`nn` 内置的标准层（`layer_norm`、`gelu`、`transformer_block` 的残差/FFN）与 backward 中 `values()` 克隆仍可改成融合 + 借 `RefCell` 切片（中等 Transformer 5 步：gloam f32 0.157 s vs PyTorch 0.02–0.08 s）
- [ ] **零拷贝 `permute`**：`reshape` 已零拷贝；`permute` 仍复制整块（注意力里 `[B,T,H,Dh] ↔ [B,H,T,Dh]` 每层两次），可做 stride 视图 / 延迟物化
- [ ] **`batched_matmul` 按 batch 并行**：注意力里 B×H 个小矩阵目前串行逐 batch 调用
- [x] **`nn.step` AdamW 原地更新**：`adamw_in_place`/`sgd_in_place` 直接借 `RefCell` 原地更新 p/m/v，不再每参数每步分配 6 个 Vec
- [ ] **`nn.generate` KV-Cache**：每 token 重算整个前缀 O(T²) 前向，降到每 token O(1) 层计算；CPU 先做，`vesper_gpt.glm` 这类自定义架构也可复用（也可用于自定义 GQA 注意力）
- [ ] **GPU 侧**：因果 mask 缓存（避免每步重建上传）、optimizer foreach/融合 kernel、bf16、`gpu.generate` 免建图（需要 CUDA 工具链验证）
- [ ] **`std/nn` 补充算子**：`nn.sum`（回归 MSE 标量损失）、MoE 需要的 top-k/gather/scatter、逐通道 fake-quant（QAT/LoRA 移植 Vesper 特性时用）
- [ ] **融合 GQA 因果注意力**：当前自定义架构注意力仍是 `slice/reshape/permute/batched_matmul/softmax + 显式 T×T mask` 多个节点，可提供 `nn.causal_attention(q,k,v)` 融合前向/反向（等价 FlashAttention 分块）

### 正则 / 文本

- [ ] **正则逐行快速路径**：10 万行 `regex.is_match` 198 ms vs Python `re.match` 73 ms（0.37×）；每行 `chars().collect()` + 重新跑 PikeVM，可加字面前缀/锚点预过滤（`memmem`/`contains`）、ASCII 字节路径
- [ ] **大文件流式读取**：`read_lines`/`read_text`/`read_jsonl` 整文件入内存；配合语言层迭代器协议/生成器
- [ ] **格式化缓冲复用**：f-string/`@fmt` 每次中间 String/Vec 分配

### 工具链 / 标准库 / AI 层（非性能）

- [ ] 语言语义：`defer`/`finally` 与结构化错误类型、模块命名空间/显式导出、effect/`secret`/taint 标注、`??` 类型化空洞、值模式守卫 `pattern if cond =>` 与 `|` 或模式
- [ ] 工具链：`gloam fmt`、`gloam test`、`gloam doc --json`、LSP/编辑器、`--trace` 轨迹回放、`--inspect` 调试
- [ ] 标准库：`std/fs` 目录遍历/stat/rename、`std/http`、`std/encoding`、`std/random`、`std/toml`、时区、`std/csv` 写/流式
- [ ] AI 层：`ai.rs` 的 `bump()` 每次调用读改写 `growth.json`、provider 流式输出/重定向、`ai.classify` 子串兜底误匹配

### 如果只做三件

1. `while`/块作用域复用 + 高阶函数原生化（补上目前对 Python 仅剩的两个明显慢点）
2. f32 融合逐元素算子 + 零拷贝 reshape/permute + AdamW 原地更新（把中等模型训练拉近 PyTorch）
3. KV-Cache 生成（CPU 侧先做）

## 相关文件

- 语言核心：`src/lexer.rs`、`src/parser.rs`、`src/ast.rs`、`src/types.rs`、`src/resolve.rs`、`src/compile.rs`、`src/vm.rs`、`src/interp.rs`
- 内置函数：`src/builtins.rs`（`NATIVES`、`check_call`、文档表）
- CLI：`src/main.rs`
- 文档：`README.md`、`MANUAL.md`
- 示例：`examples/`
