# Gloam（暮光）

Gloam 是一个用 Rust 实现的小型脚本语言，面向**日志分析**、**服务启动检查**、**AI 脚本**与**小模型训练**。
它采用**渐进类型**：类型注解可写可不写——写了，脚本在执行前就会检查；不写，就按动态类型运行。

- **单个可执行文件、零第三方运行时依赖**，启动约 5 ms
- **日志与启动检查一等能力**：`match` 模板（类型化捕获）、`expect timeline`、时长 `duration` 是独立类型
- **结构化值匹配**：字面量 / 列表 / 字典 / struct / 带负载 enum 模式，编译期穷尽性检查
- **命名参数与默认值**：`fn serve(port: int = 8080, host: str = "127.0.0.1")`，`struct` 构造与 `std/*` 模块同样支持
- **双后端**：默认字节码 VM，`--tree` 切换为树遍历参考解释器，两者行为一致（测试逐程序对拍）
- **标准库**：`std/regex`（Pike VM）、`std/nn`（自动求导、MLP/CNN/Transformer、BPE、safetensors，AVX2 GEMM + f32 模式）、`std/gpu`（可选 CUDA）、`std/train`、`std/ai`（录制回放缓存、技能库、`gloam do`）
- **在 Gloam 脚本里写自定义模型架构**：`examples/vesper_gpt_lib.glm` 复刻了 Vesper `forge/micro_forge.py` 的 GPTModel（RMSNorm + GQA + RoPE + SwiGLU + 权重共享），CPU 与 GPU（CUDA）都能训练并问答
- **交互式 REPL**：多行续写、`:type` 查看类型、`:reset` 清空定义

详细用法见 [MANUAL.md](MANUAL.md)，路线图见 [TODO.md](TODO.md)。

---

## 安装

需要 Rust 工具链（stable）。在项目目录执行：

```bash
cargo build --release                    # 默认：零依赖 CPU 版 → target/release/gloam(.exe)
cargo build --release --features tls     # 额外支持 https:// 的 AI 服务
scripts/build_cuda.bat                   # Windows + CUDA 12.2：带 CUDA 的版本（gpu.* 可用）
cargo install --path .                   # 可选：安装到 ~/.cargo/bin
```

也可以从 GitHub Releases 下载 `gloam-windows-x86_64.exe`，重命名为 `gloam.exe` 后放进 `PATH`。

## 快速开始

保存为 `hello.glm`：

```
let name = "world";
if args().len() > 0 { name = args()[0]; }
print("hello,", name);
```

```bash
gloam hello.glm            # hello, world
gloam hello.glm Gloam      # hello, Gloam
gloam check hello.glm      # 只做类型检查，不执行
```

---

## 命令行

| 命令 | 作用 |
|---|---|
| `gloam 脚本 [参数...]` | 运行脚本，参数用 `args()` 获取 |
| `gloam run 脚本 [参数...]` | 同上 |
| `gloam check 脚本` | 只做类型检查，通过时输出 `脚本: ok` |
| `gloam repl` | 交互模式 |
| `gloam` | 先运行内置演示，再进入 REPL |
| `gloam fetch` | 下载 `gloam.toml` 里声明的 Git 包 |
| `gloam do [--offline] [--save <name>] "<任务>"` | AI 生成脚本 → 检查 → 沙箱运行 → 自动修复；先查技能库，命中则直接复用 |
| `gloam train run <file> [args]` | 运行训练编排脚本（同 `gloam <file>`） |
| `gloam train list` | 列出 `runs/index.jsonl` 里记录过的实验 |
| `gloam model list` | 列出 `.gloam/models/` 里训练出的模型（结构 / 参数量 / 准确率） |
| `gloam model show <name>` | 查看模型架构、超参、指标、哈希与权重统计（`--json` 机器可读） |
| `gloam model params <name>` | 查看权重与偏置（`--layer <i>`、`--limit <n>`、`--json`） |
| `gloam model export <name> [--out <file>]` | 把存储的模型导出为 safetensors（默认 `.gloam/models/<name>.safetensors`） |
| `gloam skills list` | 列出 `.gloam/skills/` 里已保存的技能 |
| `gloam skills show <name>` / `verify <name>` / `verify --all` / `remove <name>` | 查看元数据 / 校验源码哈希 / 全量校验 / 删除技能 |
| `gloam skills add <name> <file>` | 先 `gloam check` 再保存人工技能（verified） |
| `gloam skills promote <name> <draft\|verified\|reviewed>` | 校验哈希与类型后提升/回退状态 |
| `gloam skills search <query>` / `stats` | 检索技能 / 技能与成长指标统计 |
| `gloam skills distill <task> --kind classify\|extract` | 从录制的 AI 调用归纳确定性 `learned` 技能 |
| `gloam skills counterexamples [list\|clear]` | 查看/清空 `ai.judge` 失败反例 |
| `gloam --version` / `gloam --help` | 版本号 / 用法 |

- `--vm` / `--tree` 切换后端，必须写在脚本路径**之前**（默认 `--vm`）。
- `--offline` 只读 `.gloam/ai-cache/` 回放 AI 响应，不联网；`--sandbox` 禁止写文件、禁止 `exec`、禁止读取工作目录之外的文件。
- 退出码：`0` 成功，`1` 脚本出错，`2` 命令写错。
- **REPL**：括号或字符串未闭合时自动换行续写，空行强制提交；支持 `:type 表达式`、`:reset`、`:help`、`:exit`。
- Cargo features：`cuda`（`gpu.*` 与 GPU 训练）、`tls`（`https://` 的 AI `base_url`，使用系统 TLS 栈）；默认构建不引入任何第三方依赖。

---

## 语言速览

### 变量与渐进类型

```
let name = "world";            // 动态：类型由值推断
let count: int = 3;            // 静态：写错类型在执行前报 error[type]
let limits: {str: duration} = {"camera": 500ms, "audio": 2s};
let nums: [int] = [1, 2, 3];
```

类型写法：`int`、`float`、`bool`、`str`、`nil`、`any`、`[T]`、`{K: V}`、`fn(A) -> R`、`duration`、`datetime`、`Tensor`、`GpuTensor`，以及 `struct` / `enum` 名字。`any` 是渐进类型的逃生口，与任何类型兼容。

`int` 与 `float` **不隐式互转**（需 `to_int` / `to_float`）；`i64` 运算溢出直接报运行时错误而不是回绕。

### 函数、默认值与命名参数

```
fn double(x: int) -> int => x * 2;
fn add(a, b) => a + b;                 // 未标注的参数/返回值为 any
fn fact(n: int) -> int {               // 多条语句用块
    if n <= 1 { return 1; }
    return n * fact(n - 1);
}

let square = fn(x) => x * x;           // 匿名函数 / 闭包
let squares = map(nums, square);
```

`=>` 后面只能跟一个表达式；需要 `if` 等多条语句时用 `{ ... }` 块。函数声明会提升到所在块顶部，可以互相递归调用。

参数支持**默认值**与**命名参数**（位置参数必须写在命名参数之前；`struct` 构造和 `nn.*` 等模块函数同样支持）。默认值每次调用时求值，可引用前面的参数：

```
fn serve(port: int = 8080, host: str = "127.0.0.1") -> str => f"{host}:{port}";
serve();                           // "127.0.0.1:8080"
serve(9000);                       // "127.0.0.1:9000"
serve(host: "0.0.0.0", port: 80);  // "0.0.0.0:80"

fn window(n: int, width: int = n * 2) -> int => width;
window(3);                         // 6
```

带默认值的函数可以赋给参数更少的 `fn(...)` 类型注解（如 `fn inc(x: int, by: int = 1)` 赋给 `fn(int) -> int`）。原生内置函数（`print`、`len` 等）不接受命名参数。

### 控制流

```
if x > 0 { ... } else if x < 0 { ... } else { ... }

while n < 3 { n += 1; }

for i in 1..6 { }                 // 整数范围，含头不含尾
for x in [1, 2, 3] { }            // 列表元素（快照，循环中改列表不影响本次迭代）
for key in counts { }             // 字典的键
for ch in "abc" { }               // 字符串的字符

break; continue; return value;

try { fail("boom"); } catch e { print("caught:", e); }
```

块的最后一条语句是其值；`try`/`catch` 捕获运行时错误消息（字符串）。

### 时长（duration）与日期时间（datetime）

```
let limit = 2s;            // 支持 ms、s、min、h，可写小数：1.5s
let elapsed = 1500ms;
if elapsed > 1s { print("slow:", elapsed); }   // 打印为毫秒数
t + 5ms;                   // duration + int 会报类型错误

let d = parse_time("2024-01-02 03:04:05");   // UTC 解析
format_time(d, "%Y/%m/%d %H:%M:%S");          // 也支持 %F %T %%
let gap = d - parse_time("2024-01-01");       // duration
let t = now();                                // 当前时间（UTC 毫秒）
sleep(10ms);
```

### 字符串与格式化

```
let name = "Gloam";
print(f"hello {name}, 1 + 2 = {1 + 2}");
print(f"{3.14159:.2f} {7:03d} {7:+d} {255:x} {0.5:.1%}");  // [[填充]对齐][符号][0][宽度][.精度][f|e|g|d|x|X|s|%]
"a,b".split(",");  " x ".trim();  "abc".starts_with("a");
"audio_umd".replace("_", "-");     contains("hello", "ell");
"Audio.log".ends_with(".log");  "Audio".upper();  "Audio".lower();
"héllo".find("l");  "hello"[1..4];  "abc".chars();  "ab".repeat(3);
["a", "b"].join("-");  "A".ord();  chr(0x4e2d);
```

### 集合

```
let xs = [3, 1, 2];
xs.push(4);  xs.pop();
print(sort(xs), sum(xs), avg(xs), min(xs), max(xs));

let m = {"a": 1, "b": 2};
m["c"] = 3;
if m.contains("a") { print(m["a"]); }
for key in m { print(key, m[key]); }
m.values();  m.entries();  m.delete("c");

xs[1..3];       // 切片，负数从末尾数
xs.unique();  xs.concat(ys);  zip(xs, ys);  enumerate(xs);
sort_by(xs, fn(a, b) => b - a);
```

字典按键有序（`BTreeMap`），键只能是 `int` / `str` / `bool`；字符串不可变，按 Unicode 字符索引与切片。

### 管道与位运算

```
[1, 2, 3, 4] |> filter(fn(x) => x % 2 == 0) |> map(fn(x) => x * 10) |> len();
// `x |> f(a)` 等价于 `f(x, a)`

6 & 3;  6 | 1;  6 ^ 3;  1 << 4;  256 >> 2;   // 位运算只接受 int
```

### struct 与 enum（含带负载变体）

```
struct Point { x: int, y: int }
let p = Point(3, 4);
print(p.x, p.y);                 // 3 4，运行时是字典 {"x": 3, "y": 4}

enum Level { Info, Warn, Error }
let lv: Level = Level.Warn;      // 无负载变体是常量，值为 "Level.Warn"

enum Shape { Circle(radius: float), Rect(w: float, h: float), Empty }
let c = Shape.Circle(2.0);       // 带负载变体是构造函数：{"$enum": "Shape.Circle", "radius": 2.0}
let r = Shape.Rect(h: 4.0, w: 3.0);   // 构造函数支持命名参数/默认值机制；相等比较、to_json 可用
```

### 结构化 `match` 与穷尽性检查

`match` 有两种模式：分支全是字符串且含 `{` / `}` 时是日志模板（见下文）；否则按**值模式**匹配任意值：

```
enum Shape { Circle(radius: float), Rect(w: float, h: float), Empty }

fn area(s: Shape) -> float {
    match s {                            // 编译期检查穷尽性：必须覆盖全部变体或写 _
        Shape.Circle(r) => { return 3.0 * r * r; }
        Shape.Rect(w, h) => { return w * h; }
        Shape.Empty => { return 0.0; }
    }
}

fn kind(xs: [any]) -> str {
    match xs {
        [] => { "empty" }
        [only] => { f"one: {only}" }
        [head, ..tail] => { f"{head} + {len(tail)} more" }
    }
}

let ev = from_json("{\"kind\": \"error\", \"service\": \"api\", \"ms\": 120}");
match ev {
    {"kind": "error", "service": svc, "ms": ms} => { print("error:", svc, ms); }
    {"kind": "ok"} => { print("ok"); }
    _ => { print("other"); }
}

struct Point { x: int, y: int }
match Point(1, 2) {
    Point { x, y: 2 } => { print("x =", x); }     // 简写绑定 / 嵌套模式 / 字面量
    Point { x: px, .. } => { print("px =", px); } // .. 忽略其余字段
}
```

- 模式：字面量（`int`/`float`/`str`/`bool`/`nil`）、`_`、变量绑定 `x`、列表 `[a, b]` / `[head, ..rest]` / `[]`、字典 `{"k": pat}`（多余键忽略，键为字符串/整数/布尔字面量）、struct `Point { x, y }`（缺省字段须列全或写 `..`）、enum 变体 `Shape.Circle(r)`（含嵌套、字面量、`_`）。
- 同一模式里变量不能重复绑定；绑定只在对应分支内可见，会遮蔽外层同名变量。
- `bool`、enum、struct、list（`[]`/`[x]`/`[head, ..rest]` 组合）在 `gloam check` 时检查穷尽性，报错列出缺失项；`int`/`str`/`any`/map 等需要 `_` 或变量兜底。
- 分支体可以是块或单表达式；`break` / `continue` / `return` 与普通控制流一致；subject 只求值一次。
- 暂不支持分支守卫（`pattern if cond =>`）与 `|` 或模式。

---

## 日志分析

### 模板匹配 `match`

模板匹配**整行**；`{name: kind}` 抽取变量，`{_}` 跳过任意文本，`{{` / `}}` 表示字面花括号。`kind` 可以是 `word`、`str`、`int`、`float`、`duration`，绑定变量的静态类型随之确定。

```
let limits = {"camera": 500ms, "audio": 2s};
let slow = 0;

for line in read_lines(args()[0]) {
    match line {
        "{_}{name: word} ready in {t: duration}" => {
            if limits.contains(name) && t > limits[name] {
                print("超时:", name, t);
                slow += 1;
            }
        }
        _ => {}
    }
}
print("超时项:", slow);
```

模板模式下 `_ => {}` 必须写在最后。匹配器是 O(模板长度 × 行长) 的动态规划（不回溯），解析后的模板会缓存；10 万行日志约 0.2 秒。

### 启动时序检查 `expect timeline`

```
expect timeline args()[0] {
    "audio_service_base_init"
    "pil_enable_fault_monitor"        within 5s
    "Started Audio Service Daemon"    within 30s
}
print("音频服务启动正常");
```

- 支持两种时间戳：`dmesg` 风格 `[   12.345678]`，以及 `journalctl` / `logcat` 风格 `18:48:31.250`
- 超时会报告等待时长、限制、行号以及日志总时长；时间倒退（重启）也会报错
- `within` 后面的 step 文本可以是 `{name: word}` 这样的模板

---

## 标准库与内置函数

### 全局内置

| 类别 | 函数 |
|---|---|
| 输出 / 转换 | `print(...)`、`len(x)`、`typeof(x)`、`str(x)`、`to_int(x)`、`to_float(x)` |
| 列表 | `push(xs, x)`、`pop(xs)`、`sum(xs)`、`avg(xs)`、`min(xs)`、`max(xs)`、`sort(xs)`、`slice(xs, a, b)`、`concat(a, b)`、`unique(xs)`、`zip(a, b)`、`enumerate(xs)`、`delete(m, k)`、`values(m)`、`entries(m)` |
| 高阶函数 | `map(xs, f)`、`filter(xs, f)`、`reduce(xs, start, f)`、`sort_by(xs, cmp)` |
| 字典 / 字符串 | `keys(m)`、`contains(c, x)`、`split(s, sep)`、`trim(s)`、`replace(s, from, to)`、`starts_with(s, prefix)`、`ends_with(s, suffix)`、`upper(s)`、`lower(s)`、`find(s, sub)`、`index_of(s, sub)`、`join(xs, sep)`、`chars(s)`、`repeat(s, n)`、`ord(s)`、`chr(n)` |
| 数学 | `abs(x)`、`floor(x)`、`ceil(x)`、`round(x)`、`sqrt(x)`、`pow(base, exp)`、`sin(x)`、`cos(x)` |
| 时间 | `now()`、`parse_time(s)`、`format_time(dt, fmt)`、`sleep(d)` |
| 文件 | `read_lines(path)`、`write_file(path, text)`、`append_file(path, text)`、`read_text(path)`、`exists(path)`、`mkdir(path)`、`read_csv(path)`（表头为键的 map 列表）、`read_jsonl(path)`、`write_jsonl(path, rows)` |
| 命令行 / 系统 | `args()`、`env(name)`、`exec(cmd, args)` → `{code, stdout, stderr}`（沙箱下禁用） |
| JSON | `to_json(x)`、`from_json(s)` |
| 错误 | `fail(msg)` |

`sum` / `avg` / `min` / `max` 对空列表会报错，使用前先判断 `len()`。

### 模块一览

| 模块 | 内容 |
|---|---|
| `std/regex` | `regex.is_match(text, pattern)`、`regex.find(text, pattern)` → `{start, end, text}` 或 `nil`、`regex.find_all(text, pattern)` → `[str]`、`regex.replace(text, pattern, replacement)`、`regex.split(text, pattern)` |
| `std/nn` | 张量、自动求导、层、优化器、分词器、safetensors（见下） |
| `std/gpu` | CUDA 张量、GPU 训练层（标准 Transformer 与 Vesper 风格块）、GPU 训练/生成（需 `--features cuda`） |
| `std/train` | 训练实验编排与内置 MLP 分类器（见下） |
| `std/ai` | `ai.ask / classify / extract / judge / vote / chat`（见下） |

`import "std/nn"` 等模块的 `nn.xxx(...)` 调用会被编译期解析到模块私有符号，不同标准库模块可以同名、局部变量也不会遮蔽模块函数（`let shape = 1` 后仍可调用 `nn.shape(x)`）。未定义变量、结构体字段和模块方法会给出 `did you mean ...` 建议。

注释支持 `//`、`/* ... */`，首行可写 `#!` shebang。标识符和字符串支持 Unicode（`let 总数 = 1;`）。

### `std/regex`（RE2 风格子集）

```
import "std/regex";
regex.is_match("call 555-1234 now", "\\d{3}-\\d{4}");    // true
regex.find("xxab12yy", "[a-z]+\\d+");                    // {"start": 0, "end": 6, "text": "xxab12"}
regex.find_all("a1bb22ccc333", "\\d+");                  // ["1", "22", "333"]
regex.replace("a1bb22", "\\d+", "#");                    // "a#bb#"
regex.split("a1bb22c", "\\d+");                          // ["a", "bb", "c"]
```

- 语法：字面量、`.`（不含 `\n`）、`[abc]`、`[a-z]`、`[^...]`、`\d \w \s \D \W \S`、`\n \t \r \\`、`^ $`、`|`、`(...)`/`(?:...)`、`* + ? {m} {m,} {m,n}`（尾部 `?` 表示懒惰）。`{m,n}` 上限 100。
- 由 Thompson/Pike VM 线性时间执行，无回溯爆炸；`find`/`find_all` 返回**字符偏移**。
- 不支持反向引用与环视（需要回溯引擎）。模式按线程缓存；`find_all` 这类整段扫描比 Python `re` 更快，逐行短文本调用比 Python 慢约 2–3×。

### 模块与依赖

```
// lib/boot.glm
private fn clean(s: str) -> str => s.trim();
fn module_name(s: str) -> str => clean(s).replace("_", "-");
```

```
// main.glm
import "lib/boot.glm";
print(module_name("  audio_umd "));    // audio-umd
```

- 顶层声明默认公开，`private` 声明的名字只在本文件可见，`public` 可显式写出
- `import` 的路径相对**当前脚本所在目录**；`read_lines` / `expect timeline` 的路径相对**运行时工作目录**
- 项目根目录 `gloam.toml` 统一声明依赖（本地目录、单个 `.glm` 文件或 Git 仓库及 `rev`）：

```
[dependencies]
logs = "lib"                                       # 本地目录
kpi = "../shared/kpi.glm"                          # 单个文件
boot = { git = "https://example.com/boot.git", rev = "v1.0" }
```

```
gloam fetch      # 用系统 git 下载 Git 包到 .gloam/packages/，并写 gloam.lock 锁定 commit
```

运行脚本本身不联网；把 `gloam.toml` 和 `gloam.lock` 提交到仓库，`.gloam/` 不提交。

### 错误与调试

- `error[type]`：执行前类型检查就发现问题，脚本一行都不会运行
- `error[runtime]`：运行到一半出错，报错附带源码位置与调用链（从内到外）
- 常见错误：`index 0 out of bounds for length 0`（先判断 `args().len()`）、`key ... not found`（先 `contains`）、`cannot apply '+' to duration and int`（写成 `t + 5ms`）、`unknown parameter 'x'` / `missing argument 'x'`、`match on ... is not exhaustive`

---

## 张量、自动求导与训练（`std/nn`）

`import "std/nn"` 提供张量值、可微算子、隐式计算图反向传播和图/层封装，网络结构与训练循环由 Gloam 脚本自己写：

```
import "std/nn";

let rows = read_csv("examples/iris.csv");
let features = ["sepal_length", "sepal_width", "petal_length", "petal_width"];
let data = nn.table(rows, features, "species");
let x = data["x"];              // Tensor [60, 4]
let y = data["y"];              // Tensor [60] 类别索引

nn.seed(42);                     // 参数初始化的确定性种子
let net = nn.sequential([nn.linear(4, 16), "relu", nn.linear(16, 3)]);
let params = nn.params(net);
let opt = nn.adamw(params, 0.02, 0.0001);

for epoch in 0..60 {
    let order = nn.randperm(data["samples"], epoch);
    let start = 0;
    while start < data["samples"] {
        let batch = nn.select(x, y, slice(order, start, start + 8));
        let logits = nn.forward(net, batch["x"]);
        let loss = nn.cross_entropy(logits, batch["y"]);
        nn.step(opt, nn.grad(loss, params));
        start += 8;
    }
}
let logits = nn.forward(net, x);
print(nn.item(nn.cross_entropy(logits, y)), nn.accuracy(logits, y));
nn.save("iris_mlp_script", net, {"features": features, "label": "species",
    "classes": data["classes"], "loss": 0.0, "accuracy": nn.accuracy(logits, y), "samples": 60});
```

核心能力：

- **Tensor**：`nn.tensor(嵌套列表)`、`nn.zeros(shape)`、`nn.ones(shape)`、`nn.zeros_param/ones_param(shape)`（可训练参数）、`nn.shape`、`nn.tolist`、`nn.item`；类型注解 `Tensor`。`+ - * /` 支持张量间或与标量（NumPy 风格广播），一元 `-`，`==`/`!=`
- **精度模式**：默认 f64；建模前调用 `nn.f32()` 后新建张量改用 f32 存储（内存减半，矩阵乘走 8 路 AVX2 f32 内核，1024×1024 约快 2 倍），`nn.f64()` 恢复
- **可微算子**：`nn.matmul`（2D）、`nn.transpose`、`nn.relu`、`nn.tanh`、`nn.gelu`、`nn.sigmoid`、`nn.sqrt`、`nn.softmax`（最后一维）、`nn.cross_entropy`（`[N, C]` + 类别索引/one-hot）
- **自动求导**：`nn.grad(loss, params)` 从标量 loss 反向传播，返回与参数同形状的梯度张量；`tensor::grad` 有有限差分 gradcheck 测试
- **层与模型**：`nn.linear(in, out)`（融合 `x@wᵀ+b`，单节点）、激活字符串 `"relu"`/`"tanh"`/`"gelu"`/`"softmax"`、`nn.sequential`、`nn.forward`、`nn.params`
- **优化器**：`nn.sgd(params, lr)`、`nn.adamw(params, lr, weight_decay)`；`nn.step(opt, grads)` 原地更新参数（f64/f32 快速路径，不再每步分配新向量）
- **数据**：`nn.table(rows, features, label)` → `{x, y, classes, samples}`、`nn.randperm(n, seed)`、`nn.select(x, y, indices)`
- **卷积 / 归一化**：`nn.conv2d(in, out, k)`（NCHW、stride 1、无 padding）、`nn.layer_norm(d)`、`nn.flatten(x)` / `"flatten"`、`nn.gelu(x)`
- **Transformer 组件**：`nn.embedding(vocab, dim)`、`nn.pos_embed(max_len, dim)`（可学习位置编码）、`nn.attention(d_model, heads, causal)`、`nn.transformer_block(d_model, heads, ff, causal)`（pre-LN + GELU FFN）、字符串层 `"flat_tokens"`（`[B,T,D] → [B*T,D]`）
- **Dropout**：`nn.dropout(p)` 按 `nn.seed` 确定性采样，`nn.eval(model)` 关闭、`nn.train(model)` 打开
- **Tokenizer**：`nn.tokenizer(texts)`（字符级）、`nn.bpe(texts, vocab_size)`（确定性 BPE，配合 `nn.encode`/`nn.decode`/`nn.save_tokenizer`/`nn.load_tokenizer`）
- **语言模型生成**：`nn.generate(model, prompt_ids, max_new, temperature, top_k)`，贪心/温度/top-k 采样续写（不建反向图；无 KV-Cache，每步重算前缀）
- **保存与查看**：`nn.save(name, model, meta)` 写 `.gloam/models/<name>.json`（linear/激活 MLP），`nn.load(name)` 读回可继续训练；`train.fit` / `nn.save` 的模型可用 `gloam model show|params|export` 查看/导出；`nn.save_safetensors(name, model, meta)` / `nn.load_safetensors(name)` 支持任意层结构（F32 + `__metadata__` 层描述）
- **自定义架构的底层算子**：`nn.reshape`（**零拷贝**，共享存储）、`nn.permute`、`nn.matmul_t(a, b)`（`a @ bᵀ`）、`nn.batched_matmul`、`nn.slice(t, axis, start, end)`、`nn.concat([t, ...], axis)`、`nn.mean(t, axis)`（keepdims，可广播）、`nn.sigmoid`、`nn.sqrt`、`nn.ones_param(shape)`；融合层 `nn.rms_norm(x, weight, eps)`、`nn.rope(x, cos, sin)`、`nn.swiglu(x, w_gate, w_up, w_down)`（解析 VJP、单图节点）
- **性能实现**：运行时检测 AVX2+FMA，GEMM 采用 B 面板打包 + 4×8（f64）/4×16（f32）分块微内核 + 线程并行（`GLOAM_GEMM_THREADS` 可覆盖线程数）；`matmul_t` 免转置物化；反向传播同样走 GEMM

### 调用训练好的模型

**方式一：`train.fit` 训练的模型整行预测**

```
import "std/train";
let p = train.predict("iris_mlp", {
    "sepal_length": "5.0", "sepal_width": "3.4", "petal_length": "1.5", "petal_width": "0.2",
});
print(p["label"], p["confidence"], p["probs"]);
```

**方式二：已保存模型用 `nn.load` 加载**

```
import "std/nn";
let net = nn.load("iris_demo");
let x = nn.tensor([[5.0, 3.4, 1.5, 0.2]]);
let probs = nn.softmax(nn.forward(net, x));
print(nn.tolist(probs));
```

---

## Vesper 风格 GPT：在 Gloam 里写架构、训练与问答

`examples/vesper_gpt_lib.glm` 对照 `F:/AI/Vesper/forge/micro_forge.py` 的 `GPTModel`，用 Gloam 脚本实现了完整的 decoder-only Transformer：

- Pre-Norm 残差 + **RMSNorm**（`nn.rms_norm` 融合算子）
- **GQA**（`n_kv_heads` 复用）+ **RoPE**（半维旋转，`nn.rope`）+ 因果注意力
- **SwiGLU** FFN（`nn.swiglu` 融合算子）
- 与 token embedding **权重共享**的输出投影
- 字符分词器、全量小批量 AdamW + cosine-warmup 训练、JSON 权重存取、贪心生成 / 问答

```
# 1) 架构自检（copy 任务，0.2 秒）：loss 2.78 -> ~0.01
gloam examples\vesper_gpt.glm

# 2) 用 22 条内置问答语料训练小模型（100 epoch，约 9–10 秒），保存到 .gloam/models/vesper_gpt_qa.json
gloam examples\vesper_gpt.glm train

# 3) 加载已保存模型逐题问答
gloam examples\vesper_gpt.glm ask "what is gloam?" "which layers does vesper gpt use?" "what is gqa?"
```

其他脚本也可以把它当库调用：

```glm
import "vesper_gpt_lib.glm";
let bundle = vg_load_bundle(".gloam/models/vesper_gpt_qa.json");
print(vg_answer(bundle, "what is gloam?", 64));      // gloam is a small scripting language.
let out = vg_generate(bundle["model"], bundle["cfg"], bundle["tok"], "q: what is gqa?\na: ", 64);
```

实测效果（2 层、dim 48、4 头 / 2 KV 头 GQA、FFN 96、vocab 48，约 5 万参数；8/8 问答正确）：

```
Q: what is vesper?                    A: vesper is a local ai assistant.
Q: what is gloam?                     A: gloam is a small scripting language.
Q: which layers does vesper gpt use?  A: rmsnorm, gqa, rope and swiglu.
Q: what is gqa?                       A: grouped query attention shares kv heads.
Q: what is the capital of france?     A: paris.
Q: how do you ask vesper gpt?         A: run gloam examples/vesper_gpt.glm ask question.
Q: say hello.                         A: hello, i am vesper gpt.
Q: are you local?                     A: yes, i run locally without a network.
```

与 `micro_forge.py` 同配置、同语料、同超参的对照：Gloam f64 训练 9.5 s / f32 8.9 s（Python NumPy micro_forge 11.46 s）；最终 loss 0.0586 对 0.0597，8/8 回答一致。完整对比见下文「与 Python 对比」。

### GPU 训练（`std/gpu` + CUDA）

`std/gpu` 提供 CUDA 张量、标准 Transformer 层，以及 Vesper 架构 GPU 层：

- `gpu.rms_norm(d)`、`gpu.vesper_block(d_model, heads, kv_heads, ff, causal, max_seq)`（RMSNorm + GQA/RoPE 因果注意力 + 残差 + RMSNorm + SwiGLU + 残差）、`gpu.tied_head(embed_layer)`（共享 embedding 权重的输出投影）
- 通用：`gpu.embed`、`gpu.pos_embed`、`gpu.dense`、`gpu.norm`、`gpu.conv`、`gpu.self_attention`、`gpu.block`、`gpu.drop`、`gpu.net`、`gpu.fwd`、`gpu.trainable`、`gpu.opt_sgd/adamw`、`gpu.update`、`gpu.set_lr`、`gpu.set_clip`、`gpu.loss`、`gpu.score`、`gpu.generate`、`gpu.dataset/batch/perm` 以及张量算子 `gpu.from_list/upload/download/dims/value/to_list/mm/activation/normalize/view/t`；`GpuTensor` 是一等值类型

```
scripts\build_cuda.bat                                       # 构建带 CUDA 的 gloam
gloam examples\vesper_gpt_gpu.glm                            # GPU 上训练 Vesper GPT 并问答
```

实测（RTX 4070 Laptop 8GB，f32，批量 23×80=1840 tokens，250 epoch）：loss 3.89 → 0.040，8/8 问答正确，整段约 8.5 秒（含 CUDA 初始化）。GPU 侧尚未优化：因果 mask 每步重建上传、optimizer 逐参数小 kernel、bf16、`gpu.generate` 免建图、KV-Cache。

---

## 训练编排（`std/train`）

`import "std/train";` 把一次训练实验描述成一个值：`train.start(name, config)` 创建 `runs/<name>/`，
`train.exec` / `train.metric` / `train.finish` 记录命令输出与指标，`train.runs` / `train.metrics` 读回；
`gloam train list` 列出 `runs/index.jsonl` 里的实验。`train.fit` / `train.predict` / `train.models` / `train.model` /
`train.weights` / `train.layer_weights` 提供纯 Rust 的内置 MLP 分类器（`.gloam/models/<name>.json`），
`gloam model list|show|params|export` 查看与导出。

示例：`examples/train_iris.glm`、`examples/train_mlp.glm`、`examples/train_recipe.glm`、`examples/train_gpu.glm`、
`examples/train_gpu_transformer.glm`、`examples/train_lm.glm`、`examples/train_gpu_lm.glm`。

---

## AI 与成长层（gloam-ai）

仓库是一个 Cargo workspace：根包 `gloam-lang`（语言实现与 `gloam` 命令）+ `gloam-ai/`（AI 成长层，零依赖）。
AI 永远是可选效果（`import "std/ai";` 或 `gloam do` 才会用到），配置写在项目根目录 `gloam.toml`：

```
[ai]
base_url = "http://127.0.0.1:8000/v1"   # 默认本地 Vesper；https:// 需 --features tls 构建
model = "vesper"
api_key_env = "VESPER_API_KEY"           # 未设置时回退 GLOAM_AI_API_KEY / VESPER_API_KEY / OPENAI_API_KEY
temperature = 0.0
max_tokens = 512
timeout_secs = 120
retries = 2                              # 仅对 I/O、HTTP 429/5xx 重试
```

```
import "std/ai";

let label = ai.classify("server crash on boot", ["bug", "question"]);  // -> "bug"
let answer = ai.ask("用一句话解释这段日志");
let ok = ai.judge("必须提到服务名", "audio 服务启动超时");                // 失败写入反例库
let best = ai.vote("这段日志属于哪类故障？", 3);                        // 多数投票
let reply = ai.chat([
    {"role": "system", "content": "be brief"},
    {"role": "user", "content": "hello"},
    {"role": "assistant", "content": "hi"},
    {"role": "user", "content": "再说一遍"},
]);

struct Incident { service: str, ms: int }
let inc = ai.extract("audio took 120ms", Incident);   // struct 生成 JSON Schema 并校验；失败自动回喂错误重试 2 轮
print(inc.service, inc.ms);
```

- **配置与 Provider**：OpenAI 兼容 `/chat/completions`（支持多轮 `messages`）；超时/重试；区分网络失败与模型格式错误；可选 `tls` feature
- **录制/回放缓存**（`.gloam/ai-cache/`）：key 覆盖模型、prompt 版本、system、prompt、输入、temperature、max_tokens；`--offline` 只读缓存
- **技能库**（`.gloam/skills/`）：`<name>.glm` + `<name>.json`（签名、能力清单、状态、溯源）；`import "skills/<name>.glm"` 直接复用；入库前自动 `gloam check`
- **溯源**：模型、prompt 版本、生成时间、源码指纹（FNV-1a）、来源 `ai`/`human`/`learned`
- **L2 蒸馏**：`ai.classify` / `ai.extract` 成功调用记录到 `.gloam/ai-traces/`；`gloam skills distill` 归纳规则并在留出集（≥20 条）验证，通过率 ≥95% 生成 `learned` 技能
- **失败反例库**（`.gloam/counterexamples/`）：`ai.judge` 判否时按行最小化固化
- **成长指标**（`.gloam/growth.json`）：任务数、技能命中率、AI 调用比、一次通过率、缓存命中率
- **`gloam do`**：先查技能库；否则模型生成脚本 → `gloam check` → 沙箱运行 → 带诊断自动修复（最多 3 轮）→ 可 `--save` 为 verified 技能

> 设计红线：未验证不入库、AI 永远是可选效果、一切可回滚、不运行时自改语法/语义。

---

## 与 Python 对比

**性能**（同一台机器：Intel i7-14650HX / Windows 11，Python 3.13.3，release 构建；每次取 5 次最好成绩，包含进程启动；不同机器/散热会波动，仅作量级参考）：

| 场景 | gloam | Python | 结果 |
|---|---|---|---|
| 启动（空脚本） | 4.9 ms | 35.5 ms | gloam 快 7.2× |
| 算术循环 200 万次 `s += i` | 92.2 ms | 119.9 ms | gloam 快 1.30× |
| 函数调用 50 万次 | 61.9 ms | 59.7 ms | 基本持平（Python 快 4%） |
| `list.push` 20 万次 | 19.4 ms | 43.3 ms | gloam 快 2.2× |
| `join` + `split` 5 万条 | 24.1 ms | 37.5 ms | gloam 快 1.6× |
| 字符串拼接 2 万次 | 11.8 ms | 35.5 ms | gloam 快 3.0× |
| 读 10 万行日志 + `contains` 过滤 | 26.2 ms | 46.2 ms | gloam 快 1.8× |
| 10 万行日志 `match` 模板抽取 vs `re` | 187.7 ms | 354.2 ms | gloam 快 1.9× |
| `regex.find_all` 扫描 10 万个匹配 | 30.7 ms | 43.1 ms | gloam 快 1.4× |
| 10 万行逐行 `regex.is_match` vs `re.match` | 198.4 ms | 73.2 ms | Python 快 2.7× |
| `unique` 5 万条去重 | 13.1 ms | 35.3 ms | gloam 快 2.7× |
| `sort` 5 万条 | 12.6 ms | 36.7 ms | gloam 快 2.9× |
| `map` 10 万次闭包 | 28.8 ms | 38.9 ms | gloam 快 1.35× |
| `filter` 10 万次闭包 | 28.4 ms | 38.5 ms | gloam 快 1.36× |
| JSON 解析 + 编码 2 万对象 | 28.3 ms | 51.2 ms | gloam 快 1.8× |
| `sort_by` 2 万条带比较闭包 | 129 ms | 36 ms | Python 快 3.6×（prelude 归并排序，待原生化） |
| `while` + `let` 200 万轮 | 371 ms | 192 ms | Python 快 1.9×（while 作用域复用待做） |

**张量 / 训练**（同一台机器，CPU；`nn.f32()` 为 f32 存储 + f32 AVX2 内核）：

| 场景 | gloam | numpy / PyTorch |
|---|---|---|
| 1024×1024 f64 矩阵乘（多线程） | 9.7 ms | numpy f64 8.5 ms；torch f64 5.8 ms |
| 1024×1024 f32 矩阵乘（多线程，`nn.f32()`） | 5.0 ms | torch f32 2.9 ms（gloam 慢约 1.7×，已快于 numpy f64） |
| 中等 Transformer 训练（T=128, D=128, 2 层, 5 步） | 0.157 s（f32）/ 0.172 s（f64） | PyTorch CPU 单线程 0.02–0.08 s（含融合注意力） |
| 极小 Transformer 训练 30 步 + 生成（T=24, D=48） | 0.19 s | PyTorch 单线程约 1.9 s、多线程约 0.12 s |
| Vesper GPT 问答模型训练（22 条语料 + 种子、100 epoch、CPU） | **9.5 s（f64）/ 8.9 s（f32）** | Python `micro_forge.py` 同配置 **11.46 s**（gloam 快约 1.2×） |
| 同上，GPU（RTX 4070 Laptop，f32，250 epoch 批量 1840 tokens） | **8.5 s**，loss 3.89 → 0.040，8/8 问答正确 | — |

Vesper GPT 对照细节（同架构/语料/超参）：最终 loss Gloam f64 0.0586、f32 0.0585、Python micro_forge 0.0597，8/8 问答输出一致；`ask` 8 问（含启动 + 加载 0.9 MB JSON）Gloam 0.36 s，Python 仅生成 0.41 s。差异来源：初始化分布与 AdamW 权重衰减范围略有不同（Gloam 对所有参数衰减，micro_forge 只对 ≥2 维矩阵）；实现上 Gloam 用融合 `rms_norm/rope/swiglu` + 零拷贝 `reshape` + 原地 AdamW 追平并反超了 f64 速度。

**语言与工程能力对比**

| 维度 | gloam | Python |
|---|---|---|
| 部署 | 单文件 exe，零运行时依赖 | 需要解释器 + venv/依赖管理 |
| 类型检查 | 内置渐进类型，执行前 `gloam check` 报错；`int`/`float` 不混算、整数溢出报错；双后端行为对拍 | 动态类型，静态检查靠 mypy/pyright 等外部工具 |
| 模式匹配 | 日志模板（类型化捕获）+ 值模式（字面量/列表/字典/struct/带负载 enum），穷尽性编译期检查 | 3.10+ `match/case` 有守卫与 `|`，但无穷尽性/静态类型检查 |
| 函数参数 | 位置参数 + 默认值 + 命名参数（`struct`、`std/*` 模块同样支持） | 同左，另有 `*args`/`**kwargs`、重载风格 |
| 领域构造 | `duration`/`datetime` 独立类型、`expect timeline`、`std/regex` 内置 | 需库（re/datetime）或手写 |
| AI 工作流 | `std/ai` + 录制回放缓存 + 沙箱 + 技能库/蒸馏/`gloam do` 一体化，可离线复现 | 需自行组合 SDK、缓存与沙箱 |
| 训练 DSL | `std/nn`（f64/f32、AVX2、自动求导、融合层）+ `std/train` 零安装；可选 CUDA `std/gpu`（含 Vesper 架构 GPU 层） | numpy/PyTorch 生态完整、大规模训练与丰富算子 |
| 缺少的 | 类/方法/泛型、异常类型与 `finally`、生成器/推导式、线程/async、文件系统/HTTP/数据库等标准库模块、包生态 | — |
| 正则在逐行短文本上 | 比 Python 的 C 实现慢约 2–3× | Python 更快 |
| 高阶函数 `sort_by`、带 `let` 的 `while` | 仍是 prelude/逐轮作用域，慢于 CPython | Python 更快 |
| 循环 / 函数调用 / 闭包 `map/filter` | 均已快于或持平 CPython | 热循环仍非常强 |
| 大矩阵 / 大模型训练 | 与 OpenBLAS 单线程同级，f32 接近但仍慢于 torch 多线程 + oneDNN | PyTorch 更快，生态更全 |

---

## 限制

- 普通脚本不能发起网络请求；只有 AI 模块（`std/ai`、`gloam do`）访问模型服务（`http://` 默认，`https://` 需 `--features tls`）；`gloam fetch` 用系统 git；`exec(cmd, args)` 在 `--sandbox` 与 `gloam do` 下禁用
- `int` 与 `float` 不会隐式互转，需显式 `to_int` / `to_float`；整数溢出报错；没有任意精度整数 / Decimal
- 没有类、继承、方法或泛型；`struct` 是构造器（运行时为 map），`enum` 支持无负载变体与带负载构造函数（运行时为字符串 / 带 `$enum` 标记的 map）
- `std/regex` 是 RE2 风格子集：不支持反向引用与环视；`match` 的值模式暂不支持分支守卫与 `|` 或模式
- 异常是字符串消息，没有自定义错误类型，也没有 `finally`/`defer`
- 没有生成器/迭代器协议；`read_lines`/`read_jsonl` 会把文件整体读入内存
- `nn.generate` / `gpu.generate` 没有 KV-Cache，每步重算前缀
- `gpu.*` 需要 `--features cuda` 构建（默认构建返回 “built without CUDA” 错误）；GPU 侧 mask 缓存、foreach/融合优化器、bf16 尚未做
- 脚本可以读写本机任意文件：运行别人的脚本或共享/Git 上的包前请先看内容

---

## 示例

```bash
gloam examples/demo.glm
gloam examples/startup_timeouts.glm examples/sample.log
gloam examples/count_errors.glm examples/sample.log
gloam examples/train_mlp.glm / examples/train_iris.glm        # 内置 MLP 分类器
gloam examples/train_lm.glm                                   # CPU BPE LM（Transformer block）
gloam examples/train_gpu_lm.glm                               # 同上，CUDA（需 --features cuda）
gloam examples/vesper_gpt.glm                                 # Vesper 风格 GPT 自检（copy 任务，loss 2.78 -> ~0.01）
gloam examples/vesper_gpt.glm train                           # 训练内置问答语料（100 epoch，约 9–10 秒）
gloam examples/vesper_gpt.glm ask "what is gloam?" "what is gqa?"
gloam examples/vesper_gpt_gpu.glm                             # 同架构在 GPU（CUDA）上训练 + 问答
```

---

## 许可证

MIT OR Apache-2.0
