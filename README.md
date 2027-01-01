# Gloam（暮光）

Gloam 是一个用 Rust 实现的小型脚本语言，面向**日志分析**和**服务启动检查**。
它采用**渐进类型**：类型注解可写可不写——写了，脚本在执行前就会检查；不写，就按动态类型运行。

- 单个可执行文件，无第三方运行时依赖
- 内置日志专用的模式匹配（`match`）与启动时序检查（`expect timeline`）
- 时长（`200ms` / `1.5s` / `2min` / `1h`）是独立类型，不会和普通数字混算
- 双后端：默认字节码 VM，`--tree` 切换为树遍历解释器，两者行为一致
- 交互式 REPL，支持多行续写和 `:type` 查看类型

详细用法见 [MANUAL.md](MANUAL.md)。

## 安装

需要 Rust 工具链（stable）。在项目目录执行：

```bash
cargo build --release          # 生成 target/release/gloam（Windows 为 gloam.exe）
cargo install --path .         # 可选：安装到 ~/.cargo/bin，之后可直接运行 gloam
```

也可以从 GitHub Releases 下载 `gloam-windows-x86_64.exe`，重命名为 `gloam.exe` 后放进 `PATH` 即可。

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
gloam check hello.glm      # 只做类型检查
```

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
| `gloam model show <name>` | 查看模型架构、超参、指标、哈希与权重统计（`--json` 输出机器可读格式） |
| `gloam model params <name>` | 查看权重与偏置（`--layer <i>`、`--limit <n>`、`--json`） |
| `gloam model export <name> [--out <file>]` | 把存储的模型导出为 safetensors 文件（默认 `.gloam/models/<name>.safetensors`） |
| `gloam skills list` | 列出 `.gloam/skills/` 里已保存的技能 |
| `gloam skills show <name>` / `verify <name>` / `verify --all` / `remove <name>` | 查看元数据 / 校验源码哈希 / 全量校验 / 删除技能 |
| `gloam skills add <name> <file>` | 先 `gloam check` 再保存人工技能（verified） |
| `gloam skills promote <name> <draft\|verified\|reviewed>` | 校验哈希与类型后提升/回退状态 |
| `gloam skills search <query>` / `stats` | 检索技能 / 技能与成长指标统计 |
| `gloam skills distill <task> --kind classify\|extract` | 从录制的 AI 调用归纳确定性 `learned` 技能 |
| `gloam skills counterexamples [list\|clear]` | 查看/清空 `ai.judge` 失败反例 |
| `gloam --version` / `gloam --help` | 版本号 / 用法 |

可选的 Cargo features：`cargo build --release --features cuda` 启用 CUDA（需要 CUDA Toolkit 与可用的 NVIDIA 驱动），`--features tls` 启用 HTTPS（`https://` 的 `base_url`，使用系统 TLS 栈，如 Windows SChannel）；默认构建仍为零依赖 CPU 版。

- `--vm` / `--tree` 用来切换后端，必须写在脚本路径**之前**（默认 `--vm`）。
- `--offline` 只读 `.gloam/ai-cache/` 回放 AI 响应，不联网；`--sandbox` 禁止写文件、禁止读取工作目录之外的文件。
- 退出码：`0` 成功，`1` 脚本出错，`2` 命令写错。
- **REPL**：括号或字符串未闭合时自动换行续写，空行强制提交。支持 `:type 表达式` 查看类型、`:reset` 清空定义、`:help`、`:exit`。

## 语言速览

### 变量与渐进类型

```
let name = "world";            // 动态：类型由值推断
let count: int = 3;            // 静态：写错类型在执行前报 error[type]
let limits: {str: duration} = {"camera": 500ms, "audio": 2s};
let nums: [int] = [1, 2, 3];
```

类型写法：`int`、`float`、`bool`、`str`、`nil`、`any`、`[T]`、`{K: V}`、`fn(A) -> R`、`duration`、`datetime`，以及 `struct` / `enum` 名字。`any` 是渐进类型的逃生口，与任何类型兼容。

### 函数与闭包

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

`=>` 后面只能跟一个表达式；需要 `if` 等多条语句时用 `{ ... }` 块。函数声明会提升到所在块顶部，因此可以互相递归调用。

参数可以带默认值，调用时也可以用 `名字: 值` 指定命名参数（位置参数必须写在命名参数之前；`struct` 构造和 `nn.*` 等模块函数同样支持命名参数）。默认值在每次调用时求值，并且可以引用前面的参数：

```
fn serve(port: int = 8080, host: str = "127.0.0.1") -> str => f"{host}:{port}";
serve();                           // "127.0.0.1:8080"
serve(9000);                       // "127.0.0.1:9000"
serve(host: "0.0.0.0", port: 80);  // "0.0.0.0:80"

fn window(n: int, width: int = n * 2) -> int => width;
window(3);                         // 6
```

### 控制流

```
if x > 0 { ... } else if x < 0 { ... } else { ... }

while n < 3 { n += 1; }

for i in 1..6 { }                 // 整数范围，含头不含尾
for x in [1, 2, 3] { }            // 列表元素
for key in counts { }             // 字典的键
for ch in "abc" { }               // 字符串的字符

break; continue; return value;

try { fail("boom"); } catch e { print("caught:", e); }
```

### 时长（duration）

```
let limit = 2s;            // 支持 ms、s、min、h，可写小数：1.5s
let elapsed = 1500ms;
if elapsed > 1s { print("slow:", elapsed); }   // 打印为毫秒数
```

时长是独立类型：`duration + int` 会报类型错误，要写成 `t + 5ms`。

### 日期时间（datetime）

```
let d = parse_time("2024-01-02 03:04:05");   // 省略时间即 00:00:00，按 UTC 解析
format_time(d, "%Y/%m/%d %H:%M:%S");          // 也支持 %F %T %%
format_time(d + 1h, "%H:%M");                 // 03:04 → datetime + duration
let gap = d - parse_time("2024-01-01");       // duration
let t = now();                                // 当前时间
sleep(10ms);
```

`datetime` 与 `duration` 一样是独立类型：`datetime + datetime`、`datetime * int` 都会报类型错误。

### 字符串与格式化

```
let name = "Gloam";
print(f"hello {name}, 1 + 2 = {1 + 2}");   // f"..." 插值
print(f"{3.14159:.2f} {7:03d} {7:+d} {255:x} {0.5:.1%}");  // 格式说明：[[填充]对齐][符号][0][宽度][.精度][f|e|g|d|x|X|s|%]
"a,b".split(",");  " x ".trim();  "abc".starts_with("a");
"audio_umd".replace("_", "-");     contains("hello", "ell");
"Audio.log".ends_with(".log");  "Audio".upper();  "Audio".lower();
"héllo".find("l");  "hello"[1..4];  "abc".chars();  "ab".repeat(3);
["a", "b"].join("-");  "A".ord();  chr(0x4e2d);
```

> `import "std/nn"` / `"std/gpu"` / `"std/train"` / `"std/ai"` 的 `nn.xxx(...)` 调用会被编译期解析到模块私有符号，不同标准库模块可以同名、局部变量也不会遮蔽模块函数（例如 `let shape = 1` 之后仍可正常调用 `nn.shape(x)`）。未定义变量、结构体字段和模块方法会给出 "did you mean ..." 建议。

注释支持 `//`、`/* ... */`，首行可写 `#!` shebang。标识符和字符串支持 Unicode（例如 `let 总数 = 1;`）。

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

xs[1..3];       // 切片，[20, 30]，负数从末尾数
xs.unique();  xs.concat(ys);  zip(xs, ys);  enumerate(xs);
sort_by(xs, fn(a, b) => b - a);
```

### 管道与位运算

```
[1, 2, 3, 4] |> filter(fn(x) => x % 2 == 0) |> map(fn(x) => x * 10) |> len();
// `x |> f(a)` 等价于 `f(x, a)`

6 & 3;  6 | 1;  6 ^ 3;  1 << 4;  256 >> 2;   // 位运算只接受 int
```

### struct 与 enum

```
struct Point { x: int, y: int }
let p = Point(3, 4);
print(p.x, p.y);                 // 3 4，运行时是字典 {"x": 3, "y": 4}

enum Level { Info, Warn, Error }
let lv: Level = Level.Warn;      // 变体是常量，值为 "Level.Warn"

enum Shape { Circle(radius: float), Rect(w: float, h: float), Empty }
let c = Shape.Circle(2.0);       // 带负载变体是构造函数：{"$enum": "Shape.Circle", "radius": 2.0}
let r = Shape.Rect(h: 4.0, w: 3.0);   // 构造函数同样支持命名参数
```

### 结构化 `match` 与带负载 enum

`match` 有两种用法：字符串模板里含 `{` / `}` 时是日志模板（见下文）；否则按**值模式**匹配任意值：

```
enum Shape { Circle(radius: float), Rect(w: float, h: float), Empty }

fn area(s: Shape) -> float {
    match s {                            // 穷尽性在编译期检查：必须覆盖所有变体或写 _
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
    Point { x, y: 2 } => { print("x =", x); }   // 简写绑定 / 嵌套模式 / `..` 忽略其余字段
    Point { x: px, .. } => { print("px =", px); }
}
```

- 模式：字面量（`int`/`float`/`str`/`bool`/`nil`）、`_`、变量绑定 `x`、列表 `[a, b]` / `[head, ..rest]`、字典 `{"k": pat}`（多余键忽略，键为字符串/整数/布尔字面量）、struct `Point { x, y }`（缺省字段须列全或写 `..`）、枚举变体 `Shape.Circle(r)`。
- 同一模式里变量不能重复绑定；绑定只在对应分支内可见。
- `bool`、enum、struct、list（`[]`/`[x]`/`[head, ..rest]` 组合）等可判定穷尽的类型会在 `gloam check` 时检查遗漏，其它类型（`int`/`str`/`any` 等）需要 `_` 或变量兜底。
- 带负载 enum 的值是 `{"$enum": "Shape.Circle", ...字段}` 的字典，相等比较、JSON 序列化都可用；无负载变体仍是字符串常量。
- 分支体可以是 `{ ... }` 块或单个表达式；分支里的 `break`/`continue`/`return` 与普通控制流一致。

## 日志分析

### 模式匹配 `match`

模板匹配整行；`{name: kind}` 抽取变量，`{_}` 跳过任意文本，`{{` / `}}` 表示字面花括号。`kind` 可以是 `word`、`str`、`int`、`float`、`duration`，绑定变量的静态类型随之确定。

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

模板模式下 `_ => {}` 是默认分支，必须写在最后（值模式 `match` 见上文，`_` 可放在任意位置）。

### 启动时序检查 `expect timeline`

检查一组事件是否按顺序出现，且每步距上一步不超过 `within` 时限：

```
expect timeline args()[0] {
    "audio_service_base_init"
    "pil_enable_fault_monitor"        within 5s
    "Started Audio Service Daemon"    within 30s
}
print("音频服务启动正常");
```

- 支持两种时间戳：`dmesg` 风格的开机秒数 `[   12.345678]`，以及 `journalctl` / `logcat` 风格的 `18:48:31.250`
- 超时会报告等待时长、限制、行号以及日志总时长；时间倒退（重启）也会报错

## 内置函数

| 类别 | 函数 |
|---|---|
| 输出 / 转换 | `print(...)`、`len(x)`、`typeof(x)`、`str(x)`、`to_int(x)`、`to_float(x)` |
| 列表 | `push(xs, x)`、`pop(xs)`、`sum(xs)`、`avg(xs)`、`min(xs)`、`max(xs)`、`sort(xs)`、`slice(xs, a, b)`、`concat(a, b)`、`unique(xs)`、`zip(a, b)`、`enumerate(xs)`、`delete(m, k)`、`values(m)`、`entries(m)` |
| 高阶函数 | `map(xs, f)`、`filter(xs, f)`、`reduce(xs, start, f)`、`sort_by(xs, cmp)` |
| 字典 / 字符串 | `keys(m)`、`contains(c, x)`、`split(s, sep)`、`trim(s)`、`replace(s, from, to)`、`starts_with(s, prefix)`、`ends_with(s, suffix)`、`upper(s)`、`lower(s)`、`find(s, sub)`、`index_of(s, sub)`、`join(xs, sep)`、`chars(s)`、`repeat(s, n)`、`ord(s)`、`chr(n)` |
| 数学 | `abs(x)`、`floor(x)`、`ceil(x)`、`round(x)`、`sqrt(x)`、`pow(base, exp)` |
| 时间 | `now()`、`parse_time(s)`、`format_time(dt, fmt)`、`sleep(d)` |
| 文件 | `read_lines(path)`、`write_file(path, text)`、`append_file(path, text)`、`read_text(path)`、`exists(path)`、`mkdir(path)`、`read_csv(path)`（表头为键的 map 列表）、`read_jsonl(path)`、`write_jsonl(path, rows)` |
| 命令行 / 系统 | `args()`、`env(name)`、`exec(cmd, args)` → `{code, stdout, stderr}`（沙箱下禁用） |
| 训练编排 | `import "std/train";`：`train.start`、`train.exec`、`train.metric`、`train.finish`、`train.metrics`、`train.runs`、`train.run` |
| 模型训练 | `import "std/train";`：`train.fit`、`train.predict`、`train.models`、`train.model`、`train.weights`、`train.layer_weights` |
| GPU（可选） | `cargo build --release --features cuda` 后 `import "std/gpu";`：张量 `gpu.from_list/upload/download/dims/value/to_list`、算子 `gpu.mm/activation/normalize/loss/view/t`、训练 `gpu.set_seed/dense/norm/conv/embed/self_attention/block/drop/flatten/set_training/net/fwd/trainable/opt_sgd/opt_adamw/update/score/dataset/batch/perm`，`GpuTensor` 类型与 `+ - * /`、一元 `-`、`==/!=` 运算符 |
| 张量 / 自动求导 | `import "std/nn";`：`nn.tensor`、`nn.zeros`、`nn.matmul`、`nn.transpose`、`nn.relu`、`nn.tanh`、`nn.softmax`、`nn.cross_entropy`、`nn.linear`、`nn.sequential`、`nn.forward`、`nn.params`、`nn.grad`、`nn.sgd`、`nn.adamw`、`nn.step`、`nn.table`、`nn.select`、`nn.randperm`、`nn.save`、`nn.load`、`nn.conv2d`、`nn.dropout`、`nn.train`、`nn.eval`、`nn.layer_norm`、`nn.embedding`、`nn.attention`、`nn.transformer_block`、`nn.gelu`、`nn.flatten`、`nn.tokenizer`、`nn.encode`、`nn.decode`、`nn.save_tokenizer`、`nn.load_tokenizer`、`nn.save_safetensors`、`nn.load_safetensors` |
| 正则 | `import "std/regex";`：`regex.is_match(text, pattern)`、`regex.find(text, pattern)` → `{start, end, text}` 或 `nil`、`regex.find_all(text, pattern)` → `[str]`、`regex.replace(text, pattern, replacement)`、`regex.split(text, pattern)`。支持字面量、`.`、`[a-z]`/`[^...]`、`\d \w \s \D \W \S`、`^ $`、`|`、`(...)`/`(?:...)`、`* + ? {m,n}`（可加 `?` 懒惰）；不含反向引用/环视，由 Pike VM 线性时间执行，不会回溯爆炸 |
| JSON | `to_json(x)`、`from_json(s)` |
| 错误 | `fail(msg)` |

`sum` / `avg` / `min` / `max` 对空列表会报错，使用前先判断 `len()`。

## 模块与依赖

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
- `import` 的路径相对**当前脚本所在目录**；`read_lines` 和 `expect timeline` 的路径相对**运行时的工作目录**
- 项目根目录的 `gloam.toml` 统一声明依赖（本地目录、单个 `.glm` 文件或 Git 仓库及 `rev`）：

```
[dependencies]
logs = "lib"                                       # 本地目录
kpi = "../shared/kpi.glm"                          # 单个文件
boot = { git = "https://example.com/boot.git", rev = "v1.0" }
```

```
gloam fetch      # 用系统 git 下载 Git 包到 .gloam/packages/，并写 gloam.lock 锁定 commit
```

运行脚本本身不联网。把 `gloam.toml` 和 `gloam.lock` 提交到仓库，`.gloam/` 不提交。

## 错误与调试

- `error[type]`：执行前类型检查就发现了问题，脚本一行都不会运行
- `error[runtime]`：运行到一半出错，报错会附带调用链，从内到外
- 常见错误：`index 0 out of bounds for length 0`（没传参就用 `args()[0]`）、`key ... not found`（先 `contains` 再取）、`cannot apply '+' to duration and int`（写成 `t + 5ms`）

## 训练编排（M0）

`import "std/train";` 把一次训练实验描述成一个值：`train.start(name, config)` 创建 `runs/<name>/`
并写入 `config.json`（配置）、`meta.json`（种子、配置哈希、数据文件哈希、时间），
`train.exec(exp, cmd, args)` 调用外部训练脚本（Python / Vesper 等）并把输出追加到 `command.log`，
`train.metric(exp, step, name, value)` 追加到 `metrics.jsonl`，`train.finish(exp, result)` 写 `result.json`，
同时在 `runs/index.jsonl` 记录一行，`gloam train list` 可列出。完整示例见 `examples/train_recipe.glm`。

```
import "std/train";

let config = {"model": {"hidden": 32}, "seed": 42, "lr": 0.001, "epochs": 3};
let exp = train.start("iris_mlp", config);
let r = train.exec(exp, "python", ["examples/train_mock.py", exp["config_path"]]);
train.metric(exp, 1, "loss", 0.5123);
train.finish(exp, {"exit_code": r["code"]});
print(exp["dir"], exp["config_hash"], exp["data_hash"]);
```

M0 只负责编排与记录，不做张量计算；Tensor / autograd 路线见 `TODO.md` 的 M1–M4。

## 进程内模型训练与查看（M1-lite）

`gloam-ai` 自带一个零依赖的小型 MLP 分类器（`gloam_ai::model`），不依赖 Python 或外部库：
`train.fit(name, rows, config)` 用 AdamW 训练 softmax 交叉熵分类器，模型保存到
`.gloam/models/<name>.json`。同样的 `seed` 会得到完全相同的权重。

```
import "std/train";

let rows = read_csv("examples/iris.csv");
let model = train.fit("iris_mlp", rows, {
    "label": "species",
    "features": ["sepal_length", "sepal_width", "petal_length", "petal_width"],
    "hidden": [16], "epochs": 60, "batch_size": 8, "lr": 0.05, "seed": 42,
});
print(model["shapes"], model["total_params"], model["metrics"]["accuracy"]);

let p = train.predict("iris_mlp", {"sepal_length": "5.0", "sepal_width": "3.4", "petal_length": "1.5", "petal_width": "0.2"});
print(p["label"], p["confidence"]);
```

配置项（除 `label` 外均可省略）：`features`（默认取除 `label` 外的全部列，排序）、`label`（标签列名）、
`hidden`（隐藏层大小列表，默认 `[16]`，空列表即线性 softmax）、`activation`（`relu`/`tanh`）、
`epochs`（20）、`batch_size`（16）、`lr`（0.01）、`weight_decay`（0.0001）、`seed`（42）、
`val_ratio`（0.2，按 seed 确定性切分留出集；0 表示不切分）。特征值必须是数字字符串。

- `train.fit` 返回模型摘要：`shapes`、`total_params`、`classes`、`metrics`（loss / accuracy / val_* / history）、`data_hash`、`config_hash`、`path`
- `train.models()` / `train.model(name)` 列出 / 读取摘要；`train.weights(name)` 与 `train.layer_weights(name, i)` 取原始权重和偏置
- `train.predict(name, row)` → `{label, confidence, probs: {类别: 概率}}`
- 完整示例见 `examples/train_iris.glm`；查看模型：`gloam model list`、`gloam model show iris_mlp`、`gloam model params iris_mlp --limit 8`

## 张量、自动求导与手写训练循环（`std/nn`，M1）

`import "std/nn";` 提供张量值、可微算子、隐式计算图反向传播和图/层封装，网络结构和训练循环都由 gloam 脚本自己写：

```
import "std/nn";

let rows = read_csv("examples/iris.csv");
let features = ["sepal_length", "sepal_width", "petal_length", "petal_width"];
let data = nn.table(rows, features, "species");
let x = data["x"];              // Tensor [60, 4]
let y = data["y"];              // Tensor [60]  类别索引

nn.seed(42);                     // 参数初始化的确定性种子
let net = nn.sequential([nn.linear(4, 16), "relu", nn.linear(16, 3)]);
let params = nn.params(net);     // [w0, b0, w1, b1]
let opt = nn.adamw(params, 0.02, 0.0001);

for epoch in 0..60 {
    let order = nn.randperm(data["samples"], epoch);
    let start = 0;
    while start < data["samples"] {
        let batch = nn.select(x, y, slice(order, start, start + 8));
        let logits = nn.forward(net, batch["x"]);
        let loss = nn.cross_entropy(logits, batch["y"]);
        nn.step(opt, nn.grad(loss, params));   // 反向传播并原地更新参数
        start += 8;
    }
}
let logits = nn.forward(net, x);
print(nn.item(nn.cross_entropy(logits, y)), nn.accuracy(logits, y));

// 保存后可用同一套查看器：gloam model show iris_mlp_script / gloam model params iris_mlp_script
nn.save("iris_mlp_script", net, {"features": features, "label": "species",
    "classes": data["classes"], "loss": 0.0, "accuracy": nn.accuracy(logits, y), "samples": 60});
```

- **精度模式**：默认 f64；在建模前调用 `nn.f32()` 后新建的张量改用 f32 存储（显存/内存减半，矩阵乘走 8 路 AVX2 f32 内核，1024×1024 矩阵乘约快 2 倍），逐元素算子仍在 f64 中计算再存回 f32；`nn.f64()` 恢复默认。已有张量保持各自的存储类型，读取时自动转换
- **Tensor**：`nn.tensor(嵌套列表)`、`nn.zeros(shape)`、`nn.ones(shape)`、`nn.shape(t)`、`nn.tolist(t)`、`nn.item(t)`（单元素）；静态类型注释 `Tensor` 可用（`let x: Tensor = ...`）。`+ - * /` 支持张量与张量或标量（NumPy 风格广播），一元 `-`，`==`/`!=` 比较数值
- **可微算子**：`nn.matmul`（2D）、`nn.transpose`、`nn.relu`、`nn.tanh`、`nn.softmax`（最后一维）、`nn.cross_entropy(logits, targets)`（`logits` 为 `[N, C]`，`targets` 为 `[N]` 类别索引或 `[N, C]` one-hot，返回 0 维张量）
- **自动求导**：算子结果记录父节点和反向规则，`nn.grad(loss, params)` 从标量 loss 反向传播，返回与参数同形状的梯度张量（loss 没用到的参数给全 0）
- **层与模型**（就是普通 map）：`nn.linear(in, out)`（Glorot 均匀初始化 + 零偏置，`nn.seed(n)` 控制确定性）、激活层可写成字符串 `"relu"` / `"tanh"` / `"softmax"`；`nn.sequential([...])`、`nn.forward(model, x)`、`nn.params(model)`
- **优化器**：`nn.sgd(params, lr)`、`nn.adamw(params, lr, weight_decay)`，`nn.step(opt, grads)` 原地更新参数（参数是共享张量，模型里的权重同步变化）
- **数据**：`nn.table(rows, features, label)` → `{x, y, classes, samples}`（类别按字母序）、`nn.randperm(n, seed)`、`nn.select(x, y, indices)`
- **保存与查看**：`nn.save(name, model, meta)` 写入 `.gloam/models/<name>.json`，`meta` 需要 `features`、`label`、`classes`，可选 `loss`/`accuracy`/`val_loss`/`val_accuracy`/`samples`/`activation`；之后 `gloam model show <name>`、`gloam model params <name>` 与 `train.fit` 的模型用法相同
- **语言模型**：`nn.bpe(texts, vocab_size)` 训练 BPE 分词（配合 `nn.encode`/`nn.decode`/`nn.save_tokenizer` 自动识别 merges）；`nn.pos_embed(max_len, dim)` 可学习位置编码；字符串层 `"flat_tokens"` 把 `[B, T, D]` 展平成 `[B*T, D]`；`nn.generate(model, prompt_ids, max_new, temperature, top_k)` 贪心/温度/top-k 采样续写（模型以 `embedding → pos_embed → transformer_block → "flat_tokens" → linear(D, vocab)` 组成，输出 `[seq, vocab]`）。示例见 `examples/train_lm.glm`
- **加载调用**：`nn.load(name)` 读回 `.gloam/models/<name>.json`（`nn.save` 和 `train.fit` 两种来源都支持），返回带 `features`/`classes`/`label` 的 sequential 模型，参数仍可求导（可继续训练）；配合 `nn.forward` / `nn.softmax` 做推理
- **卷积与归一化**：`nn.conv2d(in, out, k)`（NCHW、stride 1、无 padding，输入 `[N, C, H, W]`，权重 `[out, in, k, k]`）、`nn.layer_norm(d)`（最后一维）、`nn.flatten(x)` / 层 `"flatten"`（`[B, ...] -> [B, rest]`）、`nn.gelu(x)` / 层 `"gelu"`
- **Transformer 组件**：`nn.embedding(vocab, dim)`（输入为整数 id 张量，反向 scatter-add 到词表）、`nn.attention(d_model, heads, causal)`（多头缩放点积自注意力，输入 `[B, T, d_model]`）、`nn.transformer_block(d_model, heads, ff, causal)`（pre-LN 注意力 + 残差 + GELU FFN + 残差）；所有层都可放进 `nn.sequential`，参数自动进入 `nn.params`
- **Dropout**：`nn.dropout(p)` 默认训练模式生效（按 `nn.seed` 的随机流确定性采样 `1/(1-p)` 缩放），`nn.eval(model)` 关闭、`nn.train(model)` 重新打开（返回模型本身）
- **Tokenizer**：`nn.tokenizer(texts)` 构建字符级词表（按字符排序，确定性）；`nn.encode(tok, text)` → `[int]`、`nn.decode(tok, ids)` → `str`；`nn.save_tokenizer(name, tok)` / `nn.load_tokenizer(name)` 存取 `.gloam/models/<name>.tokenizer.json`
- **safetensors**：`nn.save_safetensors(name, model, meta)` 把任意层结构（含 conv2d / embedding / attention / transformer_block）写成 `.gloam/models/<name>.safetensors`（F32 张量 + `__metadata__` 中的层描述 JSON），`nn.load_safetensors(name)` 读回可调用模型；`train.fit`/`nn.save` 的 JSON 模型可用 `gloam model export <name> [--out file]` 导出为 safetensors。注意 `nn.save`（JSON 格式）只支持 linear/激活 MLP，遇到其他层会提示改用 `nn.save_safetensors`
- **GPU（可选 feature）**：`cargo build --release --features cuda` 后 `import "std/gpu";` 提供一等公民 `GpuTensor`（Candle CUDA，f32）：
  - 设备：`gpu.available()`、`gpu.device()`、`gpu.device_count()`
  - 传输：`gpu.from_list(嵌套列表)`、`gpu.upload(tensor)`、`gpu.download(g)`（回 CPU `Tensor`）、`gpu.dims(g)`、`gpu.value(g)`（单元素）、`gpu.to_list(g)`
  - 算子：`gpu.mm(a, b)`（2D 矩阵乘）、`gpu.activation(g, "relu"|"tanh"|"gelu"|"softmax")`、`gpu.normalize(x, weight, bias)`（LayerNorm）、`gpu.loss(logits, targets)`（交叉熵，索引或 one-hot）、`gpu.view(g, shape)`、`gpu.t(g)`（2D 转置）
  - 运算符：`+ - * /`（张量间广播或与 int/float 标量）、一元 `-`、`==`/`!=`；类型注解 `let g: GpuTensor = ...`
  - **GPU 训练**：`gpu.set_seed(n)`；层 `gpu.dense(in, out)`、`gpu.norm(d)`（LayerNorm）、`gpu.conv(in, out, k)`（2D 卷积，NCHW）、`gpu.embed(vocab, dim)`（词嵌入）、`gpu.pos_embed(max_len, dim)`（位置编码）、`gpu.self_attention(d_model, heads, causal)`（多头自注意力）、`gpu.block(d_model, heads, ff, causal)`（pre-LN Transformer block）、`gpu.drop(p)`（dropout，`gpu.set_training(net, false)` 关闭）；`gpu.net([...])` 还接受 `"relu"`/`"tanh"`/`"gelu"`/`"softmax"`/`"flatten"`/`"flat_tokens"`；`gpu.fwd(net, x)`（前向并记录计算图）、`gpu.trainable(net)`（全部参数 `GpuTensor`）、`gpu.opt_sgd(params, lr)` / `gpu.opt_adamw(params, lr, wd)`、`gpu.set_lr(opt, lr)` / `gpu.set_clip(opt, max_norm)`（学习率调度、全局梯度裁剪）、`gpu.update(opt, loss)`（在 GPU 上反向传播并原地更新参数）、`gpu.score(logits, targets)`（准确率）、`gpu.generate(net, prompt_ids, max_new, temperature, top_k)`（自回归采样续写）、`gpu.dataset(rows, features, label)`、`gpu.batch(x, y, indices)`、`gpu.perm(n, seed)`
  - 示例：`examples/gpu_matmul.glm`（算子/推理）、`examples/train_gpu.glm`（MLP 训练，iris 60 轮 loss 1.006→0.012、准确率 100%）、`examples/train_gpu_transformer.glm`（embedding + causal transformer_block + dense，10 步 loss 1.595→0.001）。默认构建中 `gpu.available()` 为 `false`，构造/运算返回“built without CUDA”错误。CUDA 版 exe 约 35MB 且运行时需要 `cudart64_12.dll`（CUDA bin 在 PATH 中），默认 exe 仍约 1.9MB
  - 本机（CUDA 12.2 + VS 2022）可用 `scripts/build_cuda.bat` 编译（已处理 nvcc 与 MSVC 14.43 的兼容性检查）
- **尚未做**：`std/nn` 层自动路由到 GPU（目前 GPU 训练用 `std/gpu` 的层构造器，CPU 训练用 `std/nn`）、bf16/f16、RoPE/位置编码、LoRA、Muon、BPE tokenizer
- 完整示例见 `examples/train_mlp.glm`；梯度正确性由 `src/tensor.rs` 的有限差分测试覆盖，VM 与树遍历后端结果一致

### 调用训练好的模型

**方式一：`train.fit` 训练的模型直接整行预测**

```
import "std/train";

let p = train.predict("iris_mlp", {
    "sepal_length": "5.0", "sepal_width": "3.4", "petal_length": "1.5", "petal_width": "0.2",
});
print(p["label"], p["confidence"], p["probs"]);   // setosa 0.999... {"setosa": ..., ...}
```

**方式二：任意已保存模型（`nn.save` 或 `train.fit`）用 `nn.load` 加载**

```
import "std/nn";

let net = nn.load("iris_demo");          // 或 "iris_mlp"
let x = nn.tensor([[5.0, 3.4, 1.5, 0.2]]);  // 特征顺序 = net["features"]
let logits = nn.forward(net, x);            // Tensor [1, 3]
let probs = nn.softmax(logits);             // Tensor [1, 3]，每行和为 1
print(nn.tolist(probs));
print(nn.accuracy(nn.forward(net, nn.table(read_csv("iris.csv"), net["features"], "species")["x"]),
                  nn.table(read_csv("iris.csv"), net["features"], "species")["y"]));
```

`nn.load` 返回的模型里 `params` 仍参与求导，所以加载后也能用 `nn.adamw` + `nn.step(nn.grad(...))` 继续微调。查看模型文件本身：`gloam model show <name>` / `gloam model params <name>`。

## AI 与成长层（gloam-ai）

仓库是一个 Cargo workspace：

- 根包 `gloam-lang`：语言实现与 `gloam` 命令
- `gloam-ai/`：AI 成长层（零依赖，不增加运行时体积），规划见 [TODO.md](TODO.md)

AI 永远是可选效果（`import "std/ai";` 或 `gloam do` 才会用到），配置写在项目根目录的 `gloam.toml`：

```
[ai]
base_url = "http://127.0.0.1:8000/v1"   # 默认本地 Vesper；https:// 需 --features tls 构建
model = "vesper"
api_key_env = "VESPER_API_KEY"           # 未设置时回退 GLOAM_AI_API_KEY / OPENAI_API_KEY
temperature = 0.0
max_tokens = 512
timeout_secs = 120
retries = 2                              # 仅对 I/O、HTTP 429/5xx 重试
```

```
import "std/ai";

let label = ai.classify("server crash on boot", ["bug", "question"]);  // -> "bug"
let answer = ai.ask("用一句话解释这段日志");                              // -> str
let ok = ai.judge("必须提到服务名", "audio 服务启动超时");                // -> bool；失败写入反例库
let best = ai.vote("这段日志属于哪类故障？", 3);                        // 多数投票
let reply = ai.chat([                                                  // 多轮对话（system/user/assistant）
    {"role": "system", "content": "be brief"},
    {"role": "user", "content": "hello"},
    {"role": "assistant", "content": "hi"},
    {"role": "user", "content": "再说一遍"},
]);

struct Incident { service: str, ms: int }
let inc = ai.extract("audio took 120ms", Incident);                    // struct 生成 JSON Schema 并校验；失败自动回喂错误重试 2 轮
print(inc.service, inc.ms);                                            // audio 120
```

现有能力：

- **配置与 Provider**：`[ai]` 配置 + 环境变量回退；OpenAI 兼容 `/chat/completions`（支持多轮 `messages`）；超时与重试；错误区分网络失败与模型返回格式错误；可选 `--features tls` 启用 `https://`（使用系统 TLS 栈）
- **录制/回放缓存**（`.gloam/ai-cache/`）：key 覆盖模型、prompt 版本、system、prompt、输入、temperature、max_tokens；`--offline` 只读缓存回放
- **技能库**（`.gloam/skills/`）：`<name>.glm` + `<name>.json`（签名、能力清单、状态 `draft`/`verified`/`reviewed`、溯源）；`import "skills/<name>.glm"` 可直接当模块复用；`add`/`promote`/`distill`/`do --save` 都会先跑 `gloam check`，源码漂移会被拒绝提升
- **溯源**：记录模型、prompt 版本、生成时间、源码指纹（FNV-1a）、来源 `ai`/`human`/`learned`
- **L2 蒸馏**：`ai.classify` / `ai.extract` 的成功调用记录到 `.gloam/ai-traces/<task>.jsonl`；`gloam skills distill <task> --kind classify|extract` 归纳确定性规则并在留出集（≥20 条）上验证，通过率 ≥95% 才生成 `learned` 技能（未命中样本由调用方回退到 AI）
- **失败反例库**（`.gloam/counterexamples/`）：`ai.judge` 判否时按行最小化后固化，可用 `gloam skills counterexamples` 查看
- **成长指标**（`.gloam/growth.json`）：任务数、技能命中率、AI 调用比、一次通过率、缓存命中率等由运行时与 `gloam do` 自动写入
- **`gloam do`**：先查技能库，命中且可运行则直接复用；否则调用模型生成脚本 → `gloam check` → 沙箱运行 → 带诊断自动修复（最多 3 轮）→ 可 `--save` 为 verified 技能

> 设计红线：未验证不入库、AI 永远是可选效果、一切可回滚、不运行时自改语法/语义。成长发生在技能库和模型上，约束来自编译器和测试。

## 限制

- 普通脚本可用 `exec(cmd, args)` 运行系统命令（`--sandbox` 与 `gloam do` 下禁用）；`adb` 等外部工具需自行安装
- 普通脚本不能发起网络请求；只有 AI 模块（`std/ai`、`gloam do`）会访问模型服务：`http://` 默认可用，`https://` 需要 `cargo build --release --features tls`（默认零依赖构建仍只支持 http），`gloam fetch` 使用系统 git
- `int` 与 `float` 不会隐式互转，需显式 `to_int` / `to_float`
- 没有类、继承、方法或泛型；`struct` 是构造器（运行时为 map），`enum` 支持无负载变体与带负载构造函数（运行时为字符串 / 带 `$enum` 标记的 map）
- `std/regex` 是 RE2 风格子集：不支持反向引用与环视；`match` 的值模式暂不支持分支守卫与 `|` 或模式
- 异常仍是字符串消息，没有自定义错误类型，也没有 `finally`/`defer`
- 脚本可以读写本机任意文件：运行别人的脚本或共享/Git 上的包前请先看内容

## 与 Python 对比

**性能**（同一台机器：Intel i7-14650HX / Windows 11，Python 3.13.3，release 构建；每次取 5 次最好成绩，包含进程启动；不同机器/散热条件下数值会有波动，仅作量级参考）：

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

**张量 / 训练**（同一台机器，CPU；`nn.f32()` 为 f32 存储 + f32 AVX2 内核）：

| 场景 | gloam | numpy / PyTorch |
|---|---|---|
| 1024×1024 f64 矩阵乘（多线程） | 9.7 ms | numpy f64 8.5 ms；torch f64 5.8 ms |
| 1024×1024 f32 矩阵乘（多线程，`nn.f32()`） | 5.0 ms | torch f32 2.9 ms（gloam 慢约 1.7×，已快于 numpy f64） |
| 中等 Transformer 训练（T=128, D=128, 2 层, 5 步） | 0.157 s（f32）/ 0.172 s（f64） | PyTorch CPU 单线程 0.02–0.08 s（含融合注意力） |
| 极小 Transformer 训练 30 步 + 生成（T=24, D=48） | 0.19 s | PyTorch 单线程约 1.9 s、多线程约 0.12 s |

实现要点：VM 在循环体不含闭包时复用单个环境（省掉每轮一次环境分配与 GC 登记）、调用路径使用环境池化 / 栈上参数校验 / 原生调用零拷贝、算术走内联整数快路径、GC 触发改为无锁布尔位；矩阵乘运行时检测 AVX2+FMA，4×8（f64）/4×16（f32）分块微内核 + B 面板打包 + 多线程；`linear` 融合、`matmul_t` 免转置物化、`nn.generate` 关闭建图。日志模板匹配是 O(模板×行长) 的动态规划，不回溯。

**语言与工程能力对比**

| 维度 | gloam | Python |
|---|---|---|
| 部署 | 单文件 exe，零运行时依赖 | 需要解释器 + venv/依赖管理 |
| 类型检查 | 内置渐进类型，执行前 `gloam check` 报错；`int`/`float` 不混算、整数溢出报错；双后端行为对拍 | 动态类型，静态检查靠 mypy/pyright 等外部工具 |
| 模式匹配 | 日志模板（类型化捕获）+ 值模式（字面量/列表/字典/struct/带负载 enum），穷尽性编译期检查 | 3.10+ `match/case` 有守卫与 `|`，但无穷尽性/静态类型检查 |
| 函数参数 | 位置参数 + 默认值 + 命名参数（`struct`、`std/*` 模块同样支持） | 同左，另有 `*args`/`**kwargs`、重载风格 |
| 领域构造 | `duration`/`datetime` 独立类型、`expect timeline`、`std/regex` 内置 | 需库（re/datetime）或手写 |
| AI 工作流 | `std/ai` + 录制回放缓存 + 沙箱 + 技能库/蒸馏/`gloam do` 一体化，可离线复现 | 需自行组合 SDK、缓存与沙箱 |
| 训练 DSL | `std/nn`（f64/f32、AVX2、自动求导）+ `std/train` 零安装；可选 CUDA `std/gpu` | numpy/PyTorch 生态完整、大规模训练与丰富算子 |
| 缺少的 | 类/方法/泛型、异常类型与 `finally`、生成器/推导式、线程/async、文件系统/HTTP/数据库等标准库模块、包生态 | — |
| 正则在逐行短文本上 | 比 Python 的 C 实现慢约 2–3× | Python 更快 |
| 循环/函数调用 | 循环与闭包高阶函数已快于 CPython；函数调用已基本追平 | 热循环仍非常强（3.13 特化解释器） |
| 大矩阵/大模型训练 | 与 OpenBLAS 单线程同级，f32 接近但仍慢于 torch 多线程 + oneDNN | PyTorch 更快，生态更全 |

## 示例

`examples/` 目录下的脚本都可以直接运行：

```bash
gloam examples/demo.glm
gloam examples/startup_timeouts.glm examples/sample.log
gloam examples/count_errors.glm examples/sample.log
```

## 许可证

MIT OR Apache-2.0
