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
| `gloam skills list` | 列出 `.gloam/skills/` 里已保存的 AI 技能 |
| `gloam skills show <name>` / `verify <name>` / `remove <name>` | 查看元数据 / 校验源码哈希 / 删除技能 |
| `gloam --version` / `gloam --help` | 版本号 / 用法 |

- `--vm` / `--tree` 用来切换后端，必须写在脚本路径**之前**（默认 `--vm`）。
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

类型写法：`int`、`float`、`bool`、`str`、`nil`、`any`、`[T]`、`{K: V}`、`fn(A) -> R`、`duration`，以及 `struct` / `enum` 名字。`any` 是渐进类型的逃生口，与任何类型兼容。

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

### 字符串与格式化

```
let name = "Gloam";
print(f"hello {name}, 1 + 2 = {1 + 2}");   // f"..." 插值
"a,b".split(",");  " x ".trim();  "abc".starts_with("a");
"audio_umd".replace("_", "-");     contains("hello", "ell");
```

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
```

### struct 与 enum

```
struct Point { x: int, y: int }
let p = Point(3, 4);
print(p.x, p.y);                 // 3 4，运行时是字典 {"x": 3, "y": 4}

enum Level { Info, Warn, Error }
let lv: Level = Level.Warn;      // 变体是常量，值为 "Level.Warn"
```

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

`_ => {}` 是默认分支，必须写在最后。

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
| 列表 | `push(xs, x)`、`pop(xs)`、`sum(xs)`、`avg(xs)`、`min(xs)`、`max(xs)`、`sort(xs)` |
| 高阶函数 | `map(xs, f)`、`filter(xs, f)`、`reduce(xs, start, f)` |
| 字典 / 字符串 | `keys(m)`、`contains(c, x)`、`split(s, sep)`、`trim(s)`、`replace(s, from, to)`、`starts_with(s, prefix)` |
| 文件 | `read_lines(path)`、`write_file(path, text)`、`append_file(path, text)` |
| 命令行 | `args()` |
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

## AI 与成长层（gloam-ai）

仓库是一个 Cargo workspace：

- 根包 `gloam-lang`：语言实现与 `gloam` 命令
- `gloam-ai/`：AI 成长层（零依赖，不增加运行时体积），规划见 [TODO.md](TODO.md)

现有能力：

- **技能库**（`.gloam/skills/`）：每个 AI 生成的函数保存为 `<name>.glm` + `<name>.json`（签名、能力清单 `pure`/`net`/`ai`、状态 `draft`/`verified`/`reviewed`、来源信息）
- **溯源**：记录生成模型、prompt 版本、生成时间、源码指纹（FNV-1a），`gloam skills verify` 可检测源码是否被改动
- **录制/回放缓存**（`.gloam/ai-cache/`）：key 由模型、prompt 版本、prompt 和输入组成，用于可复现的离线回放
- **AI 蒸馏规则**：`ai.*` 的重复调用只有在留出集 ≥ 20 且通过率 ≥ 95% 时才允许升级为确定性实现
- **成长指标**（`.gloam/growth.json`）：任务数、技能命中率、AI 调用比、一次通过率、缓存命中率等
- **Provider 桥**：`VesperProvider` 走 OpenAI 兼容的 `/chat/completions`，默认本地 Vesper `http://127.0.0.1:8000/v1`（内置传输仅支持 `http://`，HTTPS 端点请经本地代理）

> 设计红线：未验证不入库、AI 永远是可选效果、一切可回滚、不运行时自改语法/语义。成长发生在技能库和模型上，约束来自编译器和测试。

## 限制

- 不能执行系统命令（如 `adb`），需先把日志导出到本机
- 不能发起网络请求（`gloam fetch` 除外）
- `int` 与 `float` 不会隐式互转，需显式 `to_int` / `to_float`
- 没有继承或对象方法；`struct` 是构造器，`enum` 是常量集合
- `match` 只匹配字符串行，不能匹配任意值
- 脚本可以读写本机任意文件：运行别人的脚本或共享/Git 上的包前请先看内容

## 示例

`examples/` 目录下的脚本都可以直接运行：

```bash
gloam examples/demo.glm
gloam examples/startup_timeouts.glm examples/sample.log
gloam examples/count_errors.glm examples/sample.log
```

## 许可证

MIT OR Apache-2.0
