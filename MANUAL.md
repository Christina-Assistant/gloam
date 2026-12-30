# Gloam 使用手册

Gloam（暮光）是用来分析日志和做检查的脚本语言。类型可写可不写，写了就在执行前检查。
本手册讲怎么用；语法细节见 [SYNTAX.md](SYNTAX.md)。

> 代码尚未编译验证。本手册按源码编写，示例和提示信息都没有实际运行过。

## 1. 安装

需要 Rust 工具链（Windows 上一般还需要 MSVC 生成工具）。在项目目录运行：

```bash
cargo test                  # 运行测试
cargo build --release       # 生成 target/release/gloam（Windows 为 gloam.exe）
```

把生成的程序放到 `PATH` 里的任意目录即可。引用 Git 仓库里的包还需要装 `git`。

## 2. 第一个脚本

保存为 `hello.glm`：

```
let name = "world";
if args().len() > 0 { name = args()[0]; }
print("hello,", name);
```

```bash
gloam hello.glm             # hello, world
gloam hello.glm Gloam       # hello, Gloam
```

## 3. 命令

| 命令 | 作用 |
|---|---|
| `gloam 脚本 [参数...]` | 运行脚本，参数用 `args()` 取 |
| `gloam run 脚本 [参数...]` | 同上 |
| `gloam check 脚本` | 只做类型检查，通过时输出 `脚本: ok` |
| `gloam repl` | 交互模式 |
| `gloam` | 运行演示后进入交互模式 |
| `gloam fetch` | 下载 `gloam.toml` 里的 Git 包 |
| `gloam --version` | 版本号 |

`--tree` 换用树遍历解释器，要写在脚本路径**之前**。
退出码：0 成功，1 脚本出错，2 命令写错。

**交互模式：** 括号没闭合时自动换行续写，空行强制提交。`:type 表达式` 看类型，`:reset` 清空定义，`:exit` 退出。

**建议的习惯：** 改完脚本先 `gloam check`，拼错字段名、类型不对这类问题不用读日志就能发现。

## 4. 常见任务

### 找出启动超时的模块

```
let limits = {"camera": 500ms, "audio": 2s};
let slow = 0;

for line in read_lines(args()[0]) {
    match line {
        "{_}{name: word} ready in {t: duration}" => {
            if limits.contains(name) && t > limits[name] {
                print("超时:", name, t);        // 时间按毫秒显示
                slow += 1;
            }
        }
        _ => {}
    }
}
print("超时项:", slow);
```

### 按模块统计错误行

```
let count: {str: int} = {};

for line in read_lines(args()[0]) {
    match line {
        "{_}ERROR {module: word}: {_}" => {
            if !count.contains(module) { count[module] = 0; }
            count[module] += 1;
        }
        _ => {}
    }
}
for module in count { print(module, count[module]); }
```

### 检查启动顺序和间隔

以音频服务启动为例，日志用 `journalctl` 导出：

```
expect timeline args()[0] {
    "audio_service_base_init"
    "pil_enable_fault_monitor"        within 5s
    "Started Audio Service Daemon"    within 30s
}
print("音频服务启动正常");
```

服务卡住时，预期的提示是：

```
timeline: 'Started Audio Service Daemon' never appeared after 'pil_enable_fault_monitor' (line 2); the log goes on for 89s
```

### 只算数值，不逐行打印

```
let times: [duration] = [];
for line in read_lines(args()[0]) {
    match line { "{_}boot done in {t: duration}" => { times.push(t); } _ => {} }
}
if times.len() > 0 {
    print("次数", times.len(), "最长", times.max(), "平均", times.avg());
} else {
    print("没有匹配到任何行");
}
```

## 5. 代码复用

### 拆成多个文件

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

### 统一管理依赖

项目根目录放 `gloam.toml`：

```
[dependencies]
logs = "lib"
team = "\\server\share\gloam\team.glm"
boot = { git = "https://github.com/someone/gloam-boot.git", rev = "v1.0" }
```

```bash
gloam fetch                 # 只有 Git 包需要
```

```
import "logs/boot.glm";
import "team";
import "boot";
```

把 `gloam.toml` 和 `gloam.lock` 提交到仓库，`.gloam/` 不提交。

## 6. 遇到问题

| 提示 | 原因和处理 |
|---|---|
| `index 0 out of bounds for length 0` | 常见于没传参数就用 `args()[0]`，先判断 `args().len()` |
| `key ... not found` | 字典里没有这个键，先用 `contains` 判断 |
| `max() of an empty list` | 一行都没匹配到，先判断 `len()` |
| `cannot apply '+' to duration and int` | 时间和纯数字混算，写成 `t + 5ms` |
| `variable 'x' expects int, got float` | `int`、`float` 不能混用，用 `to_int`、`to_float` |
| `unknown type 'X'` | `struct` 或 `enum` 没有声明 |
| `package 'x' is not downloaded` | 执行 `gloam fetch` |
| `cannot import ...` | 看括号里的实际路径是否正确 |
| `match` 一直匹配不到 | 模板要匹配整行，前后加 `{_}`；花括号写两个 |

**两种路径的起点不同：** `import` 从当前脚本文件所在目录算起；`read_lines` 和 `expect timeline` 从运行命令时所在的目录算起。

**读懂报错：** `error[type]` 表示执行前就发现了问题，脚本一行都没跑；`error[runtime]` 表示运行到一半出错。`= in '函数名', called at ...` 是调用链，从内到外。

## 7. 现在做不到的

- 不能执行系统命令或 `adb`，要先把日志导出到本机。
- 没捕获的运行时错误会结束脚本，需要继续执行的地方用 `try { } catch e { }`。
- 不识别没有时间戳的日志间隔。

## 8. 安全提示

脚本能读取和**覆盖写入**本机任意文件。运行别人的脚本、引用共享盘或 Git 上的包之前，先看一遍内容。
