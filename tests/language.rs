//! Programs that must give the same result on both backends (VM and tree-walker).

use gloam_lang::{eval_to_string_with, run_captured_with, Backend};

/// Run `src` on both backends; they must agree and both succeed.
fn eval(src: &str) -> String {
    let vm = eval_to_string_with(Backend::Vm, src).unwrap_or_else(|e| panic!("vm failed: {e}\nsource: {src}"));
    let tree = eval_to_string_with(Backend::Tree, src).unwrap_or_else(|e| panic!("tree failed: {e}\nsource: {src}"));
    assert_eq!(vm, tree, "backends disagree on: {src}");
    vm
}

/// Run `src` on both backends; both must fail with the same message.
fn eval_err(src: &str) -> String {
    let vm = eval_to_string_with(Backend::Vm, src).expect_err("vm unexpectedly succeeded");
    let tree = eval_to_string_with(Backend::Tree, src).expect_err("tree unexpectedly succeeded");
    assert_eq!(vm, tree, "backends disagree on: {src}");
    vm
}

#[test]
fn strings() {
    assert_eq!(eval(r#""audio.log".ends_with(".log")"#), "true");
    assert_eq!(eval(r#""Audio".upper()"#), "\"AUDIO\"");
    assert_eq!(eval(r#""Audio".lower()"#), "\"audio\"");
    assert_eq!(eval(r#""héllo".find("l")"#), "2");
    assert_eq!(eval(r#""abc".index_of("z")"#), "-1");
    assert_eq!(eval(r#"["a", "b", "c"].join("-")"#), "\"a-b-c\"");
    assert_eq!(eval(r#""abc".chars()"#), "[\"a\", \"b\", \"c\"]");
    assert_eq!(eval(r#""ab".repeat(3)"#), "\"ababab\"");
    assert_eq!(eval(r#""A".ord()"#), "65");
    assert_eq!(eval(r#"chr(0x4e2d)"#), "\"中\"");
    assert_eq!(eval(r#""hello"[1..4]"#), "\"ell\"");
    assert_eq!(eval(r#""héllo"[1..3]"#), "\"él\"");
    assert_eq!(eval(r#"slice("hello", -3, 5)"#), "\"llo\"");
}

#[test]
fn collections() {
    assert_eq!(eval(r#"values({"a": 1, "b": 2})"#), "[1, 2]");
    assert_eq!(eval(r#"entries({"a": 1, "b": 2})"#), "[[\"a\", 1], [\"b\", 2]]");
    assert_eq!(
        eval(r#"let m = {"a": 1, "b": 2}; delete(m, "a"); [m.contains("a"), len(m)]"#),
        "[false, 1]"
    );
    assert_eq!(eval(r#"delete({"a": 1}, "z")"#), "false");
    assert_eq!(eval(r#"concat([1, 2], [3])"#), "[1, 2, 3]");
    assert_eq!(eval(r#"concat("ab", "cd")"#), "\"abcd\"");
    assert_eq!(eval(r#"unique([3, 1, 3, 2, 1])"#), "[3, 1, 2]");
    assert_eq!(eval(r#"zip([1, 2, 3], ["a", "b"])"#), "[[1, \"a\"], [2, \"b\"]]");
    assert_eq!(eval(r#"enumerate(["x", "y"])"#), "[[0, \"x\"], [1, \"y\"]]");
    assert_eq!(eval(r#"[10, 20, 30, 40][1..3]"#), "[20, 30]");
    assert_eq!(eval(r#"[1, 2, 3, 4][-2..4]"#), "[3, 4]");
    assert_eq!(eval(r#"[1, 2, 3][2..1]"#), "[]");
    assert_eq!(eval(r#"sort_by([3, 1, 2], fn(a, b) => a - b)"#), "[1, 2, 3]");
    assert_eq!(eval(r#"sort_by(["aa", "b", "ccc"], fn(a, b) => b.len() - a.len())"#), "[\"ccc\", \"aa\", \"b\"]");
}

#[test]
fn math_and_bits() {
    assert_eq!(eval("abs(-5)"), "5");
    assert_eq!(eval("abs(-1.5)"), "1.5");
    assert_eq!(eval("floor(1.7)"), "1");
    assert_eq!(eval("ceil(1.2)"), "2");
    assert_eq!(eval("round(2.5)"), "3");
    assert_eq!(eval("sqrt(9)"), "3.0");
    assert_eq!(eval("pow(2, 10)"), "1024.0");
    assert_eq!(eval("6 & 3"), "2");
    assert_eq!(eval("6 | 1"), "7");
    assert_eq!(eval("6 ^ 3"), "5");
    assert_eq!(eval("1 << 4"), "16");
    assert_eq!(eval("256 >> 2"), "64");
    // Precedence: `&` binds tighter than `|`, shifts tighter than `+`.
    assert_eq!(eval("1 | 2 & 0"), "1");
    assert_eq!(eval("1 + 2 << 3"), "24");
    assert_eq!(eval("-16 >> 2"), "-4");
    assert!(eval_err("1 << 64").contains("shift amount"));
    assert!(eval_err("1 & 2.0").contains("cannot apply '&'"));
    assert!(eval_err("sqrt(-1)").contains("negative"));
}

#[test]
fn pipe_operator() {
    assert_eq!(eval("5 |> str"), "\"5\"");
    assert_eq!(eval("[1, 2, 3, 4] |> filter(fn(x) => x % 2 == 0) |> map(fn(x) => x * 10) |> len()"), "2");
    assert_eq!(eval(r#""a,b,c" |> split(",") |> len()"#), "3");
    assert_eq!(eval("3 |> pow(2)"), "9.0");
    assert_eq!(eval("fn add3(a, b, c) => a + b + c; 1 |> add3(2, 3)"), "6");
}

#[test]
fn datetime() {
    assert_eq!(eval(r#"parse_time("1970-01-01")"#), "0");
    assert_eq!(
        eval(r#"parse_time("2024-01-02 03:04:05") |> format_time("%Y/%m/%d %H:%M:%S")"#),
        "\"2024/01/02 03:04:05\""
    );
    assert_eq!(eval(r#"format_time(parse_time("2024-02-29T23:59:59Z"), "%F %T")"#), "\"2024-02-29 23:59:59\"");
    let src = r#"
        let d: datetime = parse_time("2024-01-01");
        let e: datetime = d + 1h + 30s;
        let gap: duration = e - d;
        [format_time(e, "%H:%M:%S"), gap == 3630s, e > d]
    "#;
    assert_eq!(eval(src), "[\"01:00:30\", true, true]");
    assert!(eval_err(r#"parse_time("2024-02-30")"#).contains("cannot parse time"));
    assert!(eval_err(r#"let d: datetime = 5;"#).contains("expects datetime"));
    assert!(eval_err(r#"parse_time("2024-01-01") + parse_time("2024-01-01")"#).contains("cannot apply '+'"));
}

#[test]
fn existing_semantics_still_hold() {
    // Types between numbers and durations/datetimes stay separate.
    assert!(eval_err("1 + 2s").contains("cannot apply '+'"));
    assert_eq!(eval("1s + 500ms"), "1500");
    assert_eq!(eval("[1, 2, 3].map(fn(x) => x * 2)"), "[2, 4, 6]");
}

#[test]
fn std_modules_have_isolated_names_and_locals_do_not_shadow_them() {
    // Locals named like std functions (`shape`, `params`, `loss`) must not break
    // `nn.shape(...)`, and `std/nn` + `std/train` can be imported together.
    let src = r#"
import "std/nn";
import "std/train";
let shape = "local";
let params = [1, 2];
let loss = 3;
let x = nn.zeros([2, 3]);
nn.shape(x)
"#;
    assert_eq!(eval(src), "[2, 3]");
    // `train.params` is kept as an alias of `train.weights`.
    let dir = std::env::temp_dir().join(format!("gloam-shadow-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let rows = "a,b,species\n0.0,0.0,left\n0.1,0.1,left\n5.0,5.0,right\n5.1,5.1,right\n";
    std::fs::write(dir.join("data.csv"), rows).unwrap();
    let script = r#"
import "std/train";
let rows = read_csv("data.csv");
let params = "local";
let model = train.fit("m", rows, {"label": "species", "hidden": [4], "epochs": 5, "lr": 0.05, "seed": 1});
print(len(train.params("m")["layers"]), len(train.weights("m")["layers"]), len(train.layer_params("m", 0)["layers"]));
"#;
    std::fs::write(dir.join("s.glm"), script).unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_gloam"))
        .arg("s.glm")
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout), "2 2 1\n");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn fstring_format_specs() {
    let src = r#"
let x = 3.14159;
let n = 7;
let s = "hi";
let neg = -2.5;
f"[{x:.2f}][{n:03d}][{n:+d}][{n:x}][{s:>5}][{x:8.3f}][{neg:06.1f}][{x:.1%}]"
"#;
    assert_eq!(
        eval(src),
        "\"[3.14][007][+7][7][   hi][   3.142][-002.5][314.2%]\""
    );
    assert!(eval_err(r#"f"{1.5:d}""#).contains("cannot format float"));
    assert!(eval_err(r#"let s = "a"; f"{s:.2f}""#).contains("cannot format"));
}

#[test]
fn diagnostics_suggest_near_matches() {
    let err = eval_err("let total = 1;\nprint(totl);\n");
    assert!(err.contains("undefined variable 'totl'") && err.contains("did you mean 'total'"), "{err}");
    let err = eval_err("import \"std/nn\";\nnn.forwardr(1, 2);\n");
    assert!(err.contains("module 'nn' has no function 'forwardr'") && err.contains("nn.forward"), "{err}");
    let err = eval_err("struct P { x: int, y: int }\nlet p = P(1, 2);\nprint(p.z);\n");
    assert!(err.contains("struct 'P' has no field 'z'") && err.contains("did you mean"), "{err}");
}

#[test]
fn default_parameters() {
    let src = r#"
fn greet(name: str, greeting: str = "hello") -> str { return greeting + " " + name; }
print(greet("bob"));
print(greet("bob", "hi"));
fn ladder(a: int, b: int = a + 1, c: int = b * 2) -> int { return c; }
print(ladder(3), ladder(3, 10), ladder(3, c: 99));
fn add(a: int, b: int) -> int => a + b;
fn via(x: int, y: int = add(x, 1)) -> int => y;
print(via(4), via(4, 1));
let f = fn(a, b = 10) => a + b;
print(f(1), f(1, 2), f(b: 20, a: 3));
fn wrap(s: str, prefix: str = ">") -> str => prefix + s;
print("hi" |> wrap(prefix: ": "));
fn push1(xs: [int] = []) -> int { xs.push(1); return len(xs); }
print(push1(), push1());
let g: any = fn(a: int, b: int = 2) -> int => a * b;
print(g(5), g(b: 3, a: 5));
fn inc(x: int, by: int = 1) -> int => x + by;
let h: fn(int) -> int = inc;
let k: fn(int, int) -> int = inc;
print(h(4), k(1, 2));
struct Point { x: int, y: int }
let p = Point(y: 2, x: 1);
print(p.x * 10 + p.y);
"#;
    let vm = run_captured_with(Backend::Vm, src, "t.glm");
    let tree = run_captured_with(Backend::Tree, src, "t.glm");
    assert_eq!(vm, tree, "backends disagree");
    assert_eq!(vm, "hello bob\nhi bob\n8 20 99\n5 1\n11 3 23\n: hi\n1 1\n10 15\n5 3\n12\n");
    assert!(eval_err("fn bad(x: int = \"a\") -> int => x;\nbad();").contains("default for 'x' must be int"));
    assert!(eval_err("fn bad(a = 1, b) => a;").contains("needs a default"));
    assert!(eval_err("fn f(a: int, b: int) -> int => a + b;\nf(a: 1, c: 2);").contains("unknown parameter 'c'"));
    assert!(eval_err("fn f(a: int, b: int) -> int => a + b;\nf(1, a: 2);").contains("argument 'a' was given more than once"));
    assert!(eval_err("fn f(a: int, b: int) -> int => a + b;\nf(b: 2);").contains("missing argument 'a'"));
    assert!(eval_err("fn f(a: int, b: int) -> int => a + b;\nf(b: 2, 1);").contains("positional argument follows a named argument"));
    assert!(eval_err("fn f(a: int, b: int = 2) -> int => a + b;\nf(1, 2, 3);").contains("expected at most 2 arguments"));
    assert!(eval_err("fn f(a: int = 1, b: str = \"x\") { return b; }\nf(a: \"no\");").contains("argument 1 expects int"));
    assert!(eval_err("let g: any = fn(a: int) => a;\ng(z: 1);").contains("unknown parameter 'z'"));
    assert!(eval_err("print(x: 1);").contains("does not accept named arguments"));
    assert!(eval_err("fn f(a: int, b: int) -> int => a + b;\nf(a: 1, b: 2, c: 3);").contains("unknown parameter 'c'"));
}

#[test]
fn named_arguments_reach_std_modules() {
    let src = r#"
import "std/nn";
let layer = nn.linear(outputs: 3, inputs: 2);
let x = nn.tensor([[1.0, 2.0]]);
let y = nn.forward(layer, x);
nn.shape(y)
"#;
    assert_eq!(eval(src), "[1, 3]");
    assert!(eval_err("import \"std/nn\";\nnn.linear(inputs: 2, nope: 3);").contains("unknown parameter 'nope'"));
}

fn captured(src: &str) -> String {
    let vm = run_captured_with(Backend::Vm, src, "t.glm");
    let tree = run_captured_with(Backend::Tree, src, "t.glm");
    assert_eq!(vm, tree, "backends disagree on: {src}");
    vm
}

#[test]
fn structured_match_on_values_lists_and_maps() {
    let src = r#"
fn describe(n: int) -> str {
    match n {
        0 => { return "zero"; }
        1 => { return "one"; }
        _ => { return "many"; }
    }
}
fn flag(b: bool) -> int {
    match b {
        true => { 1 }
        false => { 0 }
    }
}
fn sign(n: int) -> str {
    match n {
        0 => { "zero" }
        _ => { if n > 0 { "pos" } else { "neg" } }
    }
}
fn sum_first(xs: [int]) -> int {
    match xs {
        [] => { return 0; }
        [x] => { return x; }
        [head, ..tail] => { return head + len(tail); }
    }
}
print(describe(0), describe(1), describe(7));
print(flag(true), flag(false));
print(sign(-3), sign(0), sign(4));
print(sum_first([]), sum_first([5]), sum_first([1, 2, 3]));

let xs = [1, 2, 3, 4];
let total = 0;
for x in xs {
    match x {
        2 => { continue; }
        4 => { break; }
        _ => { total += x; }
    }
}
let x = 10;
let seen = 0;
match 5 {
    x => { seen = x; }
}
print(total, seen, x);

let calls = 0;
fn next() -> int { calls += 1; return calls; }
let label = "";
match next() {
    1 => { label = "one"; }
    _ => { label = "other"; }
}
let ev = from_json("{\"kind\": \"error\", \"service\": \"api\", \"ms\": 120}");
let desc = "";
match ev {
    {"kind": "error", "service": svc, "ms": ms} => { desc = f"err {svc} {ms}"; }
    {"kind": "ok"} => { desc = "ok"; }
    _ => { desc = "other"; }
}
let nested = from_json("[1, [2, 3], 4]");
let flat = "";
match nested {
    [a, [b, c], ..rest] => { flat = f"{a} {b} {c} {len(rest)}"; }
    _ => { flat = "no"; }
}
print(calls, label, desc, flat);
"#;
    assert_eq!(
        captured(src),
        "zero one many\n1 0\nneg zero pos\n0 5 3\n4 5 10\n1 one err api 120 1 2 3 1\n"
    );
}

#[test]
fn structured_match_on_structs_and_payload_enums() {
    let src = r#"
struct Point { x: int, y: int }
fn px(p: Point) -> int {
    match p {
        Point { x, y: _ } => { return x; }
    }
}
let made = 0;
let p = Point(y: 2, x: 1);
match p {
    Point { x: a, y: b } => { made = a * 10 + b; }
}
let q = Point(3, 4);
match q {
    Point { x, .. } => { made += x; }
}
print(px(p), made);

enum Shape { Circle(radius: float), Rect(w: float, h: float), Empty }
fn area(s: Shape) -> float {
    match s {
        Shape.Circle(r) => { return 3.0 * r * r; }
        Shape.Rect(w, h) => { return w * h; }
        Shape.Empty => { return 0.0; }
    }
}
fn kind(s: Shape) -> str {
    match s {
        Shape.Circle(0.0) => { "point" }
        Shape.Circle(_) => { "circle" }
        Shape.Rect(w, h) => { if w == h { "square" } else { "rect" } }
        Shape.Empty => { "empty" }
    }
}
let c = Shape.Circle(radius: 2.0);
let r = Shape.Rect(h: 4.0, w: 3.0);
let e = Shape.Empty;
print(area(c), area(r), area(e));
print(kind(Shape.Circle(0.0)), kind(c), kind(Shape.Rect(2.0, 2.0)), kind(r), kind(e));
print(c == Shape.Circle(2.0), e == Shape.Empty, typeof(e));

let hits = 0;
for line in ["a ERROR api: boom", "ok"] {
    match line {
        "{_}ERROR {module: word}: {_}" => { hits += 1; }
        _ => {}
    }
}
print(hits);
"#;
    assert_eq!(
        captured(src),
        "1 15\n12.0 12.0 0.0\npoint circle square rect empty\ntrue true str\n1\n"
    );
}

#[test]
fn structured_match_errors() {
    let cases: &[(&str, &str)] = &[
        (
            "enum Color { Red, Green, Blue }\nlet c = Color.Red;\nmatch c { Color.Red => {} Color.Green => {} }",
            "not exhaustive: missing Color.Blue",
        ),
        ("match true { true => {} }", "not exhaustive: missing false"),
        ("match 1 { 1 => {} }", "add a _ arm"),
        (
            "fn f(xs: [int]) -> int { match xs { [] => { return 0; } } return 1; }",
            "add a _ arm",
        ),
        ("match 1 { \"a\" => {} _ => {} }", "pattern \"a\" cannot match a value of type int"),
        (
            "enum A { X }\nenum B { Y }\nlet b = B.Y;\nmatch b { A.X => {} _ => {} }",
            "pattern 'A.X' matches enum 'A', but the value has type B",
        ),
        (
            "enum Shape { Circle(radius: float), Empty }\nlet v = Shape.Circle(1.0);\nmatch v { Shape.Circle(r, s) => {} _ => {} }",
            "variant 'Shape.Circle' takes 1 field(s), pattern has 2",
        ),
        (
            "enum Shape { Circle(radius: float), Empty }\nlet v = Shape.Circle(1.0);\nmatch v { Shape.Circle => {} }",
            "expects 1 field(s)",
        ),
        (
            "struct P { x: int }\nlet p = P(1);\nmatch p { P { z } => {} }",
            "struct 'P' has no field 'z'",
        ),
        (
            "struct P { x: int }\nlet p = P(1);\nmatch p { P { } => {} }",
            "missing field(s) x",
        ),
        ("match [1, 2] { [x, x] => {} }", "variable 'x' is bound twice in one pattern"),
        (
            "let m: {str: int} = {\"a\": 1};\nmatch m { {1: x} => {} _ => {} }",
            "map pattern key has type int, but the map's keys are str",
        ),
        (
            "match 1 { \"a{x}\" => {} 1 => {} }",
            "cannot mix log template arms with value patterns",
        ),
        (
            "enum S { A(x: int) }\nlet v = S.A(y: 1);",
            "unknown parameter 'y'",
        ),
        (
            "enum Shape { Circle(radius: float), Empty }\nlet v = Shape.Circle(1.0);\nprint(v.radius);",
            "not on variant 'Shape.Empty'",
        ),
    ];
    for (src, expected) in cases {
        let err = eval_err(src);
        assert!(err.contains(expected), "expected {expected:?} in error:\n{err}\nsource: {src}");
    }
}

#[test]
fn loops_reusing_scopes_keep_closure_capture_semantics() {
    let src = r#"
let fs = [];
for i in 0..3 { fs.push(fn() => i); }
print(fs[0](), fs[1](), fs[2]());
let gs = [];
let k = 0;
while k < 3 { let v = k; gs.push(fn() => v); k += 1; }
print(gs[0](), gs[1](), gs[2]());
let xs = [];
for x in [10, 20, 30] { if x == 20 { continue; } xs.push(fn() => x); }
print(xs[0](), xs[1]());
let sum = 0;
for i in 0..10 {
    if i == 2 { continue; }
    if i == 5 { break; }
    sum += i;
}
print(sum);
"#;
    assert_eq!(captured(src), "0 1 2\n0 1 2\n10 30\n8\n");
}

#[test]
fn regex_module_works_on_both_backends() {
    let src = r##"
import "std/regex";
print(regex.is_match("call 555-1234 now", "\\d{3}-\\d{4}"));
print(regex.is_match("abc", "^b"));
let m = regex.find("xxab12yy", "[a-z]+\\d+");
print(m["text"], m["start"], m["end"]);
print(regex.find_all("a1bb22ccc333", "\\d+"));
print(regex.replace("a1bb22", "\\d+", "#"));
print(regex.split("a1bb22c", "\\d+"));
"##;
    assert_eq!(
        captured(src),
        "true\nfalse\nxxab12 0 6\n[\"1\", \"22\", \"333\"]\na#bb#\n[\"a\", \"bb\", \"c\"]\n"
    );
}
