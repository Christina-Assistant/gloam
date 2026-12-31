//! Programs that must give the same result on both backends (VM and tree-walker).

use gloam_lang::{eval_to_string_with, Backend};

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
