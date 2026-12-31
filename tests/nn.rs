//! M1: tensors, operators and reverse-mode autograd behind `import "std/nn"`.
//! The tensor core itself is covered by unit tests in `src/tensor.rs`; here the
//! language surface is exercised on both backends and the CLI / model store bridge.

use gloam_lang::{eval_to_string_with, Backend};
use std::path::PathBuf;
use std::process::Command;

fn eval(src: &str) -> String {
    let vm = eval_to_string_with(Backend::Vm, src).unwrap_or_else(|e| panic!("vm failed: {e}\nsource: {src}"));
    let tree = eval_to_string_with(Backend::Tree, src).unwrap_or_else(|e| panic!("tree failed: {e}\nsource: {src}"));
    assert_eq!(vm, tree, "backends disagree on: {src}");
    vm
}

fn eval_err(src: &str) -> String {
    let vm = eval_to_string_with(Backend::Vm, src).expect_err("vm unexpectedly succeeded");
    let tree = eval_to_string_with(Backend::Tree, src).expect_err("tree unexpectedly succeeded");
    assert_eq!(vm, tree, "backends disagree on: {src}");
    vm
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gloam-nn-e2e-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn gloam() -> &'static str {
    env!("CARGO_BIN_EXE_gloam")
}

#[test]
fn tensor_ops_work_on_both_backends() {
    // Shape, broadcasting arithmetic, matmul/transpose, activations, loss and
    // accuracy; the last expression is returned and compared between backends.
    let src = r#"
import "std/nn";
let a = nn.tensor([[1.0, 2.0], [3.0, 4.0]]);
let bias = nn.tensor([0.5, -0.5]);
let c = a * 2.0 - nn.matmul(a, nn.transpose(a)) + bias;
print(nn.shape(c), nn.tolist(c));
let t: Tensor = -c;
print(t == -c, nn.item(nn.tensor([2.0]) + 3.0));
let probs = nn.softmax(nn.tensor([[1.0, 1.0, 0.0]]));
print(nn.tolist(probs));
let loss = nn.cross_entropy(nn.tensor([[2.0, 0.0], [0.0, 2.0]]), nn.tensor([0.0, 1.0]));
let acc = nn.accuracy(nn.tensor([[2.0, 0.0], [0.0, 2.0]]), nn.tensor([0.0, 1.0]));
nn.item(loss) < 0.2 && acc == 1.0
"#;
    assert_eq!(eval(src), "true");
}

#[test]
fn shaped_errors_are_clear_on_both_backends() {
    assert!(eval_err(r#"import "std/nn"; nn.matmul(nn.zeros([2, 3]), nn.zeros([4, 2]))"#).contains("matmul shape mismatch"));
    assert!(eval_err(r#"import "std/nn"; nn.tensor([1.0, 2.0]) + "x""#).contains("cannot apply '+' to Tensor and str"));
    assert!(eval_err(r#"import "std/nn"; nn.zeros([2, 2]) + nn.zeros([3])"#).contains("cannot be broadcast"));
    assert!(eval_err(r#"import "std/nn"; let t: Tensor = 1"#).contains("expects Tensor"));
    assert!(eval_err(r#"import "std/nn"; nn.item(nn.zeros([2, 2]))"#).contains("one element"));
}

#[test]
fn gloam_written_training_loop_learns_and_saves_an_inspectable_model() {
    let dir = temp_dir("train");
    let mut csv = String::from("a,b,species\n");
    let centers = [("a", 0.0, 0.0), ("b", 5.0, 0.0), ("c", 0.0, 5.0)];
    for (label, cx, cy) in centers {
        for i in 0..10 {
            let x = cx + (i as f64 - 4.5) * 0.06;
            let y = cy + ((i * 7) % 10) as f64 * 0.03 - 0.15;
            csv.push_str(&format!("{x:.4},{y:.4},{label}\n"));
        }
    }
    std::fs::write(dir.join("data.csv"), csv).unwrap();
    let script = r#"
import "std/nn";
let rows = read_csv("data.csv");
let data = nn.table(rows, ["a", "b"], "species");
let x = data["x"];
let y = data["y"];
let n = data["samples"];
nn.seed(7);
let net = nn.sequential([nn.linear(2, 8), "relu", nn.linear(8, 3)]);
let params = nn.params(net);
print(len(params), nn.shape(params[0]), nn.shape(params[1]), nn.shape(params[2]), nn.shape(params[3]));
let opt = nn.adamw(params, 0.02, 0.0001);
let first_loss = nn.item(nn.cross_entropy(nn.forward(net, x), y));
for epoch in 0..40 {
    let order = nn.randperm(n, epoch);
    let start = 0;
    while start < n {
        let batch = nn.select(x, y, slice(order, start, start + 6));
        let loss = nn.cross_entropy(nn.forward(net, batch["x"]), batch["y"]);
        nn.step(opt, nn.grad(loss, params));
        start += 6;
    }
}
let logits = nn.forward(net, x);
let loss = nn.item(nn.cross_entropy(logits, y));
let acc = nn.accuracy(logits, y);
print(loss < first_loss, acc > 0.9);
let saved = nn.save("script_mlp", net, {"features": ["a", "b"], "label": "species", "classes": data["classes"], "loss": loss, "accuracy": acc, "samples": n});
print(saved["name"], saved["total_params"], saved["shapes"], saved["path"].ends_with("script_mlp.json"));
"#;
    std::fs::write(dir.join("train.glm"), script).unwrap();

    let run_script = |extra: &[&str]| {
        let output = Command::new(gloam())
            .args(extra)
            .args(["train.glm"])
            .current_dir(&dir)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(output.status.success(), "{extra:?} failed: {stderr}");
        stdout
    };
    let vm_out = run_script(&[]);
    let tree_out = run_script(&["--tree"]);
    assert_eq!(vm_out, tree_out, "backends must train identically");
    let lines: Vec<&str> = vm_out.lines().collect();
    assert_eq!(lines.len(), 3, "{vm_out}");
    assert_eq!(lines[0], "4 [8, 2] [8] [3, 8] [3]");
    assert_eq!(lines[1], "true true");
    assert_eq!(lines[2], "script_mlp 51 [2, 8, 3] true");

    let model_file = dir.join(".gloam").join("models").join("script_mlp.json");
    assert!(model_file.is_file());
    let saved = std::fs::read_to_string(&model_file).unwrap();
    assert!(saved.contains("\"format\":\"gloam-model/1\"") && saved.contains("\"weights\":["), "{saved}");

    // The same model viewer as `train.fit` models.
    let run_cli = |args: &[&str]| {
        let output = Command::new(gloam()).args(args).current_dir(&dir).output().unwrap();
        assert!(
            output.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stdout).into_owned()
    };
    let listed = run_cli(&["model", "list"]);
    assert!(listed.contains("script_mlp") && listed.contains("2 -> 8 -> 3"), "{listed}");
    let shown = run_cli(&["model", "show", "script_mlp"]);
    assert!(shown.contains("architecture: 2 -> 8 -> 3"), "{shown}");
    assert!(shown.contains("parameters:  51 total"), "{shown}");
    assert!(shown.contains("classes:     a, b, c (3)"), "{shown}");
    assert!(shown.contains("provenance:  learned / gloam-nn / script"), "{shown}");
    assert!(shown.contains("train_accuracy=") && !shown.contains("train_accuracy=0.00%"), "{shown}");
    let params = run_cli(&["model", "params", "script_mlp", "--layer", "1", "--json"]);
    assert!(
        params.contains("\"layers\":[{\"index\":1,\"inputs\":8,\"outputs\":3,\"weights\":[["),
        "{params}"
    );
    let text_params = run_cli(&["model", "params", "script_mlp", "--layer", "0", "--limit", "3"]);
    assert!(text_params.contains("layer 0: 2 -> 8") && text_params.contains("more weights hidden"), "{text_params}");
}

#[test]
fn saved_models_can_be_loaded_and_called_for_inference_and_fine_tuning() {
    let dir = temp_dir("load");
    let mut csv = String::from("a,b,species\n");
    let centers = [("a", 0.0, 0.0), ("b", 5.0, 0.0), ("c", 0.0, 5.0)];
    for (label, cx, cy) in centers {
        for i in 0..10 {
            let x = cx + (i as f64 - 4.5) * 0.06;
            let y = cy + ((i * 7) % 10) as f64 * 0.03 - 0.15;
            csv.push_str(&format!("{x:.4},{y:.4},{label}\n"));
        }
    }
    std::fs::write(dir.join("data.csv"), csv).unwrap();

    let train_script = r#"
import "std/nn";
import "std/train";
let rows = read_csv("data.csv");
let data = nn.table(rows, ["a", "b"], "species");
let x = data["x"];
let y = data["y"];
nn.seed(7);
let net = nn.sequential([nn.linear(2, 8), "relu", nn.linear(8, 3)]);
let params = nn.params(net);
let opt = nn.adamw(params, 0.02, 0.0001);
for epoch in 0..30 {
    let order = nn.randperm(data["samples"], epoch);
    let start = 0;
    while start < data["samples"] {
        let batch = nn.select(x, y, slice(order, start, start + 6));
        let loss = nn.cross_entropy(nn.forward(net, batch["x"]), batch["y"]);
        nn.step(opt, nn.grad(loss, params));
        start += 6;
    }
}
let acc = nn.accuracy(nn.forward(net, x), y);
nn.save("script_mlp", net, {"features": ["a", "b"], "label": "species", "classes": data["classes"], "accuracy": acc, "samples": data["samples"]});
print(acc);
train.fit("fit_mlp", rows, {"label": "species", "features": ["a", "b"], "hidden": [8], "epochs": 30, "lr": 0.05, "seed": 3});
"#;
    std::fs::write(dir.join("train.glm"), train_script).unwrap();
    let run = |script: &str, extra: &[&str]| {
        let output = Command::new(gloam())
            .args(extra)
            .arg(script)
            .current_dir(&dir)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(output.status.success(), "{script}: {stderr}");
        stdout
    };
    let trained = run("train.glm", &[]);
    let trained_acc: f64 = trained.trim().parse().unwrap();
    assert!(trained_acc > 0.9, "{trained}");

    // A fresh process loads both saved models and calls them.
    let predict_script = r#"
import "std/nn";
let rows = read_csv("data.csv");
let data = nn.table(rows, ["a", "b"], "species");
let x = data["x"];
let y = data["y"];

let net = nn.load("script_mlp");
print(net["classes"], len(nn.params(net)));
let logits = nn.forward(net, x);
print(nn.shape(logits), nn.accuracy(logits, y) > 0.9);
let probs = nn.softmax(logits);
print(nn.shape(probs));

// One more step on the loaded model: parameters still take gradients.
let params = nn.params(net);
let opt = nn.sgd(params, 0.01);
let before = nn.item(nn.cross_entropy(nn.forward(net, x), y));
nn.step(opt, nn.grad(nn.cross_entropy(nn.forward(net, x), y), params));
let after = nn.item(nn.cross_entropy(nn.forward(net, x), y));
print(after <= before);

// A train.fit model loads the same way.
let fit_net = nn.load("fit_mlp");
print(nn.shape(nn.forward(fit_net, x)), nn.accuracy(nn.forward(fit_net, x), y) > 0.9);
// A single sample row for prediction.
let one = nn.select(x, y, [0]);
let single = nn.forward(net, one["x"]);
print(nn.shape(single), nn.shape(nn.softmax(single)));
"#;
    std::fs::write(dir.join("predict.glm"), predict_script).unwrap();
    let vm = run("predict.glm", &[]);
    let tree = run("predict.glm", &["--tree"]);
    assert_eq!(vm, tree, "backends must agree on inference");
    assert_eq!(
        vm,
        "[\"a\", \"b\", \"c\"] 4\n[30, 3] true\n[30, 3]\ntrue\n[30, 3] true\n[1, 3] [1, 3]\n"
    );

    let output = Command::new(gloam())
        .args(["train.glm"])
        .current_dir(&dir)
        .env("GLOAM_TEST", "1")
        .output()
        .unwrap();
    assert!(output.status.success());

    // Loading a model that was never trained is a clear error on both backends.
    std::fs::write(dir.join("missing.glm"), "import \"std/nn\";\nnn.load(\"nope\");\n").unwrap();
    for extra in [Vec::<&str>::new(), vec!["--tree"]] {
        let output = Command::new(gloam())
            .args(&extra)
            .arg("missing.glm")
            .current_dir(&dir)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("nn.load") &&
            String::from_utf8_lossy(&output.stderr).contains("not found"),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
