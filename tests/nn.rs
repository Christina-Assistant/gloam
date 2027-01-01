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

#[test]
fn dropout_conv_transformer_tokenizer_and_safetensors_work_end_to_end() {
    let dir = temp_dir("features");
    let script = r#"
import "std/nn";

// Dropout: deterministic with a seed, active while training, identity after eval.
nn.seed(7);
let d = nn.sequential([nn.dropout(0.5)]);
let fill = nn.ones([2, 4]);
nn.seed(7);
let trained = nn.tolist(nn.forward(d, fill));
nn.eval(d);
let evaled = nn.tolist(nn.forward(d, fill));
nn.seed(7);
nn.train(d);
print("dropout:", trained, evaled, nn.tolist(nn.forward(d, fill)) == trained);

// Conv2d layer block: [1,1,4,4] -> conv 2 filters k=2 -> [1,2,3,3] -> flatten [1,18] -> linear [1,3].
nn.seed(3);
let conv = nn.sequential([nn.conv2d(1, 2, 2), "relu", "flatten", nn.linear(18, 3)]);
print("conv:", nn.shape(nn.forward(conv, nn.ones([1, 1, 4, 4]))), len(nn.params(conv)));

// Character tokenizer: encode / decode / save / load.
let tok = nn.tokenizer(["hello world"]);
let ids = nn.encode(tok, "hello world");
print("tok:", ids, nn.decode(tok, ids));
let tok_path = nn.save_tokenizer("demo_tok", tok);
let tok2 = nn.load_tokenizer("demo_tok");
print("tok saved:", tok_path.ends_with("demo_tok.tokenizer.json"), nn.decode(tok2, nn.encode(tok2, "world")));

// Transformer block: embedding [2,4] ids -> [2,4,8] -> block -> flatten [2,32] -> linear [2,4].
nn.seed(11);
let seq = nn.tensor([[1.0, 2.0, 3.0, 4.0], [0.0, 5.0, 1.0, 2.0]]);
let tf = nn.sequential([
    nn.embedding(8, 8),
    nn.transformer_block(8, 2, 16, true),
    "flatten",
    nn.linear(32, 4),
]);
let logits = nn.forward(tf, seq);
print("tf:", nn.shape(logits), len(nn.params(tf)));
let targets = nn.tensor([0.0, 3.0]);
let net_params = nn.params(tf);
let opt = nn.adamw(net_params, 0.01, 0.0001);
let before = nn.item(nn.cross_entropy(logits, targets));
for round in 0..5 {
    let loss = nn.cross_entropy(nn.forward(tf, seq), targets);
    nn.step(opt, nn.grad(loss, net_params));
}
let after = nn.item(nn.cross_entropy(nn.forward(tf, seq), targets));
print("tf train:", after < before);

// The JSON model format only holds MLPs; conv/transformer models use safetensors.
let st_path = nn.save_safetensors("tf_demo", tf, {"features": ["token"], "label": "class", "classes": ["a", "b", "c", "d"]});
print("st saved:", st_path.ends_with("tf_demo.safetensors"));
let loaded = nn.load_safetensors("tf_demo");
let a = nn.tolist(nn.forward(tf, seq));
let b = nn.tolist(nn.forward(loaded, seq));
print("st reload:", nn.shape(nn.forward(loaded, seq)), len(nn.params(loaded)), abs(a[0][0] - b[0][0]) < 0.001);

// A JSON-saved MLP can also be written as safetensors and loaded back.
nn.seed(5);
let mlp = nn.sequential([nn.linear(2, 4), "relu", nn.linear(4, 3)]);
nn.save("mlp_model", mlp, {"features": ["a", "b"], "label": "y", "classes": ["x", "y", "z"]});
"#;
    std::fs::write(dir.join("feat.glm"), script).unwrap();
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
    let vm = run("feat.glm", &[]);
    let tree = run("feat.glm", &["--tree"]);
    assert_eq!(vm, tree, "backends must agree");
    let lines: Vec<&str> = vm.lines().collect();
    assert_eq!(lines.len(), 8, "{vm}");
    assert_eq!(
        lines[0],
        "dropout: [[2.0, 2.0, 2.0, 2.0], [0.0, 0.0, 2.0, 2.0]] [[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]] true"
    );
    assert_eq!(lines[1], "conv: [1, 3] 4");
    assert_eq!(lines[2], "tok: [3, 2, 4, 4, 5, 0, 7, 5, 6, 4, 1] hello world");
    assert_eq!(lines[3], "tok saved: true world");
    assert_eq!(lines[4], "tf: [2, 4] 15");
    assert_eq!(lines[5], "tf train: true");
    assert_eq!(lines[6], "st saved: true");
    assert_eq!(lines[7], "st reload: [2, 4] 15 true");

    // safetensors file: valid header length, F32 tensors, __metadata__ carrying the model.
    let file = dir.join(".gloam").join("models").join("tf_demo.safetensors");
    let bytes = std::fs::read(&file).unwrap();
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header = std::str::from_utf8(&bytes[8..8 + header_len]).unwrap();
    assert!(header.contains("\"__metadata__\""), "{header}");
    assert!(header.contains("\"gloam.model\""), "{header}");
    assert!(header.contains("\"dtype\":\"F32\""), "{header}");
    assert!(header.contains("\"layer1.attn.wq\""), "{header}");
    assert!(header.contains("\"layer1.ff1_w\""), "{header}");

    // CLI export of a JSON-stored model, then load it with nn.load_safetensors.
    let output = Command::new(gloam())
        .args(["model", "export", "mlp_model"])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let exported = dir.join(".gloam").join("models").join("mlp_model.safetensors");
    assert!(exported.is_file());
    let check = r#"
import "std/nn";
let from_json = nn.load("mlp_model");
let from_st = nn.load_safetensors("mlp_model");
let x = nn.tensor([[0.5, -0.25]]);
let a = nn.tolist(nn.forward(from_json, x));
let b = nn.tolist(nn.forward(from_st, x));
print(nn.shape(nn.forward(from_st, x)), abs(a[0][0] - b[0][0]) < 0.001, len(nn.params(from_st)));
"#;
    std::fs::write(dir.join("check.glm"), check).unwrap();
    let out = run("check.glm", &[]);
    assert_eq!(out.trim(), "[1, 3] true 4");

    // Errors are clear.
    let bad = r#"
import "std/nn";
let tok = nn.tokenizer(["abc"]);
nn.encode(tok, "z");
"#;
    std::fs::write(dir.join("bad.glm"), bad).unwrap();
    let output = Command::new(gloam()).arg("bad.glm").current_dir(&dir).output().unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("unknown character"));
}

#[test]
fn bpe_tokenizer_pos_embed_and_cpu_language_model_generation() {
    let dir = temp_dir("lm");
    let script = r#"
import "std/nn";
let texts = ["hello world ", "hello gloam ", "gloam world "];
let tok = nn.bpe(texts, 40);
let ids = nn.encode(tok, "hello gloam");
print(nn.decode(tok, ids), len(tok["merges"]) > 0);
let saved = nn.save_tokenizer("lm_tok", tok);
let tok2 = nn.load_tokenizer("lm_tok");
print(nn.decode(tok2, nn.encode(tok2, "gloam world")));

let seq = nn.encode(tok, "hello gloam hello world ");
let vocab = len(tok["itos"]);
let n = len(seq);
let x = nn.tensor([slice(seq, 0, n - 1)]);
let y = nn.tensor(slice(seq, 1, n));
nn.seed(1);
let net = nn.sequential([
    nn.embedding(vocab, 8),
    nn.pos_embed(32, 8),
    nn.transformer_block(8, 2, 16, true),
    "flat_tokens",
    nn.linear(8, vocab),
]);
let params = nn.params(net);
print(len(params), nn.shape(nn.forward(net, x)));
let opt = nn.adamw(params, 0.03, 0.0001);
let before = nn.item(nn.cross_entropy(nn.forward(net, x), y));
for i in 0..60 {
    let l = nn.cross_entropy(nn.forward(net, x), y);
    nn.step(opt, nn.grad(l, params));
}
let after = nn.item(nn.cross_entropy(nn.forward(net, x), y));
print(after < before, nn.logits_shape_marker_placeholder);
"#;
    // Replace the placeholder line with a generation check (kept separate for clarity).
    let script = script.replace("nn.logits_shape_marker_placeholder", "len(nn.generate(net, nn.tensor([slice(seq, 0, 2)]), 4, 0.0, 0)) == 6");
    std::fs::write(dir.join("lm.glm"), script).unwrap();
    let run = |extra: &[&str]| {
        let output = Command::new(gloam())
            .args(extra)
            .arg("lm.glm")
            .current_dir(&dir)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(output.status.success(), "{extra:?}: {stderr}");
        stdout
    };
    let vm = run(&[]);
    let tree = run(&["--tree"]);
    assert_eq!(vm, tree, "backends must agree on CPU LM training");
    let lines: Vec<&str> = vm.lines().collect();
    assert_eq!(lines.len(), 4, "{vm}");
    assert_eq!(lines[0], "hello gloam true");
    assert_eq!(lines[1], "gloam world");
    assert!(lines[2].starts_with("16 [") || lines[2].ends_with(", 26]"), "{vm}");
    assert_eq!(lines[3], "true true");
}

#[test]
fn f32_mode_matches_f64_approximately_and_trains() {
    let src = r#"
import "std/nn";
nn.f64();
nn.seed(7);
let m1 = nn.sequential([nn.linear(4, 8), "relu", nn.linear(8, 3)]);
let x = nn.tensor([[0.1, 0.2, 0.3, 0.4], [0.5, -0.1, 0.2, 0.0]]);
let y = nn.tensor([0.0, 2.0]);
let y1 = nn.tolist(nn.forward(m1, x));
nn.f32();
nn.seed(7);
let m2 = nn.sequential([nn.linear(4, 8), "relu", nn.linear(8, 3)]);
let y2 = nn.tolist(nn.forward(m2, x));
let d = 0.0;
for i in 0..2 { for j in 0..3 { let diff = abs(y1[i][j] - y2[i][j]); if diff > d { d = diff; } } }
let p = nn.params(m2);
let opt = nn.adamw(p, 0.05, 0.001);
let before = nn.item(nn.cross_entropy(nn.forward(m2, x), y));
for s in 0..40 { let loss = nn.cross_entropy(nn.forward(m2, x), y); nn.step(opt, nn.grad(loss, p)); }
let after = nn.item(nn.cross_entropy(nn.forward(m2, x), y));
let ok = [d < 0.01, after < before, nn.shape(nn.forward(m2, x))];
nn.f64();
ok
"#;
    assert_eq!(eval(src), "[true, true, [2, 3]]");
}

#[test]
fn vesper_style_gpt_architecture_runs_in_gloam() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let output = std::process::Command::new(gloam())
        .arg(root.join("examples/vesper_gpt.glm"))
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(text.contains("loss") && text.contains("->"), "{text}");
}
