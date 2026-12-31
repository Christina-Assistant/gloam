//! M0 training orchestration: `std/train` experiments, `exec`, CSV / JSONL helpers
//! and `gloam train run|list`.

use std::path::PathBuf;
use std::process::Command;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gloam-train-e2e-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn gloam() -> &'static str {
    env!("CARGO_BIN_EXE_gloam")
}

#[test]
fn recipe_records_experiment_and_metrics() {
    let dir = temp_dir("recipe");
    std::fs::write(dir.join("data.csv"), "id,text,label\n1,hello,greet\n2,bye,part\n").unwrap();
    std::fs::write(dir.join("child.glm"), "print(\"epoch 1 loss 0.5\");\n").unwrap();
    let recipe = r#"
import "std/train";
let config = {"lr": 0.001, "seed": 42, "data": "data.csv"};
let exp = train.start("iris_mlp", config);
let r = train.exec(exp, args()[0], ["child.glm"]);
train.metric(exp, 1, "loss", 0.5);
train.metric(exp, 2, "loss", 0.25);
train.finish(exp, {"exit_code": r["code"], "final_loss": 0.25});
let metrics = train.metrics(exp);
let runs = train.runs();
print(r["code"], len(metrics), len(runs), r["stdout"].trim());
"#;
    std::fs::write(dir.join("recipe.glm"), recipe).unwrap();

    let output = Command::new(gloam())
        .args(["train", "run", "recipe.glm", gloam()])
        .current_dir(&dir)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "stderr: {stderr}");
    assert_eq!(stdout, "0 2 1 epoch 1 loss 0.5\n");

    let run_dir = dir.join("runs").join("iris_mlp");
    let config = std::fs::read_to_string(run_dir.join("config.json")).unwrap();
    assert!(config.contains("\"lr\":0.001") && config.contains("\"seed\":42"), "{config}");
    let meta = std::fs::read_to_string(run_dir.join("meta.json")).unwrap();
    assert!(meta.contains("\"seed\":42"), "{meta}");
    assert!(meta.contains("\"config_hash\":\""), "{meta}");
    assert!(meta.contains("\"data_hash\":\""), "{meta}");
    assert!(!meta.contains("\"data_hash\":\"\""), "data.csv should be hashed: {meta}");
    let log = std::fs::read_to_string(run_dir.join("command.log")).unwrap();
    assert!(log.contains("epoch 1 loss 0.5"), "{log}");
    assert!(log.contains("[exit 0]"), "{log}");
    let metrics = std::fs::read_to_string(run_dir.join("metrics.jsonl")).unwrap();
    assert_eq!(metrics.lines().count(), 2);
    assert!(metrics.contains("\"name\":\"loss\"") && metrics.contains("\"step\":2"), "{metrics}");
    let result = std::fs::read_to_string(run_dir.join("result.json")).unwrap();
    assert!(result.contains("\"exit_code\":0") && result.contains("\"finished_at\":"), "{result}");

    // A second experiment with the same name gets its own directory.
    let output = Command::new(gloam())
        .args(["train", "run", "recipe.glm", gloam()])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(dir.join("runs").join("iris_mlp-2").is_dir());

    let output = Command::new(gloam()).args(["train", "list"]).current_dir(&dir).output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success());
    assert_eq!(stdout.lines().count(), 2);
    assert!(stdout.contains("iris_mlp") && stdout.contains("seed 42"), "{stdout}");
}

#[test]
fn csv_jsonl_text_env_exec_and_sandbox() {
    let dir = temp_dir("builtins");
    std::fs::write(
        dir.join("data.csv"),
        "name,note\n\"audio, umd\",\"say \"\"hi\"\"\"\nplain,ok\n",
    )
    .unwrap();
    std::fs::write(dir.join("child.glm"), "print(\"hi from child\");\n").unwrap();
    let script = r#"
let rows = read_csv("data.csv");
print(len(rows), rows[0]["name"], rows[0]["note"], rows[1]["note"]);
write_jsonl("out.jsonl", [{"a": 1}, {"a": 2}]);
let back = read_jsonl("out.jsonl");
print(len(back), back[1]["a"]);
mkdir("sub/dir");
print(exists("sub/dir"), exists("nope"), read_text("data.csv").starts_with("name"));
print(env("GLOAM_THIS_VAR_SHOULD_NOT_EXIST") == nil);
let r = exec(args()[0], ["child.glm"]);
print(r["code"], r["stdout"].trim(), r["stderr"] == "");
"#;
    std::fs::write(dir.join("script.glm"), script).unwrap();
    let output = Command::new(gloam())
        .args(["script.glm", gloam()])
        .current_dir(&dir)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "stderr: {stderr}");
    assert_eq!(
        stdout,
        "2 audio, umd say \"hi\" ok\n2 2\ntrue false true\ntrue\n0 hi from child true\n"
    );

    // Sandbox refuses to run commands.
    std::fs::write(dir.join("run_child.glm"), "exec(\"echo\", [\"x\"]);\n").unwrap();
    let output = Command::new(gloam())
        .args(["--sandbox", "run_child.glm"])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("sandbox"));
}

#[test]
fn fit_trains_in_process_and_cli_inspects_model_params() {
    let dir = temp_dir("fit");
    // Three well separated classes in two numeric columns.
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
import "std/train";
let rows = read_csv("data.csv");
let config = {"label": "species", "hidden": [8], "epochs": 30, "batch_size": 6, "lr": 0.05, "seed": 42};
let m = train.fit("flowers", rows, config);
print(m["name"], m["shapes"], m["total_params"], len(m["classes"]));
print(m["metrics"]["accuracy"] > 0.9, m["metrics"]["val_accuracy"] > 0.8, m["path"].ends_with("flowers.json"));
let p = train.predict("flowers", {"a": "0.05", "b": "0.0"});
print(p["label"], p["confidence"] > 0.5);
let layer = train.layer_weights("flowers", 0);
print(len(layer["layers"][0]["weights"]), len(layer["layers"][0]["weights"][0]), len(layer["layers"][0]["bias"]));
print(len(train.weights("flowers")["layers"]));
print(len(train.models()), train.model("flowers")["total_params"], len(train.model("flowers")["hyperparams"]["hidden"]));
let again = train.fit("flowers_copy", rows, config);
print(again["metrics"]["loss"] == m["metrics"]["loss"]);
"#;
    std::fs::write(dir.join("fit.glm"), script).unwrap();
    let output = Command::new(gloam())
        .args(["train", "run", "fit.glm"])
        .current_dir(&dir)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "stderr: {stderr}");
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 7, "{stdout}");
    assert_eq!(lines[0], "flowers [2, 8, 3] 51 3");
    assert_eq!(lines[1], "true true true");
    assert!(lines[2].starts_with("a "), "{stdout}");
    assert_eq!(lines[3], "8 2 8");
    assert_eq!(lines[4], "2");
    assert_eq!(lines[5], "1 51 1");
    assert_eq!(lines[6], "true", "same seed must reproduce the same loss");

    let model_file = dir.join(".gloam").join("models").join("flowers.json");
    assert!(model_file.is_file());
    let saved = std::fs::read_to_string(&model_file).unwrap();
    assert!(saved.contains("\"format\":\"gloam-model/1\""), "{saved}");
    assert!(saved.contains("\"weights\":[") && saved.contains("\"data_hash\":\""), "{saved}");

    // CLI: list / show / params, text and JSON.
    let run = |args: &[&str]| {
        let output = Command::new(gloam()).args(args).current_dir(&dir).output().unwrap();
        assert!(output.status.success(), "{args:?}: {}", String::from_utf8_lossy(&output.stderr));
        String::from_utf8_lossy(&output.stdout).into_owned()
    };
    let listed = run(&["model", "list"]);
    assert!(listed.contains("flowers") && listed.contains("2 -> 8 -> 3"), "{listed}");
    assert!(listed.contains("params 51") && listed.contains("flowers_copy"), "{listed}");
    let listed_json = run(&["model", "list", "--json"]);
    assert!(listed_json.starts_with('[') && listed_json.contains("\"total_params\":51"), "{listed_json}");

    let shown = run(&["model", "show", "flowers"]);
    assert!(shown.contains("architecture: 2 -> 8 -> 3"), "{shown}");
    assert!(shown.contains("classes:     a, b, c (3)"), "{shown}");
    assert!(shown.contains("parameters:  51 total"), "{shown}");
    assert!(shown.contains("layer 0:    2 -> 8"), "{shown}");
    assert!(shown.contains("layer 1:    8 -> 3"), "{shown}");
    assert!(shown.contains("lr=0.05") && shown.contains("seed=42"), "{shown}");
    assert!(shown.contains("val_accuracy=") && shown.contains("epoch") , "{shown}");
    assert!(shown.contains("config_hash: ") && shown.contains("file: "), "{shown}");
    let shown_json = run(&["model", "show", "flowers", "--json"]);
    assert!(shown_json.contains("\"weight_stats\"") && !shown_json.contains("\"weights\":[["), "{shown_json}");

    let params = run(&["model", "params", "flowers", "--layer", "1"]);
    assert!(params.contains("layer 1: 8 -> 3 (24 weights + 3 biases)"), "{params}");
    assert!(params.contains("  weights:") && params.contains("  bias:"), "{params}");
    assert!(!params.contains("layer 0"), "{params}");
    let limited = run(&["model", "params", "flowers", "--limit", "3"]);
    assert!(limited.contains("more weights hidden"), "{limited}");
    let params_json = run(&["model", "params", "flowers", "--layer", "0", "--json"]);
    assert!(params_json.contains("\"layers\":[{\"index\":0,\"inputs\":2,\"outputs\":8,\"weights\":[["), "{params_json}");

    let output = Command::new(gloam())
        .args(["model", "show", "nope"])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("not found"));
}
