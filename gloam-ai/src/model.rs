//! Self-contained CPU model training (M1-lite) and model inspection.
//!
//! A small multilayer perceptron classifier trained with AdamW on numeric
//! tables. This is deliberately not a general tensor runtime: forward and backward
//! passes are written out by hand for the MLP, numbers are `f64`, and a given seed
//! reproduces the same weights bit for bit. Models are saved as JSON under
//! `<project>/.gloam/models/<name>.json` so their architecture, hyperparameters,
//! metrics and parameters can be inspected later (`gloam model show|params`).

use crate::json::Json;
use crate::provenance::{now_unix, source_hash, Origin, Provenance};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub const FORMAT: &str = "gloam-model/1";
pub const TASK: &str = "classify";
const MODEL_KIND: &str = "gloam-nn";
const MODEL_VERSION: &str = "m1";

// ---------------------------------------------------------------- activation

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Relu,
    Tanh,
}

impl Activation {
    pub fn as_str(self) -> &'static str {
        match self {
            Activation::Relu => "relu",
            Activation::Tanh => "tanh",
        }
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "relu" => Ok(Activation::Relu),
            "tanh" => Ok(Activation::Tanh),
            other => Err(format!("unknown activation '{other}' (expected relu or tanh)")),
        }
    }

    fn apply(self, x: f64) -> f64 {
        match self {
            Activation::Relu => x.max(0.0),
            Activation::Tanh => x.tanh(),
        }
    }

    /// Derivative with respect to the pre-activation `x`.
    fn derivative(self, x: f64) -> f64 {
        match self {
            Activation::Relu => {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Activation::Tanh => {
                let t = x.tanh();
                1.0 - t * t
            }
        }
    }
}

// ---------------------------------------------------------------- layers

/// One fully connected layer. `weights` is row-major `[outputs][inputs]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    pub inputs: usize,
    pub outputs: usize,
    pub weights: Vec<f64>,
    pub bias: Vec<f64>,
}

impl Layer {
    fn zeros(inputs: usize, outputs: usize) -> Self {
        Self {
            inputs,
            outputs,
            weights: vec![0.0; inputs * outputs],
            bias: vec![0.0; outputs],
        }
    }

    /// Linear combination `W x + b`, before any activation.
    fn forward(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.outputs];
        for o in 0..self.outputs {
            let row = &self.weights[o * self.inputs..(o + 1) * self.inputs];
            let mut sum = self.bias[o];
            for i in 0..self.inputs {
                sum += row[i] * x[i];
            }
            out[o] = sum;
        }
        out
    }

    pub fn params(&self) -> usize {
        self.weights.len() + self.bias.len()
    }

    fn to_json(&self) -> Json {
        Json::object(vec![
            ("inputs", Json::Int(self.inputs as i64)),
            ("outputs", Json::Int(self.outputs as i64)),
            (
                "weights",
                Json::Array(self.weights.iter().map(|w| Json::Float(*w)).collect()),
            ),
            ("bias", Json::Array(self.bias.iter().map(|b| Json::Float(*b)).collect())),
        ])
    }

    fn from_json(value: &Json) -> Result<Self, String> {
        let inputs = value
            .get("inputs")
            .and_then(Json::as_u64)
            .ok_or("layer 'inputs' must be a positive integer")? as usize;
        let outputs = value
            .get("outputs")
            .and_then(Json::as_u64)
            .ok_or("layer 'outputs' must be a positive integer")? as usize;
        let weights = float_array(value.get("weights").ok_or("layer missing 'weights'")?)?;
        let bias = float_array(value.get("bias").ok_or("layer missing 'bias'")?)?;
        if weights.len() != inputs * outputs {
            return Err(format!(
                "layer has {} weights but shape is {} -> {}",
                weights.len(),
                inputs,
                outputs
            ));
        }
        if bias.len() != outputs {
            return Err(format!("layer has {} biases but {} outputs", bias.len(), outputs));
        }
        Ok(Self {
            inputs,
            outputs,
            weights,
            bias,
        })
    }
}

fn float_array(value: &Json) -> Result<Vec<f64>, String> {
    let items = value.as_array().ok_or("expected an array of numbers")?;
    items
        .iter()
        .map(|item| match item {
            Json::Float(x) => Ok(*x),
            Json::Int(n) => Ok(*n as f64),
            _ => Err("expected a number".to_owned()),
        })
        .collect()
}

// ---------------------------------------------------------------- config

#[derive(Debug, Clone, PartialEq)]
pub struct TrainConfig {
    /// Feature columns in order. Empty means "every column except `label`", sorted.
    pub features: Vec<String>,
    pub label: String,
    pub hidden: Vec<usize>,
    pub activation: Activation,
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub weight_decay: f64,
    pub seed: u64,
    pub val_ratio: f64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            features: Vec::new(),
            label: String::new(),
            hidden: vec![16],
            activation: Activation::Relu,
            epochs: 20,
            batch_size: 16,
            lr: 0.01,
            weight_decay: 0.0001,
            seed: 42,
            val_ratio: 0.2,
        }
    }
}

fn as_number(value: &Json) -> Option<f64> {
    match value {
        Json::Int(n) => Some(*n as f64),
        Json::Float(x) => Some(*x),
        _ => None,
    }
}

fn positive_int(value: &Json, key: &str) -> Result<usize, String> {
    match value.as_i64() {
        Some(n) if n >= 1 => Ok(n as usize),
        _ => Err(format!("config '{key}' must be a positive integer")),
    }
}

impl TrainConfig {
    pub fn from_json(config: &Json) -> Result<Self, String> {
        if config.as_object().is_none() {
            return Err("train.fit: config must be a map".to_owned());
        }
        let mut cfg = TrainConfig::default();
        if let Some(label) = config.get("label") {
            cfg.label = label
                .as_str()
                .ok_or("config 'label' must be a string")?
                .to_owned();
        }
        if cfg.label.is_empty() {
            return Err("train.fit: config needs a 'label' column name".to_owned());
        }
        if let Some(features) = config.get("features") {
            let items = features
                .as_array()
                .ok_or("config 'features' must be a list of column names")?;
            for item in items {
                cfg.features.push(
                    item.as_str()
                        .ok_or("config 'features' must be a list of strings")?
                        .to_owned(),
                );
            }
        }
        if let Some(hidden) = config.get("hidden") {
            let items = hidden
                .as_array()
                .ok_or("config 'hidden' must be a list of hidden layer sizes")?;
            cfg.hidden.clear();
            for item in items {
                cfg.hidden.push(positive_int(item, "hidden")?);
            }
        }
        if let Some(act) = config.get("activation") {
            cfg.activation = Activation::parse(
                act.as_str().ok_or("config 'activation' must be a string")?,
            )?;
        }
        if let Some(value) = config.get("epochs") {
            cfg.epochs = positive_int(value, "epochs")?;
        }
        if let Some(value) = config.get("batch_size") {
            cfg.batch_size = positive_int(value, "batch_size")?;
        }
        if let Some(value) = config.get("lr") {
            cfg.lr = as_number(value).ok_or("config 'lr' must be a number")?;
            if cfg.lr <= 0.0 || !cfg.lr.is_finite() {
                return Err("config 'lr' must be positive".to_owned());
            }
        }
        if let Some(value) = config.get("weight_decay") {
            cfg.weight_decay =
                as_number(value).ok_or("config 'weight_decay' must be a number")?;
            if cfg.weight_decay < 0.0 || !cfg.weight_decay.is_finite() {
                return Err("config 'weight_decay' must be non-negative".to_owned());
            }
        }
        if let Some(value) = config.get("seed") {
            cfg.seed = value
                .as_u64()
                .ok_or("config 'seed' must be a non-negative integer")?;
        }
        if let Some(value) = config.get("val_ratio") {
            cfg.val_ratio = as_number(value).ok_or("config 'val_ratio' must be a number")?;
            if !(0.0..=0.9).contains(&cfg.val_ratio) {
                return Err("config 'val_ratio' must be between 0 and 0.9".to_owned());
            }
        }
        Ok(cfg)
    }

    fn to_json(&self) -> Json {
        Json::object(vec![
            (
                "features",
                Json::Array(self.features.iter().map(Json::str).collect()),
            ),
            ("label", Json::str(&self.label)),
            (
                "hidden",
                Json::Array(self.hidden.iter().map(|n| Json::Int(*n as i64)).collect()),
            ),
            ("activation", Json::str(self.activation.as_str())),
            ("epochs", Json::Int(self.epochs as i64)),
            ("batch_size", Json::Int(self.batch_size as i64)),
            ("lr", Json::Float(self.lr)),
            ("weight_decay", Json::Float(self.weight_decay)),
            ("seed", Json::Int(self.seed.min(i64::MAX as u64) as i64)),
            ("val_ratio", Json::Float(self.val_ratio)),
        ])
    }
}

// ---------------------------------------------------------------- metrics

#[derive(Debug, Clone, PartialEq)]
pub struct EpochMetrics {
    pub epoch: usize,
    pub loss: f64,
    pub accuracy: f64,
    pub val_loss: Option<f64>,
    pub val_accuracy: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Metrics {
    pub loss: f64,

    pub accuracy: f64,
    pub val_loss: Option<f64>,
    pub val_accuracy: Option<f64>,
    pub history: Vec<EpochMetrics>,
}

fn optional_float(value: &Json) -> Result<Option<f64>, String> {
    match value {
        Json::Null => Ok(None),
        other => as_number(other)
            .map(Some)
            .ok_or_else(|| "expected a number or null".to_owned()),
    }
}

fn opt_float_json(value: Option<f64>) -> Json {
    match value {
        Some(x) => Json::Float(x),
        None => Json::Null,
    }
}

impl EpochMetrics {
    fn to_json(&self) -> Json {
        Json::object(vec![
            ("epoch", Json::Int(self.epoch as i64)),
            ("loss", Json::Float(self.loss)),
            ("accuracy", Json::Float(self.accuracy)),
            ("val_loss", opt_float_json(self.val_loss)),
            ("val_accuracy", opt_float_json(self.val_accuracy)),
        ])
    }

    fn from_json(value: &Json) -> Result<Self, String> {
        Ok(Self {
            epoch: value
                .get("epoch")
                .and_then(Json::as_u64)
                .ok_or("history entry missing 'epoch'")? as usize,
            loss: value
                .get("loss")
                .and_then(as_number)
                .ok_or("history entry missing 'loss'")?,
            accuracy: value
                .get("accuracy")
                .and_then(as_number)
                .ok_or("history entry missing 'accuracy'")?,
            val_loss: optional_float(value.get("val_loss").unwrap_or(&Json::Null))?,
            val_accuracy: optional_float(value.get("val_accuracy").unwrap_or(&Json::Null))?,
        })
    }
}

impl Metrics {
    fn to_json(&self) -> Json {
        Json::object(vec![
            ("loss", Json::Float(self.loss)),
            ("accuracy", Json::Float(self.accuracy)),
            ("val_loss", opt_float_json(self.val_loss)),
            ("val_accuracy", opt_float_json(self.val_accuracy)),
            (
                "history",
                Json::Array(self.history.iter().map(EpochMetrics::to_json).collect()),
            ),
        ])
    }

    fn from_json(value: &Json) -> Result<Self, String> {
        let history = value
            .get("history")
            .and_then(Json::as_array)
            .map(|items| items.iter().map(EpochMetrics::from_json).collect::<Result<Vec<_>, _>>())
            .transpose()?
            .unwrap_or_default();
        Ok(Self {
            loss: value
                .get("loss")
                .and_then(as_number)
                .ok_or("metrics missing 'loss'")?,
            accuracy: value
                .get("accuracy")
                .and_then(as_number)
                .ok_or("metrics missing 'accuracy'")?,
            val_loss: optional_float(value.get("val_loss").unwrap_or(&Json::Null))?,
            val_accuracy: optional_float(value.get("val_accuracy").unwrap_or(&Json::Null))?,
            history,
        })
    }
}

// ---------------------------------------------------------------- model

#[derive(Debug, Clone, PartialEq)]
pub struct Prediction {
    pub label: String,
    pub confidence: f64,
    /// Probabilities in the same order as [`Model::classes`].
    pub probs: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub name: String,
    pub created_at: u64,
    pub features: Vec<String>,
    pub label: String,
    pub classes: Vec<String>,
    pub activation: Activation,
    pub layers: Vec<Layer>,
    pub config: TrainConfig,
    pub samples: usize,
    pub train_samples: usize,
    pub val_samples: usize,
    pub metrics: Metrics,
    pub data_hash: String,
    pub provenance: Provenance,
}

impl Model {
    pub fn total_params(&self) -> usize {
        self.layers.iter().map(Layer::params).sum()
    }

    /// `[inputs, hidden..., outputs]`.
    pub fn shapes(&self) -> Vec<usize> {
        let mut shapes = Vec::with_capacity(self.layers.len() + 1);
        if let Some(first) = self.layers.first() {
            shapes.push(first.inputs);
            shapes.extend(self.layers.iter().map(|layer| layer.outputs));
        }
        shapes
    }

    pub fn shapes_text(&self) -> String {
        self.shapes()
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(" -> ")
    }

    pub fn config_hash(&self) -> &str {
        &self.provenance.source_hash
    }

    fn forward(&self, features: &[f64]) -> Vec<f64> {
        let mut current = features.to_vec();
        let last = self.layers.len().saturating_sub(1);
        for (index, layer) in self.layers.iter().enumerate() {
            let mut z = layer.forward(&current);
            if index != last {
                for value in &mut z {
                    *value = self.activation.apply(*value);
                }
            }
            current = z;
        }
        current
    }

    fn row_features(&self, row: &BTreeMap<String, String>) -> Result<Vec<f64>, String> {
        let mut xs = Vec::with_capacity(self.features.len());
        for feature in &self.features {
            let raw = row
                .get(feature)
                .ok_or_else(|| format!("row has no feature column '{feature}'"))?;
            let value: f64 = raw
                .trim()
                .parse()
                .map_err(|_| format!("feature '{feature}' is not a number: {raw:?}"))?;
            xs.push(value);
        }
        Ok(xs)
    }

    pub fn predict_features(&self, features: &[f64]) -> Result<Prediction, String> {
        if features.len() != self.features.len() {
            return Err(format!(
                "expected {} features ({}), got {}",
                self.features.len(),
                self.features.join(", "),
                features.len()
            ));
        }
        let probs = softmax(&self.forward(features));
        let index = argmax(&probs);
        Ok(Prediction {
            label: self.classes[index].clone(),
            confidence: probs[index],
            probs,
        })
    }

    pub fn predict_row(&self, row: &BTreeMap<String, String>) -> Result<Prediction, String> {
        let features = self.row_features(row)?;
        self.predict_features(&features)
    }

    pub fn to_json(&self) -> Json {
        Json::object(vec![
            ("format", Json::str(FORMAT)),
            ("name", Json::str(&self.name)),
            ("task", Json::str(TASK)),
            ("created_at", Json::Int(self.created_at.min(i64::MAX as u64) as i64)),
            (
                "features",
                Json::Array(self.features.iter().map(Json::str).collect()),
            ),
            ("label", Json::str(&self.label)),
            (
                "classes",
                Json::Array(self.classes.iter().map(Json::str).collect()),
            ),
            ("activation", Json::str(self.activation.as_str())),
            (
                "shapes",
                Json::Array(self.shapes().iter().map(|n| Json::Int(*n as i64)).collect()),
            ),
            ("layers", Json::Array(self.layers.iter().map(Layer::to_json).collect())),
            ("hyperparams", self.config.to_json()),
            (
                "samples",
                Json::object(vec![
                    ("total", Json::Int(self.samples as i64)),
                    ("train", Json::Int(self.train_samples as i64)),
                    ("val", Json::Int(self.val_samples as i64)),
                ]),
            ),
            ("metrics", self.metrics.to_json()),
            ("data_hash", Json::str(&self.data_hash)),
            ("provenance", self.provenance.to_json()),
        ])
    }

    pub fn from_json(value: &Json) -> Result<Self, String> {
        let format = value
            .get("format")
            .and_then(Json::as_str)
            .ok_or("missing field 'format'")?;
        if format != FORMAT {
            return Err(format!(
                "unsupported model format '{format}' (expected '{FORMAT}')"
            ));
        }
        let string = |name: &str| -> Result<String, String> {
            value
                .get(name)
                .and_then(Json::as_str)
                .map(str::to_owned)
                .ok_or_else(|| format!("missing field '{name}'"))
        };
        let string_list = |name: &str| -> Result<Vec<String>, String> {
            value
                .get(name)
                .and_then(Json::as_array)
                .ok_or_else(|| format!("missing field '{name}'"))?
                .iter()
                .map(|item| {
                    item.as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| format!("'{name}' must contain strings"))
                })
                .collect()
        };
        let features = string_list("features")?;
        let classes = string_list("classes")?;
        if classes.len() < 2 {
            return Err("model needs at least 2 classes".to_owned());
        }
        let layers = value
            .get("layers")
            .and_then(Json::as_array)
            .ok_or("missing field 'layers'")?
            .iter()
            .map(Layer::from_json)
            .collect::<Result<Vec<_>, _>>()?;
        if layers.is_empty() {
            return Err("model has no layers".to_owned());
        }
        if layers[0].inputs != features.len() {
            return Err(format!(
                "first layer expects {} inputs but the model has {} features",
                layers[0].inputs,
                features.len()
            ));
        }
        for pair in layers.windows(2) {
            if pair[0].outputs != pair[1].inputs {
                return Err(format!(
                    "layer shapes do not chain: {} -> {} followed by {} -> {}",
                    pair[0].inputs, pair[0].outputs, pair[1].inputs, pair[1].outputs
                ));
            }
        }
        let last = layers.last().unwrap();
        if last.outputs != classes.len() {
            return Err(format!(
                "last layer outputs {} values but the model has {} classes",
                last.outputs,
                classes.len()
            ));
        }
        let samples = value
            .get("samples")
            .ok_or("missing field 'samples'")?;
        let count = |key: &str| -> Result<usize, String> {
            samples
                .get(key)
                .and_then(Json::as_u64)
                .map(|n| n as usize)
                .ok_or_else(|| format!("samples missing '{key}'"))
        };
        let config = TrainConfig {
            features: features.clone(),
            label: string("label")?,
            hidden: layers[..layers.len() - 1]
                .iter()
                .map(|layer| layer.outputs)
                .collect(),
            activation: Activation::parse(&string("activation")?)?,
            epochs: value
                .get("hyperparams")
                .and_then(|h| h.get("epochs"))
                .and_then(Json::as_u64)
                .ok_or("hyperparams missing 'epochs'")? as usize,
            batch_size: value
                .get("hyperparams")
                .and_then(|h| h.get("batch_size"))
                .and_then(Json::as_u64)
                .ok_or("hyperparams missing 'batch_size'")? as usize,
            lr: value
                .get("hyperparams")
                .and_then(|h| h.get("lr"))
                .and_then(as_number)
                .ok_or("hyperparams missing 'lr'")?,
            weight_decay: value
                .get("hyperparams")
                .and_then(|h| h.get("weight_decay"))
                .and_then(as_number)
                .ok_or("hyperparams missing 'weight_decay'")?,
            seed: value
                .get("hyperparams")
                .and_then(|h| h.get("seed"))
                .and_then(Json::as_u64)
                .ok_or("hyperparams missing 'seed'")?,
            val_ratio: value
                .get("hyperparams")
                .and_then(|h| h.get("val_ratio"))
                .and_then(as_number)
                .ok_or("hyperparams missing 'val_ratio'")?,
        };
        Ok(Self {
            name: string("name")?,
            created_at: value
                .get("created_at")
                .and_then(Json::as_u64)
                .unwrap_or(0),
            features,
            label: string("label")?,
            classes,
            activation: config.activation,
            layers,
            config,
            samples: count("total")?,
            train_samples: count("train")?,
            val_samples: count("val")?,
            metrics: Metrics::from_json(value.get("metrics").ok_or("missing field 'metrics'")?)?,
            data_hash: string("data_hash")?,
            provenance: Provenance::from_json(
                value.get("provenance").ok_or("missing field 'provenance'")?,
            )?,
        })
    }

    /// Model metadata as JSON, without the weight matrices.
    pub fn summary_json(&self) -> Json {
        let layers: Vec<Json> = self
            .layers
            .iter()
            .enumerate()
            .map(|(index, layer)| {
                Json::object(vec![
                    ("index", Json::Int(index as i64)),
                    ("inputs", Json::Int(layer.inputs as i64)),
                    ("outputs", Json::Int(layer.outputs as i64)),
                    ("weights", Json::Int(layer.weights.len() as i64)),
                    ("biases", Json::Int(layer.bias.len() as i64)),
                    ("params", Json::Int(layer.params() as i64)),
                    ("weight_stats", stats_json(&layer.weights)),
                    ("bias_stats", stats_json(&layer.bias)),
                ])
            })
            .collect();
        Json::object(vec![
            ("name", Json::str(&self.name)),
            ("task", Json::str(TASK)),
            ("format", Json::str(FORMAT)),
            ("created_at", Json::Int(self.created_at.min(i64::MAX as u64) as i64)),
            (
                "features",
                Json::Array(self.features.iter().map(Json::str).collect()),
            ),
            ("label", Json::str(&self.label)),
            (
                "classes",
                Json::Array(self.classes.iter().map(Json::str).collect()),
            ),
            ("activation", Json::str(self.activation.as_str())),
            (
                "shapes",
                Json::Array(self.shapes().iter().map(|n| Json::Int(*n as i64)).collect()),
            ),
            ("layers", Json::Array(layers)),
            ("total_params", Json::Int(self.total_params() as i64)),
            ("hyperparams", self.config.to_json()),
            (
                "samples",
                Json::object(vec![
                    ("total", Json::Int(self.samples as i64)),
                    ("train", Json::Int(self.train_samples as i64)),
                    ("val", Json::Int(self.val_samples as i64)),
                ]),
            ),
            ("metrics", self.metrics.to_json()),
            ("data_hash", Json::str(&self.data_hash)),
            ("config_hash", Json::str(self.config_hash())),
            ("provenance", self.provenance.to_json()),
        ])
    }

    /// Raw parameters as JSON; `layer` selects one layer or all of them.
    pub fn params_json(&self, layer: Option<usize>) -> Result<Json, String> {
        let selected: Vec<(usize, &Layer)> = match layer {
            Some(index) => {
                let found = self
                    .layers
                    .get(index)
                    .ok_or_else(|| format!("layer index {index} out of range (model has {} layers)", self.layers.len()))?;
                vec![(index, found)]
            }
            None => self.layers.iter().enumerate().collect(),
        };
        let layers: Vec<Json> = selected
            .into_iter()
            .map(|(index, layer)| {
                let rows: Vec<Json> = (0..layer.outputs)
                    .map(|o| {
                        Json::Array(
                            layer.weights[o * layer.inputs..(o + 1) * layer.inputs]
                                .iter()
                                .map(|w| Json::Float(*w))
                                .collect(),
                        )
                    })
                    .collect();
                Json::object(vec![
                    ("index", Json::Int(index as i64)),
                    ("inputs", Json::Int(layer.inputs as i64)),
                    ("outputs", Json::Int(layer.outputs as i64)),
                    ("weights", Json::Array(rows)),
                    ("bias", Json::Array(layer.bias.iter().map(|b| Json::Float(*b)).collect())),
                ])
            })
            .collect();
        Ok(Json::object(vec![
            ("name", Json::str(&self.name)),
            ("total_params", Json::Int(self.total_params() as i64)),
            ("layers", Json::Array(layers)),
        ]))
    }
}

fn history_line(entry: &EpochMetrics) -> String {
    let mut line = format!(
        "    epoch {:>3}  loss {:.4}  accuracy {:.2}%",
        entry.epoch,
        entry.loss,
        entry.accuracy * 100.0
    );
    if let (Some(loss), Some(acc)) = (entry.val_loss, entry.val_accuracy) {
        line.push_str(&format!("  val_loss {loss:.4}  val_accuracy {:.2}%", acc * 100.0));
    }
    line.push('\n');
    line
}

impl Model {
    /// Human-readable overview for `gloam model show`.
    pub fn summary_text(&self, path: Option<&Path>) -> String {
        let mut out = String::new();
        out.push_str(&format!("model: {}\n", self.name));
        out.push_str(&format!("  task:        {TASK} (MLP, {})\n", self.activation.as_str()));
        out.push_str(&format!("  created_at:  {}\n", self.created_at));
        out.push_str(&format!(
            "  features:    {} ({})\n",
            self.features.join(", "),
            self.features.len()
        ));
        out.push_str(&format!("  label:       {}\n", self.label));
        out.push_str(&format!(
            "  classes:     {} ({})\n",
            self.classes.join(", "),
            self.classes.len()
        ));
        out.push_str(&format!("  architecture: {}\n", self.shapes_text()));
        out.push_str(&format!("  parameters:  {} total\n", self.total_params()));
        for (index, layer) in self.layers.iter().enumerate() {
            let w = stats(&layer.weights);
            let b = stats(&layer.bias);
            out.push_str(&format!(
                "    layer {index}: {:>4} -> {:<4} {:>6} params ({} weights + {} biases)  weights[min {:.4} max {:.4} mean {:.4} std {:.4}]  biases[min {:.4} max {:.4} mean {:.4}]\n",
                layer.inputs,
                layer.outputs,
                layer.params(),
                layer.weights.len(),
                layer.bias.len(),
                w.min,
                w.max,
                w.mean,
                w.std,
                b.min,
                b.max,
                b.mean,
            ));
        }
        out.push_str(&format!(
            "  hyperparams: lr={} batch_size={} epochs={} weight_decay={} seed={} val_ratio={} hidden={:?}\n",
            self.config.lr,
            self.config.batch_size,
            self.config.epochs,
            self.config.weight_decay,
            self.config.seed,
            self.config.val_ratio,
            self.config.hidden,
        ));
        out.push_str(&format!(
            "  samples:     total={} train={} val={}\n",
            self.samples, self.train_samples, self.val_samples
        ));
        out.push_str(&format!(
            "  metrics:     train_loss={:.4} train_accuracy={:.2}%",
            self.metrics.loss,
            self.metrics.accuracy * 100.0
        ));
        match (self.metrics.val_loss, self.metrics.val_accuracy) {
            (Some(loss), Some(acc)) => out.push_str(&format!(" val_loss={loss:.4} val_accuracy={:.2}%\n", acc * 100.0)),
            _ => out.push_str(" val_loss=- val_accuracy=-\n"),
        }
        if !self.metrics.history.is_empty() {
            out.push_str("  history:\n");
            let history = &self.metrics.history;
            // Long runs are abbreviated to first 2 and last 8 epochs.
            let abbreviated = history.len() > 12;
            if !abbreviated {
                for entry in history {
                    out.push_str(&history_line(entry));
                }
            } else {
                for entry in &history[..2] {
                    out.push_str(&history_line(entry));
                }
                out.push_str(&format!(
                    "    ... ({} epochs omitted, use --json for the full history)\n",
                    history.len() - 10
                ));
                for entry in &history[history.len() - 8..] {
                    out.push_str(&history_line(entry));
                }
            }
        }
        out.push_str(&format!("  data_hash:   {}\n", self.data_hash));
        out.push_str(&format!("  config_hash: {}\n", self.config_hash()));
        out.push_str(&format!(
            "  provenance:  {} / {} / {} ({})\n",
            self.provenance.origin.as_str(),
            self.provenance.model,
            self.provenance.prompt_version,
            self.provenance.generated_at
        ));
        if let Some(path) = path {
            out.push_str(&format!("  file:        {}\n", path.display()));
        }
        out
    }

    /// Parameter dump for `gloam model params`.
    pub fn params_text(&self, layer: Option<usize>, limit: Option<usize>) -> Result<String, String> {
        let selected: Vec<(usize, &Layer)> = match layer {
            Some(index) => {
                let found = self
                    .layers
                    .get(index)
                    .ok_or_else(|| format!("layer index {index} out of range (model has {} layers)", self.layers.len()))?;
                vec![(index, found)]
            }
            None => self.layers.iter().enumerate().collect(),
        };
        let mut out = format!("model: {} ({} parameters)\n", self.name, self.total_params());
        for (index, layer) in selected {
            out.push_str(&format!(
                "layer {index}: {} -> {} ({} weights + {} biases)\n",
                layer.inputs,
                layer.outputs,
                layer.weights.len(),
                layer.bias.len()
            ));
            out.push_str("  weights:\n");
            let mut shown = 0;
            for o in 0..layer.outputs {
                let mut line = format!("    [{o:>3}]");
                for i in 0..layer.inputs {
                    if limit.map_or(false, |max| shown >= max) {
                        break;
                    }
                    line.push_str(&format!(" {:>10.6}", layer.weights[o * layer.inputs + i]));
                    shown += 1;
                }
                if limit.map_or(false, |max| shown >= max) && o + 1 < layer.outputs {
                    line.push_str(" ...");
                }
                out.push_str(&line);
                out.push('\n');
                if limit.map_or(false, |max| shown >= max) {
                    if shown < layer.weights.len() {
                        out.push_str(&format!(
                            "    ... ({} more weights hidden, drop --limit to see all)\n",
                            layer.weights.len() - shown
                        ));
                    }
                    break;
                }
            }
            out.push_str("  bias:\n");
            let mut line = String::from("    ");
            let mut showed = 0;
            for (i, b) in layer.bias.iter().enumerate() {
                if limit.map_or(false, |max| showed >= max) {
                    break;
                }
                line.push_str(&format!(" [{i:>3}] {:>10.6}", b));
                showed += 1;
                if showed % 4 == 0 && showed < layer.bias.len() {
                    out.push_str(&line);
                    out.push('\n');
                    line = String::from("    ");
                }
            }
            if !line.trim().is_empty() {
                out.push_str(&line);
                out.push('\n');
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------- stats

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stats {
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub std: f64,
}

fn stats(values: &[f64]) -> Stats {
    if values.is_empty() {
        return Stats {
            min: 0.0,
            max: 0.0,
            mean: 0.0,
            std: 0.0,
        };
    }
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / values.len() as f64;
    Stats {
        min,
        max,
        mean,
        std: variance.sqrt(),
    }
}

fn stats_json(values: &[f64]) -> Json {
    let s = stats(values);
    Json::object(vec![
        ("min", Json::Float(s.min)),
        ("max", Json::Float(s.max)),
        ("mean", Json::Float(s.mean)),
        ("std", Json::Float(s.std)),
    ])
}

// ---------------------------------------------------------------- training

/// Deterministic SplitMix64 generator: same seed, same shuffle and init.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn shuffle<T>(&mut self, items: &mut [T]) {
        if items.len() < 2 {
            return;
        }
        for i in (1..items.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            items.swap(i, j);
        }
    }
}

fn softmax(logits: &[f64]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|z| (z - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    if sum <= 0.0 {
        vec![1.0 / logits.len() as f64; logits.len()]
    } else {
        exps.into_iter().map(|e| e / sum).collect()
    }
}

fn argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best
}

/// Hidden activations kept during a forward pass for backpropagation.
struct ForwardCache {
    /// Input to each layer: `inputs[0]` is the feature vector, `inputs[l]` is the
    /// activation returned by layer `l - 1`.
    inputs: Vec<Vec<f64>>,
    /// Pre-activation outputs `W x + b` of every layer.
    pre_acts: Vec<Vec<f64>>,
    logits: Vec<f64>,
}

fn forward_cache(layers: &[Layer], activation: Activation, x: &[f64]) -> ForwardCache {
    let last = layers.len().saturating_sub(1);
    let mut inputs = Vec::with_capacity(layers.len());
    let mut pre_acts = Vec::with_capacity(layers.len());
    let mut current = x.to_vec();
    for (index, layer) in layers.iter().enumerate() {
        inputs.push(current.clone());
        let mut z = layer.forward(&current);
        if index != last {
            for value in &mut z {
                *value = activation.apply(*value);
            }
        }
        pre_acts.push(z.clone());
        current = z;
    }
    ForwardCache {
        inputs,
        pre_acts,
        logits: current,
    }
}

struct AdamState {
    m_w: Vec<f64>,
    v_w: Vec<f64>,
    m_b: Vec<f64>,
    v_b: Vec<f64>,
}

impl AdamState {
    fn zeros(layer: &Layer) -> Self {
        Self {
            m_w: vec![0.0; layer.weights.len()],
            v_w: vec![0.0; layer.weights.len()],
            m_b: vec![0.0; layer.bias.len()],
            v_b: vec![0.0; layer.bias.len()],
        }
    }
}

fn evaluate(
    layers: &[Layer],
    activation: Activation,
    xs: &[Vec<f64>],
    ys: &[usize],
    indices: &[usize],
) -> (f64, f64) {
    if indices.is_empty() {
        return (0.0, 0.0);
    }
    let mut loss = 0.0;
    let mut correct = 0usize;
    for &index in indices {
        let cache = forward_cache(layers, activation, &xs[index]);
        let probs = softmax(&cache.logits);
        loss += -probs[ys[index]].max(1e-12).ln();
        if argmax(&probs) == ys[index] {
            correct += 1;
        }
    }
    let n = indices.len() as f64;
    (loss / n, correct as f64 / n)
}

/// `(feature columns, label, feature values, class indices, sorted classes)`
fn prepare_rows(
    rows: &[BTreeMap<String, String>],
    cfg: &TrainConfig,
    caller: &str,
) -> Result<(Vec<String>, Vec<Vec<f64>>, Vec<usize>, Vec<String>), String> {
    if rows.is_empty() {
        return Err(format!("{caller}: no rows to train on"));
    }
    let features = if cfg.features.is_empty() {
        let mut names: BTreeSet<String> = BTreeSet::new();
        for row in rows {
            for key in row.keys() {
                if key != &cfg.label {
                    names.insert(key.clone());
                }
            }
        }
        names.into_iter().collect()
    } else {
        cfg.features.clone()
    };
    if features.is_empty() {
        return Err(format!("{caller}: no feature columns found"));
    }
    if features.iter().any(|f| f == &cfg.label) {
        return Err(format!(
            "{caller}: the label column '{}' must not also be a feature",
            cfg.label
        ));
    }
    let mut labels = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let label = row
            .get(&cfg.label)
            .ok_or_else(|| format!("{caller}: row {index} has no label column '{}'", cfg.label))?;
        if label.trim().is_empty() {
            return Err(format!("{caller}: row {index} has an empty label"));
        }
        labels.push(label.clone());
    }
    let classes: Vec<String> = labels.iter().cloned().collect::<BTreeSet<_>>().into_iter().collect();
    if classes.len() < 2 {
        return Err(format!(
            "{caller}: need at least 2 classes in '{}', found {}",
            cfg.label,
            classes.len()
        ));
    }
    let mut xs = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let mut x = Vec::with_capacity(features.len());
        for feature in &features {
            let raw = row
                .get(feature)
                .ok_or_else(|| format!("{caller}: row {index} has no feature column '{feature}'"))?;
            let value: f64 = raw
                .trim()
                .parse()
                .map_err(|_| format!("{caller}: row {index} feature '{feature}' is not a number: {raw:?}"))?;
            if !value.is_finite() {
                return Err(format!("{caller}: row {index} feature '{feature}' is not finite"));
            }
            x.push(value);
        }
        xs.push(x);
    }
    let ys: Vec<usize> = labels
        .iter()
        .map(|label| classes.binary_search(label).expect("label comes from the class set"))
        .collect();
    Ok((features, xs, ys, classes))
}

fn data_fingerprint(rows: &[BTreeMap<String, String>]) -> String {
    let mut buffer = String::new();
    for row in rows {
        for (key, value) in row {
            buffer.push_str(key);
            buffer.push('=');
            buffer.push_str(value);
            buffer.push(';');
        }
        buffer.push('\n');
    }
    source_hash(&buffer)
}

/// Train an MLP classifier on `rows` (column name → raw cell text).
pub fn fit(
    name: &str,
    rows: &[BTreeMap<String, String>],
    cfg: &TrainConfig,
) -> Result<Model, String> {
    validate_model_name(name)?;
    let (features, xs, ys, classes) = prepare_rows(rows, cfg, "train.fit")?;
    let n = rows.len();

    // Architecture: features -> hidden... -> classes.
    let mut dims = vec![features.len()];
    dims.extend(cfg.hidden.iter().copied());
    dims.push(classes.len());
    let mut rng = Rng::new(cfg.seed ^ 0x5EED_1234);
    let mut layers = Vec::with_capacity(dims.len() - 1);
    for pair in dims.windows(2) {
        let (inputs, outputs) = (pair[0], pair[1]);
        let limit = (6.0 / (inputs + outputs) as f64).sqrt();
        let mut layer = Layer::zeros(inputs, outputs);
        for weight in &mut layer.weights {
            *weight = (rng.next_f64() * 2.0 - 1.0) * limit;
        }
        layers.push(layer);
    }

    // Deterministic train/validation split: shuffle with the seed, hold out val first.
    let mut order: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut order);
    let val_count = if cfg.val_ratio > 0.0 && n >= 5 {
        (((n as f64) * cfg.val_ratio).round() as usize).min(n - 2)
    } else {
        0
    };
    let (val_idx, train_idx) = order.split_at(val_count);
    let mut train_order = train_idx.to_vec();

    let beta1 = 0.9_f64;
    let beta2 = 0.999_f64;
    let eps = 1e-8_f64;
    let mut adam: Vec<AdamState> = layers.iter().map(AdamState::zeros).collect();
    let mut step: u64 = 0;
    let mut history = Vec::with_capacity(cfg.epochs);

    for epoch in 1..=cfg.epochs {
        rng.shuffle(&mut train_order);
        for batch in train_order.chunks(cfg.batch_size.max(1)) {
            step += 1;
            let mut grad_w: Vec<Vec<f64>> = layers.iter().map(|l| vec![0.0; l.weights.len()]).collect();
            let mut grad_b: Vec<Vec<f64>> = layers.iter().map(|l| vec![0.0; l.bias.len()]).collect();
            let scale = 1.0 / batch.len() as f64;
            for &index in batch {
                let cache = forward_cache(&layers, cfg.activation, &xs[index]);
                let probs = softmax(&cache.logits);
                let mut delta: Vec<f64> = probs;
                delta[ys[index]] -= 1.0;
                for value in &mut delta {
                    *value *= scale;
                }
                for l in (0..layers.len()).rev() {
                    let layer = &layers[l];
                    let input = &cache.inputs[l];
                    for o in 0..layer.outputs {
                        let d = delta[o];
                        grad_b[l][o] += d;
                        let row = &mut grad_w[l][o * layer.inputs..(o + 1) * layer.inputs];
                        for i in 0..layer.inputs {
                            row[i] += d * input[i];
                        }
                    }
                    if l > 0 {
                        let mut previous = vec![0.0; layer.inputs];
                        for o in 0..layer.outputs {
                            let d = delta[o];
                            let row = &layer.weights[o * layer.inputs..(o + 1) * layer.inputs];
                            for i in 0..layer.inputs {
                                previous[i] += row[i] * d;
                            }
                        }
                        let pre = &cache.pre_acts[l - 1];
                        for i in 0..previous.len() {
                            previous[i] *= cfg.activation.derivative(pre[i]);
                        }
                        delta = previous;
                    }
                }
            }

            // AdamW: decoupled weight decay on weights, plain Adam on biases.
            let bias_correction1 = 1.0 - beta1.powi(step as i32);
            let bias_correction2 = 1.0 - beta2.powi(step as i32);
            for (l, layer) in layers.iter_mut().enumerate() {
                let state = &mut adam[l];
                for i in 0..layer.weights.len() {
                    let g = grad_w[l][i];
                    let m = beta1 * state.m_w[i] + (1.0 - beta1) * g;
                    let v = beta2 * state.v_w[i] + (1.0 - beta2) * g * g;
                    state.m_w[i] = m;
                    state.v_w[i] = v;
                    let m_hat = m / bias_correction1;
                    let v_hat = v / bias_correction2;
                    let w = &mut layer.weights[i];
                    *w -= cfg.lr * cfg.weight_decay * *w;
                    *w -= cfg.lr * m_hat / (v_hat.sqrt() + eps);
                }
                for i in 0..layer.bias.len() {
                    let g = grad_b[l][i];
                    let m = beta1 * state.m_b[i] + (1.0 - beta1) * g;
                    let v = beta2 * state.v_b[i] + (1.0 - beta2) * g * g;
                    state.m_b[i] = m;
                    state.v_b[i] = v;
                    let m_hat = m / bias_correction1;
                    let v_hat = v / bias_correction2;
                    layer.bias[i] -= cfg.lr * m_hat / (v_hat.sqrt() + eps);
                }
            }
        }

        let (loss, accuracy) = evaluate(&layers, cfg.activation, &xs, &ys, train_idx);
        let (val_loss, val_accuracy) = if val_idx.is_empty() {
            (None, None)
        } else {
            let (l, a) = evaluate(&layers, cfg.activation, &xs, &ys, val_idx);
            (Some(l), Some(a))
        };
        history.push(EpochMetrics {
            epoch,
            loss,
            accuracy,
            val_loss,
            val_accuracy,
        });
    }

    let last = history.last().expect("epochs >= 1");
    let metrics = Metrics {
        loss: last.loss,
        accuracy: last.accuracy,
        val_loss: last.val_loss,
        val_accuracy: last.val_accuracy,
        history,
    };

    let resolved = TrainConfig {
        features: features.clone(),
        ..cfg.clone()
    };
    let config_json = resolved.to_json().compact();
    let provenance = Provenance::new(MODEL_KIND, MODEL_VERSION, Origin::Learned, &config_json);

    Ok(Model {
        name: name.to_owned(),
        created_at: now_unix(),
        features,
        label: cfg.label.clone(),
        classes,
        activation: cfg.activation,
        layers,
        config: resolved,
        samples: n,
        train_samples: train_idx.len(),
        val_samples: val_idx.len(),
        metrics,
        data_hash: data_fingerprint(rows),
        provenance,
    })
}

/// Build a model record from an MLP trained in a Gloam script (`std/nn`) so it can
/// be saved and inspected with `gloam model ...` like models from `train.fit`.
#[allow(clippy::too_many_arguments)]
pub fn from_script(
    name: &str,
    features: Vec<String>,
    label: String,
    classes: Vec<String>,
    activation: Activation,
    layers: Vec<Layer>,
    metrics: Metrics,
    samples: usize,
    data_hash: String,
) -> Result<Model, String> {
    validate_model_name(name)?;
    if features.is_empty() {
        return Err("nn.save: meta needs a non-empty 'features' list".to_owned());
    }
    if classes.len() < 2 {
        return Err("nn.save: meta needs at least 2 'classes'".to_owned());
    }
    if layers.is_empty() {
        return Err("nn.save: model has no linear layers".to_owned());
    }
    if layers[0].inputs != features.len() {
        return Err(format!(
            "nn.save: first linear layer expects {} inputs but meta lists {} features",
            layers[0].inputs,
            features.len()
        ));
    }
    for pair in layers.windows(2) {
        if pair[0].outputs != pair[1].inputs {
            return Err(format!(
                "nn.save: layer shapes do not chain: {} -> {} followed by {} -> {}",
                pair[0].inputs, pair[0].outputs, pair[1].inputs, pair[1].outputs
            ));
        }
    }
    let last = layers.last().unwrap();
    if last.outputs != classes.len() {
        return Err(format!(
            "nn.save: last linear layer outputs {} values but meta lists {} classes",
            last.outputs,
            classes.len()
        ));
    }
    let hidden: Vec<usize> = layers[..layers.len() - 1].iter().map(|layer| layer.outputs).collect();
    let config = TrainConfig {
        features: features.clone(),
        label: label.clone(),
        hidden,
        activation,
        epochs: 0,
        batch_size: 0,
        lr: 0.0,
        weight_decay: 0.0,
        seed: 0,
        val_ratio: 0.0,
    };
    let config_json = config.to_json().compact();
    let provenance = Provenance::new(MODEL_KIND, "script", Origin::Learned, &config_json);
    Ok(Model {
        name: name.to_owned(),
        created_at: now_unix(),
        features,
        label,
        classes,
        activation,
        layers,
        config,
        samples,
        train_samples: samples,
        val_samples: 0,
        metrics,
        data_hash,
        provenance,
    })
}

// ---------------------------------------------------------------- store

/// Model names double as file names under `.gloam/models/`.
pub fn is_valid_model_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphanumeric() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

fn validate_model_name(name: &str) -> Result<(), String> {
    if is_valid_model_name(name) {
        Ok(())
    } else {
        Err(format!(
            "invalid model name '{name}': use letters, digits, '_' or '-', starting with a letter or '_'"
        ))
    }
}

/// Directory-backed model store. Root defaults to `<project>/.gloam/models`.
#[derive(Debug, Clone)]
pub struct ModelStore {
    root: PathBuf,
}

impl ModelStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn in_project(project: &Path) -> Self {
        Self::new(project.join(".gloam").join("models"))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn path_for(&self, name: &str) -> PathBuf {
        self.root.join(format!("{name}.json"))
    }

    pub fn exists(&self, name: &str) -> bool {
        is_valid_model_name(name) && self.path_for(name).is_file()
    }

    pub fn save(&self, model: &Model) -> Result<PathBuf, String> {
        validate_model_name(&model.name)?;
        fs::create_dir_all(&self.root)
            .map_err(|e| format!("cannot create {}: {e}", self.root.display()))?;
        let path = self.path_for(&model.name);
        fs::write(&path, model.to_json().compact())
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        Ok(path)
    }

    pub fn load(&self, name: &str) -> Result<Model, String> {
        validate_model_name(name)?;
        let path = self.path_for(name);
        let text = fs::read_to_string(&path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                format!("model '{name}' not found (looked in {})", path.display())
            } else {
                format!("cannot read {}: {e}", path.display())
            }
        })?;
        let value = Json::parse(&text).map_err(|e| format!("invalid model file {}: {e}", path.display()))?;
        Model::from_json(&value).map_err(|e| format!("invalid model file {}: {e}", path.display()))
    }

    /// All models, sorted by name. An absent directory is an empty store.
    pub fn list(&self) -> Result<Vec<Model>, String> {
        let entries = match fs::read_dir(&self.root) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(format!("cannot read {}: {e}", self.root.display())),
        };
        let mut models = Vec::new();
        for entry in entries.filter_map(Result::ok) {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let text = fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            let value = Json::parse(&text).map_err(|e| format!("invalid model file {}: {e}", path.display()))?;
            // `.gloam/models/` can also hold checkpoints written by other tools
            // (e.g. a custom Gloam architecture); only list `gloam-model/1` files.
            if value.get("format").and_then(Json::as_str) != Some(FORMAT) {
                continue;
            }
            models.push(Model::from_json(&value).map_err(|e| format!("invalid model file {}: {e}", path.display()))?);
        }
        models.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(models)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store(name: &str) -> (ModelStore, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "gloam-ai-models-{name}-{}-{}",
            std::process::id(),
            now_unix()
        ));
        let _ = fs::remove_dir_all(&dir);
        (ModelStore::new(&dir), dir)
    }

    /// Three well separated classes in two dimensions.
    fn clustered_rows() -> Vec<BTreeMap<String, String>> {
        let centers = [("a", "0.0", "0.0"), ("b", "5.0", "0.0"), ("c", "0.0", "5.0")];
        let mut rows = Vec::new();
        let offsets = ["0.0", "0.3", "-0.3", "0.5"];
        for (label, cx, cy) in centers {
            for (i, off) in offsets.iter().enumerate() {
                let mut row = BTreeMap::new();
                let x: f64 = cx.parse::<f64>().unwrap() + (i as f64 - 1.5) * 0.05 + off.parse::<f64>().unwrap() * 0.2;
                let y: f64 = cy.parse::<f64>().unwrap() - off.parse::<f64>().unwrap() * 0.15;
                row.insert("x".to_owned(), format!("{x:.4}"));
                row.insert("y".to_owned(), format!("{y:.4}"));
                row.insert("species".to_owned(), label.to_owned());
                rows.push(row);
            }
        }
        rows
    }

    fn config() -> TrainConfig {
        TrainConfig {
            label: "species".to_owned(),
            hidden: vec![8],
            epochs: 40,
            batch_size: 6,
            lr: 0.05,
            weight_decay: 0.0001,
            seed: 7,
            val_ratio: 0.2,
            ..TrainConfig::default()
        }
    }

    #[test]
    fn trains_mlp_to_high_accuracy_and_is_deterministic() {
        let rows = clustered_rows();
        let first = fit("clusters", &rows, &config()).unwrap();
        assert_eq!(first.features, vec!["x".to_owned(), "y".to_owned()]);
        assert_eq!(first.classes, vec!["a", "b", "c"]);
        assert_eq!(first.shapes(), vec![2, 8, 3]);
        assert_eq!(first.total_params(), 2 * 8 + 8 + 8 * 3 + 3);
        assert!(first.metrics.accuracy >= 0.9, "train accuracy {}", first.metrics.accuracy);
        assert!(first.metrics.val_loss.is_some());
        assert_eq!(first.metrics.history.len(), 40);
        // Loss goes down over training.
        let first_loss = first.metrics.history.first().unwrap().loss;
        let last_loss = first.metrics.history.last().unwrap().loss;
        assert!(last_loss < first_loss, "loss {first_loss} -> {last_loss}");

        let second = fit("clusters", &rows, &config()).unwrap();
        assert_eq!(first.layers, second.layers, "same seed must give the same weights");
        assert_eq!(first.metrics.loss, second.metrics.loss);

        // A different seed changes the initialisation.
        let mut other = config();
        other.seed = 99;
        let third = fit("clusters", &rows, &other).unwrap();
        assert_ne!(first.layers, third.layers);

        // Prediction agrees with the class layout.
        let mut row = BTreeMap::new();
        row.insert("x".to_owned(), "0.05".to_owned());
        row.insert("y".to_owned(), "0.02".to_owned());
        let prediction = first.predict_row(&row).unwrap();
        assert_eq!(prediction.label, "a");
        assert!(prediction.confidence > 0.5);
        assert_eq!(prediction.probs.len(), 3);
        assert!((prediction.probs.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn nonlinear_problem_needs_and_uses_the_hidden_layer() {
        // A plus-shaped band: label 1 near the diagonal band x + y > 1.5, else 0.
        // It is linearly separable, but check tanh and a two-layer MLP also work.
        let mut rows = Vec::new();
        for i in 0..12 {
            let x = i as f64 / 11.0 * 2.0;
            for j in 0..12 {
                let y = j as f64 / 11.0 * 2.0;
                let label = if x + y > 1.5 && x + y < 2.5 { "on" } else { "off" };
                let mut row = BTreeMap::new();
                row.insert("x".to_owned(), format!("{x:.4}"));
                row.insert("y".to_owned(), format!("{y:.4}"));
                row.insert("state".to_owned(), label.to_owned());
                rows.push(row);
            }
        }
        let cfg = TrainConfig {
            label: "state".to_owned(),
            hidden: vec![6, 4],
            activation: Activation::Tanh,
            epochs: 80,
            batch_size: 16,
            lr: 0.05,
            seed: 3,
            val_ratio: 0.0,
            ..TrainConfig::default()
        };
        let model = fit("band", &rows, &cfg).unwrap();
        assert_eq!(model.shapes(), vec![2, 6, 4, 2]);
        assert!(model.metrics.accuracy > 0.9, "accuracy {}", model.metrics.accuracy);
        assert!(model.metrics.val_loss.is_none());
    }

    #[test]
    fn rejects_bad_rows_and_configs() {
        let rows = clustered_rows();
        let mut cfg = config();
        cfg.label = "missing".to_owned();
        assert!(fit("bad", &rows, &cfg).is_err());
        cfg.label = "species".to_owned();

        let mut invalid = Vec::new();
        invalid.push(Json::parse(r#"{"label":"species","lr":-1}"#).unwrap());
        invalid.push(Json::parse(r#"{"label":"species","epochs":0}"#).unwrap());
        invalid.push(Json::parse(r#"{"label":"species","hidden":[0]}"#).unwrap());
        invalid.push(Json::parse(r#"{"label":"species","activation":"gelu"}"#).unwrap());
        invalid.push(Json::parse(r#"{"label":"species","val_ratio":2}"#).unwrap());
        for config in invalid {
            assert!(TrainConfig::from_json(&config).is_err(), "{config:?}");
        }
        assert!(TrainConfig::from_json(&Json::parse(r#"{"label":"species"}"#).unwrap()).is_ok());

        // Non-numeric feature values are reported with the row index.
        let mut broken = rows.clone();
        broken[3].insert("x".to_owned(), "abc".to_owned());
        let err = fit("bad", &broken, &config()).unwrap_err();
        assert!(err.contains("row 3") && err.contains("'x'"), "{err}");

        // One class is not a classification problem.
        let mut single = rows.clone();
        for row in &mut single {
            row.insert("species".to_owned(), "a".to_owned());
        }
        assert!(fit("bad", &single, &config()).is_err());

        assert!(!is_valid_model_name("../x"));
        assert!(!is_valid_model_name("a b"));
        assert!(!is_valid_model_name(""));
        assert!(is_valid_model_name("iris_mlp-2"));
    }

    #[test]
    fn store_round_trips_and_reports_summary_and_params() {
        let (store, dir) = temp_store("store");
        let model = fit("clusters", &clustered_rows(), &config()).unwrap();
        assert!(store.list().unwrap().is_empty());
        let path = store.save(&model).unwrap();
        assert!(path.is_file());
        assert!(store.exists("clusters"));

        let loaded = store.load("clusters").unwrap();
        assert_eq!(loaded, model);
        assert_eq!(loaded.total_params(), model.total_params());
        assert_eq!(loaded.config_hash(), model.config_hash());
        assert_eq!(loaded.shapes_text(), "2 -> 8 -> 3");

        let summary = loaded.summary_json();
        assert!(summary.get("layers").is_some());
        assert!(summary.get("total_params").unwrap().as_i64() == Some(model.total_params() as i64));
        let layer0 = &summary.get("layers").unwrap().as_array().unwrap()[0];
        assert_eq!(layer0.get("weights").unwrap().as_i64(), Some(16));
        assert!(layer0.get("weight_stats").is_some());
        let summary_text = summary.compact();
        assert!(!summary_text.contains("\"bias\":["), "summary must not carry the parameter matrices");
        assert!(!summary_text.contains("\"weights\":[["), "summary must not carry the weight matrices");

        let all = loaded.params_json(None).unwrap();
        assert_eq!(all.get("layers").unwrap().as_array().unwrap().len(), 2);
        let one = loaded.params_json(Some(1)).unwrap();
        let rows = one.get("layers").unwrap().as_array().unwrap()[0]
            .get("weights")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].as_array().unwrap().len(), 8);
        assert!(loaded.params_json(Some(5)).is_err());

        let text = loaded.summary_text(Some(&path));
        assert!(text.contains("architecture: 2 -> 8 -> 3"), "{text}");
        assert!(
            text.contains(&format!("parameters:  {} total", model.total_params())),
            "{text}"
        );
        assert!(text.contains("accuracy"), "{text}");

        let limited = loaded.params_text(None, Some(4)).unwrap();
        assert!(limited.contains("more weights hidden"), "{limited}");
        let full = loaded.params_text(Some(0), None).unwrap();
        assert!(full.contains("layer 0: 2 -> 8"), "{full}");
        assert!(!full.contains("more weights hidden"), "{full}");
        assert!(loaded.params_text(Some(9), None).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn list_skips_json_files_of_other_formats() {
        let dir = std::env::temp_dir().join(format!("gloam-model-list-skip-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = ModelStore::in_project(&dir);
        let model = Model::new("mlp", 2, 3, vec![8], Activation::Relu, 42);
        store.save(&model).unwrap();
        fs::write(
            store.root().join("custom_arch.json"),
            r#"{"format":"vesper-gpt-glm/1","cfg":{"dim":48}}"#,
        )
        .unwrap();
        let names: Vec<String> = store.list().unwrap().into_iter().map(|m| m.name).collect();
        assert_eq!(names, vec!["mlp".to_string()]);
        // 显式按名字加载仍然成功，不存在的模型正常报错
        assert!(store.load("mlp").is_ok());
        assert!(store.load("custom_arch").is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}