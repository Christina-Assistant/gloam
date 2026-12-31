//! gloam-ai — Gloam 的 AI 成长层。
//!
//! 目标不是"给语言塞一个 `ask()`"，而是让 gloam 成为一个**记得住、学得会、但从不擅自变**
//! 的成长型语言：AI 提出 → 编译器和测试把关 → 资产沉淀 → 下次优先复用；失败反例回流训练。
//!
//! 模块对应需求中的成长层次（见仓库根目录 `TODO.md`）：
//!
//! | 层次 | 模块 | 作用 |
//! | --- | --- | --- |
//! | L1 技能积累 | [`skill`] | 带类型、能力清单、来源元数据的已验证技能库（`.gloam/skills/`） |
//! | L1 可复现 | [`cache`] | AI 响应录制/回放缓存（`.gloam/ai-cache/`） |
//! | L1 溯源 | [`provenance`] | 模型 / prompt 版本 / 源码指纹 / 来源（ai/human/learned） |
//! | L2 AI 蒸馏 | [`distill`] | 反复调用的 AI 结果沉淀为确定性代码的晋升规则 |
//! | 成长度量 | [`growth`] | 覆盖率、AI 调用比、一次通过率等指标（`.gloam/growth.json`） |
//! | 模型接入 | [`provider`] | OpenAI 兼容 `/chat/completions` 客户端（默认本地 Vesper） |
//! | 基础设施 | [`json`] | 零依赖的最小 JSON 读写 |
//!
//! 设计红线（见 TODO.md）：未验证不入库、AI 永远是可选效果、一切可回滚、
//! 不运行时自改语法/语义——成长发生在技能库和模型上，约束来自编译器和测试。

pub mod cache;
pub mod counterexample;
pub mod distill;
pub mod growth;
pub mod json;
pub mod model;
pub mod provenance;
pub mod safetensors;
pub mod provider;
pub mod skill;

pub use cache::AiCache;
pub use growth::GrowthMetrics;
pub use model::{Model, ModelStore, TrainConfig};
pub use provenance::{Origin, Provenance};
pub use provider::{AiConfig, ChatRequest, Provider, VesperProvider};
pub use skill::{Skill, SkillStatus, SkillStore};
