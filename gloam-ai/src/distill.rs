//! L2 growth: distilling repeated AI calls into deterministic code.
//!
//! The rule is conservative on purpose: a specialization is only promoted when it has
//! been checked on a held-out set of sufficient size and reaches the pass threshold.
//! Until then the AI call remains the fallback. The store only models the decision; the
//! actual induction (rules / small local model) and verification run belong to the
//! runtime and `gloam do`.

pub const DEFAULT_THRESHOLD: f64 = 0.95;
/// A held-out set smaller than this never promotes, regardless of pass rate.
pub const MIN_HELD_OUT: usize = 20;

#[derive(Debug, Clone, PartialEq)]
pub struct Specialization {
    pub skill: String,
    /// Recorded `(input, output)` pairs available for induction.
    pub examples: usize,
    /// Pairs never shown to the inducer, used only for scoring.
    pub held_out: usize,
    pub passed: usize,
    pub threshold: f64,
}

impl Specialization {
    pub fn new(skill: impl Into<String>, examples: usize, held_out: usize, passed: usize) -> Self {
        Self {
            skill: skill.into(),
            examples,
            held_out,
            passed: passed.min(held_out),
            threshold: DEFAULT_THRESHOLD,
        }
    }

    pub fn with_threshold(mut self, threshold: f64) -> Self {
        self.threshold = threshold.clamp(0.0, 1.0);
        self
    }

    pub fn pass_rate(&self) -> f64 {
        if self.held_out == 0 {
            0.0
        } else {
            self.passed as f64 / self.held_out as f64
        }
    }

    /// Promote to a deterministic implementation only when the held-out set is large
    /// enough and the pass rate meets the threshold.
    pub fn should_promote(&self) -> bool {
        self.held_out >= MIN_HELD_OUT
            && self.examples >= self.held_out
            && self.pass_rate() >= self.threshold
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promotes_only_with_enough_held_out_and_pass_rate() {
        assert!(Specialization::new("extract", 100, 20, 20).should_promote());
        // 19/20 = 0.95 meets the threshold.
        assert!(Specialization::new("extract", 100, 20, 19).should_promote());
        // 18/20 = 0.90 is below it.
        assert!(!Specialization::new("extract", 100, 20, 18).should_promote());
        // Too few held-out examples, even with 100%.
        assert!(!Specialization::new("extract", 5, 5, 5).should_promote());
        assert!(!Specialization::new("extract", 10, 0, 0).should_promote());
        // Held-out cannot exceed all recorded examples.
        assert!(!Specialization::new("extract", 10, 20, 20).should_promote());
    }

    #[test]
    fn custom_threshold_is_clamped() {
        let strict = Specialization::new("x", 100, 20, 19).with_threshold(0.99);
        assert!(!strict.should_promote());
        let loose = Specialization::new("x", 100, 20, 16).with_threshold(2.0);
        assert_eq!(loose.threshold, 1.0);
        assert!(!loose.should_promote());
    }
}
