//! `expect timeline`: the steps must appear in order, each within its limit of the
//! one before.

use crate::pattern;
use std::rc::Rc;

/// A step's text (a `match` pattern that may sit anywhere in a line) and its limit.
pub struct Step {
    pub text: String,
    pub within_ms: Option<i64>,
}

const DAY_MS: i64 = 24 * 60 * 60 * 1000;

#[derive(Clone, Copy, PartialEq)]
enum Clock {
    /// `[   12.345678]`, as `dmesg` prints it.
    SinceBoot,
    /// `18:48:31.250`, as in `journalctl` and `logcat`.
    TimeOfDay,
}

pub fn check(lines: &[String], steps: &[Step]) -> Result<(), String> {
    // Compile the brace patterns once; plain text needs no matcher.
    let matchers: Vec<Option<Rc<Vec<pattern::Piece>>>> = steps
        .iter()
        .map(|step| {
            if step.text.contains(['{', '}']) {
                pattern::parse_cached(&format!("{{_}}{}{{_}}", step.text)).map(Some)
            } else {
                Ok(None)
            }
        })
        .collect::<Result<_, _>>()?;
    let mut next = 0;
    let mut clock = None;
    let mut now = None;
    let mut first = None;
    // Line number and time of the step found last.
    let mut previous: Option<(usize, Option<i64>)> = None;

    for (index, line) in lines.iter().enumerate() {
        let number = index + 1;
        if let Some((ms, kind)) = timestamp(line) {
            // The first timestamp decides the format; others are just text.
            if *clock.get_or_insert(kind) == kind {
                now = Some(ms);
                first.get_or_insert(ms);
            }
        }
        let Some(step) = steps.get(next) else { break };
        if !contains(line, &step.text, &matchers[next]) {
            continue;
        }
        if let Some(limit) = step.within_ms {
            let since = previous.map_or(first, |(_, time)| time);
            let after = if next == 0 {
                "the start of the log".to_string()
            } else {
                format!("'{}'", steps[next - 1].text)
            };
            let (Some(from), Some(to)) = (since, now) else {
                return Err(format!("cannot time '{}': no timestamp up to line {number}", step.text));
            };
            let gap = elapsed(from, to, clock)
                .ok_or_else(|| format!("time goes backwards before line {number} (reboot?)"))?;
            if gap > limit {
                return Err(format!(
                    "'{}' came {} after {after}, limit {} (line {number})",
                    step.text,
                    span_text(gap),
                    span_text(limit)
                ));
            }
        }
        previous = Some((number, now));
        next += 1;
    }

    let Some(missing) = steps.get(next) else { return Ok(()) };
    let Some((number, time)) = previous else {
        return Err(format!("'{}' never appeared", missing.text));
    };
    let waited = match (time, now) {
        (Some(from), Some(to)) => elapsed(from, to, clock)
            .filter(|gap| *gap > 0)
            .map(|gap| format!("; the log goes on for {}", span_text(gap))),
        _ => None,
    };
    Err(format!(
        "'{}' never appeared after '{}' (line {number}){}",
        missing.text,
        steps[next - 1].text,
        waited.unwrap_or_default()
    ))
}

fn contains(line: &str, text: &str, compiled: &Option<Rc<Vec<pattern::Piece>>>) -> bool {
    // Plain text is by far the common case and needs no backtracking.
    match compiled {
        Some(pieces) => pattern::matches(pieces, line).is_some(),
        None => line.contains(text),
    }
}

fn elapsed(from: i64, to: i64, clock: Option<Clock>) -> Option<i64> {
    if to >= from {
        Some(to - from)
    } else if clock == Some(Clock::TimeOfDay) {
        Some(to - from + DAY_MS) // past midnight
    } else {
        None
    }
}

fn timestamp(line: &str) -> Option<(i64, Clock)> {
    if let Some((inside, _)) = line.trim_start().strip_prefix('[').and_then(|rest| rest.split_once(']')) {
        if let Ok(seconds) = inside.trim().parse::<f64>() {
            if seconds.is_finite() && seconds >= 0.0 {
                return Some(((seconds * 1000.0).round() as i64, Clock::SinceBoot));
            }
        }
    }
    let bytes = line.as_bytes();
    (0..bytes.len()).find_map(|i| {
        if i > 0 && bytes[i - 1].is_ascii_digit() {
            return None;
        }
        time_of_day(&bytes[i..]).map(|ms| (ms, Clock::TimeOfDay))
    })
}

/// `HH:MM:SS` with an optional fraction, at the start of `b`.
fn time_of_day(b: &[u8]) -> Option<i64> {
    let two = |at: usize| match (b.get(at), b.get(at + 1)) {
        (Some(x), Some(y)) if x.is_ascii_digit() && y.is_ascii_digit() => {
            Some(i64::from(x - b'0') * 10 + i64::from(y - b'0'))
        }
        _ => None,
    };
    if b.get(2) != Some(&b':') || b.get(5) != Some(&b':') {
        return None;
    }
    let (hours, minutes, seconds) = (two(0)?, two(3)?, two(6)?);
    if hours > 23 || minutes > 59 || seconds > 60 {
        return None;
    }
    let mut ms = ((hours * 60 + minutes) * 60 + seconds) * 1000;
    if b.get(8) == Some(&b'.') {
        let mut scale = 100;
        for digit in b[9..].iter().take_while(|d| d.is_ascii_digit()).take(3) {
            ms += i64::from(digit - b'0') * scale;
            scale /= 10;
        }
    }
    Some(ms)
}

fn span_text(ms: i64) -> String {
    if ms < 1000 {
        format!("{ms}ms")
    } else {
        format!("{}s", ms as f64 / 1000.0)
    }
}
