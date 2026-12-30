//! `public` / `private` on top-level declarations, applied to one file's tokens.
//!
//! A private name is renamed throughout its own file to something that cannot be
//! typed, so no other file can refer to it. Everything else is public.

use crate::error::Error;
use crate::lexer::{Tok, Token};
use std::collections::HashSet;

/// Strip the modifiers. For an imported file (`id` is `Some`, unique per file) also
/// hide its private names; in the script being run nothing needs hiding.
pub fn apply_visibility(tokens: Vec<Tok>, id: Option<usize>) -> Result<Vec<Tok>, Error> {
    let mut private = HashSet::new();
    let mut out: Vec<Tok> = Vec::with_capacity(tokens.len());
    let mut depth = 0usize;
    let mut i = 0;
    while i < tokens.len() {
        let t = &tokens[i];
        // `public` and friends are ordinary names unless a declaration follows.
        let before_declaration = tokens.get(i + 1).is_some_and(|n| {
            matches!(n.tok, Token::Fn | Token::Let | Token::Struct | Token::Enum | Token::Macro)
        });
        match &t.tok {
            Token::LBrace => depth += 1,
            Token::RBrace => depth = depth.saturating_sub(1),
            Token::Ident(word) if depth == 0 && before_declaration => match word.as_str() {
                "public" => {
                    i += 1;
                    continue;
                }
                "private" => {
                    let Some(Token::Ident(name)) = tokens.get(i + 2).map(|n| &n.tok) else {
                        return Err(Error::parse(t.span, "'private' needs a named declaration"));
                    };
                    private.insert(name.clone());
                    i += 1;
                    continue;
                }
                "protected" => {
                    let msg = "Gloam has no inheritance, so 'protected' means nothing; use 'public' or 'private'";
                    return Err(Error::parse(t.span, msg));
                }
                _ => {}
            },
            _ => {}
        }
        out.push(t.clone());
        i += 1;
    }
    if let Some(id) = id {
        hide(&mut out, &private, id);
    }
    Ok(out)
}

fn hide(tokens: &mut [Tok], private: &HashSet<String>, id: usize) {
    // Inside a `struct` body, `name:` declares a field and must keep its name.
    let mut in_struct = false;
    let mut struct_depth = 0usize;
    for i in 0..tokens.len() {
        match tokens[i].tok {
            Token::Struct => in_struct = true,
            Token::LBrace if in_struct => struct_depth += 1,
            Token::RBrace if in_struct => {
                struct_depth = struct_depth.saturating_sub(1);
                in_struct = struct_depth > 0;
            }
            _ => {}
        }
        let Token::Ident(word) = &tokens[i].tok else { continue };
        if !private.contains(word) {
            continue;
        }
        let after_dot = i > 0 && tokens[i - 1].tok == Token::Dot;
        let next = tokens.get(i + 1).map(|t| &t.tok);
        // `x.name` reads a field; `x.name(..)` calls the function.
        if after_dot && next != Some(&Token::LParen) {
            continue;
        }
        if struct_depth == 1 && next == Some(&Token::Colon) {
            continue;
        }
        // The leading 0 keeps these apart from macro locals, which are `name@1`, ...
        let hidden = format!("{word}@0{id}");
        tokens[i].tok = Token::Ident(hidden);
    }
}
