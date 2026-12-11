//! Ground-truth JavaScript/TypeScript `.mjs` lexical/syntax scanner and held-out
//! evaluation comparing lifted facts against source programs.

use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use bun_aot_image::{AotImage, ImageSection, MappedExecutable, inspect_bytes};
use bun_aot_patterns::PatternEngine;
use bun_aot_symbols::ImageSymbols;
use rayon::prelude::*;
use serde::Serialize;

use crate::cfg::{SideTablePrefixCodes, build_function_cfg};
use crate::error::LiftError;
use crate::ir::{CallEdgeKind, LayoutCatalog, LiftedFunction, lift_function};

/// Ground-truth facts extracted directly from `.mjs` / `.ts` source files.
#[derive(Debug, Clone, Default, Serialize)]
pub struct EvalSourceFacts {
    /// Source file paths scanned.
    pub source_files: Vec<String>,
    /// Unique string literal constants.
    pub string_constants: Vec<String>,
    /// Unique numeric literal constants.
    pub number_constants: Vec<f64>,
    /// Unique call target names (`foo`, `method`, `Class`).
    pub call_targets: Vec<String>,
    /// Unique `(caller, callee)` call edges.
    pub call_edges: Vec<(String, String)>,
    /// Unique property names read.
    pub properties_read: Vec<String>,
    /// Unique property names written.
    pub properties_written: Vec<String>,
}

/// Precision/recall/count metrics for one evaluated category.
#[derive(Debug, Clone, Default, Serialize)]
pub struct CategoryMetrics {
    /// Ground-truth unique item count.
    pub ground_truth: usize,
    /// Lifted unique item count.
    pub predicted: usize,
    /// True positive matches.
    pub true_positives: usize,
    /// Recall percentage (`0.0..=100.0`).
    pub recall_pct: f64,
    /// Precision percentage (`0.0..=100.0`).
    pub precision_pct: f64,
}

/// Evaluation metrics for one compiled program against its `.mjs` sources.
#[derive(Debug, Clone, Serialize)]
pub struct ProgramEvalReport {
    /// Program name.
    pub program: String,
    /// Executable path.
    pub executable: String,
    /// Number of lifted functions in the executable.
    pub total_functions: usize,
    /// Number of non-builtin user/program functions evaluated.
    pub program_functions: usize,
    /// Total 4-byte instructions in the executable.
    pub total_instructions: u64,
    /// Instructions covered by `Proven` `MatchedOp` spans.
    pub proven_instructions: u64,
    /// Proven instruction coverage percentage (`0.0..=100.0`).
    pub proven_coverage_pct: f64,
    /// String constants metrics.
    pub strings: CategoryMetrics,
    /// Number constants metrics.
    pub numbers: CategoryMetrics,
    /// Combined string + number constants metrics.
    pub constants: CategoryMetrics,
    /// Call edges / targets metrics.
    pub call_edges: CategoryMetrics,
    /// Property names read metrics.
    pub properties_read: CategoryMetrics,
    /// Property names written metrics.
    pub properties_written: CategoryMetrics,
    /// Combined property names read + written metrics.
    pub properties: CategoryMetrics,
}

/// Aggregate evaluation report across held-out corpus programs.
#[derive(Debug, Clone, Serialize)]
pub struct AggregateEvalMetrics {
    /// Individual program evaluation reports.
    pub programs: Vec<ProgramEvalReport>,
    /// Total functions across all evaluated programs.
    pub total_functions: usize,
    /// Total instructions across all evaluated programs.
    pub total_instructions: u64,
    /// Total proven instructions across all evaluated programs.
    pub proven_instructions: u64,
    /// Aggregate proven instruction coverage percentage.
    pub proven_coverage_pct: f64,
    /// Aggregate string constants metrics.
    pub strings: CategoryMetrics,
    /// Aggregate number constants metrics.
    pub numbers: CategoryMetrics,
    /// Aggregate string + number constants metrics.
    pub constants: CategoryMetrics,
    /// Aggregate call graph edge metrics.
    pub call_edges: CategoryMetrics,
    /// Aggregate properties read metrics.
    pub properties_read: CategoryMetrics,
    /// Aggregate properties written metrics.
    pub properties_written: CategoryMetrics,
    /// Aggregate properties read + written metrics.
    pub properties: CategoryMetrics,
}

#[derive(Debug, Clone, PartialEq)]
enum TokKind {
    Ident(String),
    String(String),
    Number(f64),
    Punct(&'static str),
    LBrace,
    RBrace,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Dot,
    QuestionDot,
    Comma,
    Colon,
    Semicolon,
    Question,
    AssignOp,
    PlusPlus,
    OtherOp,
}

/// Scans a JS/TS `.mjs` file (or directory of `.mjs` files) into [`EvalSourceFacts`].
pub fn scan_js_source(path: &Path) -> Result<EvalSourceFacts, LiftError> {
    let files = collect_source_files(path)?;
    let mut facts = EvalSourceFacts::default();
    let mut str_set = BTreeSet::new();
    let mut num_set = BTreeSet::new();
    let mut target_set = BTreeSet::new();
    let mut edge_set = BTreeSet::new();
    let mut read_set = BTreeSet::new();
    let mut write_set = BTreeSet::new();

    for file in files {
        facts.source_files.push(file.display().to_string());
        let src = fs::read_to_string(&file)?;
        scan_single_source(
            &src,
            &mut str_set,
            &mut num_set,
            &mut target_set,
            &mut edge_set,
            &mut read_set,
            &mut write_set,
        );
    }

    facts.string_constants = str_set.into_iter().collect();
    facts.number_constants = num_set.into_iter().map(f64::from_bits).collect();
    facts.call_targets = target_set.into_iter().collect();
    facts.call_edges = edge_set.into_iter().collect();
    facts.properties_read = read_set.into_iter().collect();
    facts.properties_written = write_set.into_iter().collect();
    Ok(facts)
}

fn collect_source_files(path: &Path) -> Result<Vec<PathBuf>, LiftError> {
    if path.is_dir() {
        let mut out = Vec::new();
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| matches!(e, "mjs" | "js" | "ts"))
            {
                out.push(p);
            }
        }
        out.sort();
        if out.is_empty() {
            return Err(LiftError::InvalidEvalSource(format!(
                "no .mjs/.js/.ts files in {}",
                path.display()
            )));
        }
        return Ok(out);
    }
    if !path.is_file() {
        return Err(LiftError::InvalidEvalSource(format!(
            "source path does not exist: {}",
            path.display()
        )));
    }
    // Follow local relative `./*.mjs` imports from an entrypoint file when present.
    let mut queue = vec![path.to_path_buf()];
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    while let Some(cur) = queue.pop() {
        let Ok(canon) = fs::canonicalize(&cur) else {
            continue;
        };
        if !seen.insert(canon) {
            continue;
        }
        out.push(cur.clone());
        let Ok(src) = fs::read_to_string(&cur) else {
            continue;
        };
        let parent = cur.parent().unwrap_or_else(|| Path::new("."));
        for line in src.lines() {
            let t = line.trim();
            if (t.starts_with("import ") || t.starts_with("export "))
                && let Some((_, rest)) = t.split_once(" from ")
            {
                let spec = rest
                    .trim()
                    .trim_end_matches(';')
                    .trim_matches(&['"', '\''][..]);
                if spec.starts_with("./") || spec.starts_with("../") {
                    let next = parent.join(spec);
                    if next.is_file() {
                        queue.push(next);
                    }
                }
            }
        }
    }
    out.sort();
    Ok(out)
}

fn scan_single_source(
    src: &str,
    str_set: &mut BTreeSet<String>,
    num_set: &mut BTreeSet<u64>,
    target_set: &mut BTreeSet<String>,
    edge_set: &mut BTreeSet<(String, String)>,
    read_set: &mut BTreeSet<String>,
    write_set: &mut BTreeSet<String>,
) {
    let tokens = lex_js(src, str_set, num_set);
    let mut scopes: Vec<(usize, String)> = Vec::new();
    let mut brace_depth = 0usize;
    let mut ternary_depth = 0usize;
    let mut pending_fn_name: Option<String> = None;
    let mut pending_class: Option<String> = None;
    let mut class_depth: Option<usize> = None;
    let mut in_import_or_export_from = false;

    let mut i = 0usize;
    while i < tokens.len() {
        let tok = &tokens[i];
        match tok {
            TokKind::Semicolon => {
                in_import_or_export_from = false;
                pending_fn_name = None;
            }
            TokKind::Question => {
                ternary_depth += 1;
            }
            TokKind::Colon => {
                if ternary_depth > 0 {
                    ternary_depth -= 1;
                } else if i > 0 {
                    // Object literal key `{ key: val }` or `{ "key": val }` (excluding `case X:` / `default:`).
                    let is_case_or_default = matches!(
                        tokens.get(i.saturating_sub(2)),
                        Some(TokKind::Ident(kw)) if kw == "case"
                    ) || matches!(&tokens[i - 1], TokKind::Ident(kw) if kw == "default");
                    if !is_case_or_default {
                        match &tokens[i - 1] {
                            TokKind::Ident(key) if !is_js_keyword(key) => {
                                write_set.insert(key.clone());
                            }
                            TokKind::String(key) => {
                                write_set.insert(key.clone());
                            }
                            _ => {}
                        }
                    }
                }
            }
            TokKind::LBrace => {
                brace_depth += 1;
                if let Some(name) = pending_fn_name.take() {
                    scopes.push((brace_depth, name));
                }
            }
            TokKind::RBrace => {
                while scopes.last().is_some_and(|(d, _)| *d == brace_depth) {
                    scopes.pop();
                }
                if class_depth == Some(brace_depth) {
                    class_depth = None;
                    pending_class = None;
                }
                brace_depth = brace_depth.saturating_sub(1);
            }
            TokKind::String(s) => {
                if !in_import_or_export_from {
                    str_set.insert(s.clone());
                }
            }
            TokKind::Number(n) => {
                let is_neg = i > 0
                    && matches!(tokens[i - 1], TokKind::Punct("-"))
                    && i.checked_sub(2).is_none_or(|p| {
                        !matches!(
                            tokens[p],
                            TokKind::Ident(_)
                                | TokKind::Number(_)
                                | TokKind::RParen
                                | TokKind::RBracket
                        )
                    });
                let val = if is_neg { -*n } else { *n };
                let norm = if val == 0.0 { 0.0 } else { val };
                num_set.insert(norm.to_bits());
            }
            TokKind::Ident(ident) => {
                if ident == "import" {
                    in_import_or_export_from = true;
                } else if ident == "class" {
                    if let Some(TokKind::Ident(cname)) = tokens.get(i + 1) {
                        pending_class = Some(cname.clone());
                        class_depth = Some(brace_depth + 1);
                    }
                } else if ident == "function" {
                    let mut name_pos = i + 1;
                    if matches!(tokens.get(name_pos), Some(TokKind::OtherOp)) {
                        name_pos += 1; // `function*`
                    }
                    if let Some(TokKind::Ident(fname)) = tokens.get(name_pos)
                        && !is_js_keyword(fname)
                    {
                        pending_fn_name = Some(fname.clone());
                    }
                } else if !is_js_keyword(ident) {
                    let prev = i.checked_sub(1).and_then(|p| tokens.get(p));
                    let next = tokens.get(i + 1);

                    // Class/object method definition: `foo(...) {` or `constructor(...) {`.
                    if matches!(next, Some(TokKind::LParen))
                        && !matches!(prev, Some(TokKind::Dot | TokKind::QuestionDot))
                    {
                        if let Some(close_p) = find_matching_paren(&tokens, i + 1)
                            && matches!(tokens.get(close_p + 1), Some(TokKind::LBrace))
                            && !matches!(prev, Some(TokKind::Ident(kw)) if kw == "new")
                        {
                            let fn_name = if ident == "constructor" {
                                pending_class
                                    .as_deref()
                                    .unwrap_or("constructor")
                                    .to_string()
                            } else {
                                ident.clone()
                            };
                            pending_fn_name = Some(fn_name);
                        } else {
                            // Function or constructor call `ident(...)` / `new Ident(...)`.
                            let caller = current_scope_name(&scopes);
                            target_set.insert(ident.clone());
                            edge_set.insert((caller, ident.clone()));
                        }
                    }
                }
            }
            TokKind::Dot | TokKind::QuestionDot => {
                if let Some(TokKind::Ident(prop)) = tokens.get(i + 1) {
                    let next2 = tokens.get(i + 2);
                    let prev_is_inc = i > 0 && matches!(tokens[i - 1], TokKind::PlusPlus);
                    let is_write = prev_is_inc
                        || matches!(next2, Some(TokKind::AssignOp | TokKind::PlusPlus))
                        || is_delete_prefix(&tokens, i);
                    if is_write {
                        write_set.insert(prop.clone());
                    } else {
                        read_set.insert(prop.clone());
                    }
                    if matches!(next2, Some(TokKind::LParen)) {
                        let caller = current_scope_name(&scopes);
                        target_set.insert(prop.clone());
                        edge_set.insert((caller, prop.clone()));
                    }
                }
            }
            TokKind::LBracket => {
                if let Some(TokKind::String(prop)) = tokens.get(i + 1)
                    && matches!(tokens.get(i + 2), Some(TokKind::RBracket))
                {
                    let next3 = tokens.get(i + 3);
                    let is_write = matches!(next3, Some(TokKind::AssignOp | TokKind::PlusPlus))
                        || is_delete_prefix(&tokens, i);
                    if is_write {
                        write_set.insert(prop.clone());
                    } else {
                        read_set.insert(prop.clone());
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
}

fn current_scope_name(scopes: &[(usize, String)]) -> String {
    scopes
        .last()
        .map(|(_, s)| s.clone())
        .unwrap_or_else(|| "<module>".to_string())
}

fn find_matching_paren(tokens: &[TokKind], lparen_idx: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, tok) in tokens.iter().enumerate().skip(lparen_idx) {
        match tok {
            TokKind::LParen => depth += 1,
            TokKind::RParen => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(idx);
                }
            }
            _ => {}
        }
    }
    None
}

fn is_delete_prefix(tokens: &[TokKind], member_idx: usize) -> bool {
    let mut j = member_idx;
    while j > 0 {
        j -= 1;
        match &tokens[j] {
            TokKind::Ident(s) if s == "delete" => return true,
            TokKind::Ident(_)
            | TokKind::Dot
            | TokKind::QuestionDot
            | TokKind::LBracket
            | TokKind::RBracket
            | TokKind::String(_) => continue,
            _ => break,
        }
    }
    false
}

fn lex_js(
    src: &str,
    tmpl_strings: &mut BTreeSet<String>,
    tmpl_nums: &mut BTreeSet<u64>,
) -> Vec<TokKind> {
    let bytes = src.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment.
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment.
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        // Regex literal heuristic.
        if b == b'/' && is_regex_allowed(tokens.last()) {
            i += 1;
            let mut in_class = false;
            while i < bytes.len() {
                let c = bytes[i];
                if c == b'\\' {
                    i = (i + 2).min(bytes.len());
                    continue;
                }
                if c == b'[' {
                    in_class = true;
                } else if c == b']' {
                    in_class = false;
                } else if c == b'/' && !in_class {
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                    break;
                } else if c == b'\n' {
                    break;
                }
                i += 1;
            }
            tokens.push(TokKind::OtherOp);
            continue;
        }
        // String literal `'...'` or `"..."`.
        if b == b'\'' || b == b'"' {
            let (s, next_i) = scan_quoted_string(src, i);
            tokens.push(TokKind::String(s));
            i = next_i;
            continue;
        }
        // Template literal `` `...` ``.
        if b == b'`' {
            let next_i = scan_template_literal(src, i, tmpl_strings, tmpl_nums, &mut tokens);
            i = next_i;
            continue;
        }
        // Numeric literal.
        if b.is_ascii_digit() || (b == b'.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            let (num_opt, next_i) = scan_number_literal(src, i);
            if let Some(n) = num_opt {
                tokens.push(TokKind::Number(n));
            }
            i = next_i;
            continue;
        }
        // Identifier or `#private`.
        if b.is_ascii_alphabetic() || b == b'_' || b == b'$' || b == b'#' {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$')
            {
                i += 1;
            }
            tokens.push(TokKind::Ident(src[start..i].to_string()));
            continue;
        }
        // Punctuation & operators.
        match b {
            b'{' => {
                tokens.push(TokKind::LBrace);
                i += 1;
            }
            b'}' => {
                tokens.push(TokKind::RBrace);
                i += 1;
            }
            b'(' => {
                tokens.push(TokKind::LParen);
                i += 1;
            }
            b')' => {
                tokens.push(TokKind::RParen);
                i += 1;
            }
            b'[' => {
                tokens.push(TokKind::LBracket);
                i += 1;
            }
            b']' => {
                tokens.push(TokKind::RBracket);
                i += 1;
            }
            b',' => {
                tokens.push(TokKind::Comma);
                i += 1;
            }
            b':' => {
                tokens.push(TokKind::Colon);
                i += 1;
            }
            b';' => {
                tokens.push(TokKind::Semicolon);
                i += 1;
            }
            b'.' => {
                if bytes.get(i..i + 3) == Some(b"...") {
                    tokens.push(TokKind::OtherOp);
                    i += 3;
                } else {
                    tokens.push(TokKind::Dot);
                    i += 1;
                }
            }
            b'?' => {
                if bytes.get(i + 1) == Some(&b'.') {
                    tokens.push(TokKind::QuestionDot);
                    i += 2;
                } else if bytes.get(i..i + 3) == Some(b"??=") {
                    tokens.push(TokKind::AssignOp);
                    i += 3;
                } else if bytes.get(i + 1) == Some(&b'?') {
                    tokens.push(TokKind::OtherOp);
                    i += 2;
                } else {
                    tokens.push(TokKind::Question);
                    i += 1;
                }
            }
            b'+' | b'-' => {
                if bytes.get(i + 1) == Some(&b) {
                    tokens.push(TokKind::PlusPlus);
                    i += 2;
                } else if bytes.get(i + 1) == Some(&b'=') {
                    tokens.push(TokKind::AssignOp);
                    i += 2;
                } else if b == b'-' {
                    tokens.push(TokKind::Punct("-"));
                    i += 1;
                } else {
                    tokens.push(TokKind::OtherOp);
                    i += 1;
                }
            }
            b'=' => {
                if bytes.get(i + 1) == Some(&b'=') || bytes.get(i + 1) == Some(&b'>') {
                    let step = if bytes.get(i + 2) == Some(&b'=') {
                        3
                    } else {
                        2
                    };
                    tokens.push(TokKind::OtherOp);
                    i += step;
                } else {
                    tokens.push(TokKind::AssignOp);
                    i += 1;
                }
            }
            b'*' | b'/' | b'%' | b'&' | b'|' | b'^' | b'<' | b'>' => {
                if bytes.get(i..i + 4) == Some(b">>>=") {
                    tokens.push(TokKind::AssignOp);
                    i += 4;
                } else if bytes.get(i..i + 3) == Some(b"**=")
                    || bytes.get(i..i + 3) == Some(b"<<=")
                    || bytes.get(i..i + 3) == Some(b">>=")
                    || bytes.get(i..i + 3) == Some(b"&&=")
                    || bytes.get(i..i + 3) == Some(b"||=")
                {
                    tokens.push(TokKind::AssignOp);
                    i += 3;
                } else if bytes.get(i + 1) == Some(&b'=') && !matches!(b, b'<' | b'>') {
                    tokens.push(TokKind::AssignOp);
                    i += 2;
                } else {
                    tokens.push(TokKind::OtherOp);
                    i += 1;
                }
            }
            _ => {
                tokens.push(TokKind::OtherOp);
                i += 1;
            }
        }
    }
    tokens
}

fn is_regex_allowed(prev: Option<&TokKind>) -> bool {
    match prev {
        None => true,
        Some(
            TokKind::LParen
            | TokKind::LBracket
            | TokKind::LBrace
            | TokKind::Comma
            | TokKind::Colon
            | TokKind::Semicolon
            | TokKind::Question
            | TokKind::AssignOp
            | TokKind::Punct(_)
            | TokKind::OtherOp,
        ) => true,
        Some(TokKind::Ident(s)) => matches!(
            s.as_str(),
            "return" | "throw" | "case" | "typeof" | "void" | "delete" | "await" | "yield" | "in"
        ),
        _ => false,
    }
}

fn scan_quoted_string(src: &str, quote_idx: usize) -> (String, usize) {
    let bytes = src.as_bytes();
    let quote = bytes[quote_idx];
    let mut i = quote_idx + 1;
    let mut out = String::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b == quote {
            return (out, i + 1);
        }
        if b == b'\\' && i + 1 < bytes.len() {
            let (ch, next_i) = decode_escape(src, i + 1);
            out.push(ch);
            i = next_i;
            continue;
        }
        if let Some(ch) = src[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    (out, bytes.len())
}

fn scan_template_literal(
    src: &str,
    tick_idx: usize,
    tmpl_strings: &mut BTreeSet<String>,
    tmpl_nums: &mut BTreeSet<u64>,
    tokens: &mut Vec<TokKind>,
) -> usize {
    let bytes = src.as_bytes();
    let mut i = tick_idx + 1;
    let mut chunk = String::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'`' {
            if !chunk.is_empty() {
                tmpl_strings.insert(chunk);
            }
            tokens.push(TokKind::String(String::new()));
            return i + 1;
        }
        if b == b'$' && bytes.get(i + 1) == Some(&b'{') {
            if !chunk.is_empty() {
                tmpl_strings.insert(std::mem::take(&mut chunk));
            }
            i += 2;
            let expr_start = i;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                match bytes[i] {
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    b'\'' | b'"' => {
                        let (_, next_i) = scan_quoted_string(src, i);
                        i = next_i;
                        continue;
                    }
                    _ => {}
                }
                i += 1;
            }
            let inner = &src[expr_start..i.min(bytes.len())];
            let inner_toks = lex_js(inner, tmpl_strings, tmpl_nums);
            for t in inner_toks {
                if let TokKind::String(ref s) = t
                    && !s.is_empty()
                {
                    tmpl_strings.insert(s.clone());
                } else if let TokKind::Number(n) = t {
                    tmpl_nums.insert(if n == 0.0 { 0.0 } else { n }.to_bits());
                }
                tokens.push(t);
            }
            if i < bytes.len() && bytes[i] == b'}' {
                i += 1;
            }
            continue;
        }
        if b == b'\\' && i + 1 < bytes.len() {
            let (ch, next_i) = decode_escape(src, i + 1);
            chunk.push(ch);
            i = next_i;
            continue;
        }
        if let Some(ch) = src[i..].chars().next() {
            chunk.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    bytes.len()
}

fn decode_escape(src: &str, idx: usize) -> (char, usize) {
    let bytes = src.as_bytes();
    let esc = bytes[idx];
    match esc {
        b'n' => ('\n', idx + 1),
        b'r' => ('\r', idx + 1),
        b't' => ('\t', idx + 1),
        b'\\' => ('\\', idx + 1),
        b'\'' => ('\'', idx + 1),
        b'"' => ('"', idx + 1),
        b'`' => ('`', idx + 1),
        b'0' => ('\0', idx + 1),
        b'x' if idx + 3 <= bytes.len() => {
            if let Ok(v) = u32::from_str_radix(&src[idx + 1..idx + 3], 16)
                && let Some(c) = char::from_u32(v)
            {
                return (c, idx + 3);
            }
            ('x', idx + 1)
        }
        b'u' if bytes.get(idx + 1) == Some(&b'{') => {
            if let Some(end) = src[idx + 2..].find('}')
                && let Ok(v) = u32::from_str_radix(&src[idx + 2..idx + 2 + end], 16)
                && let Some(c) = char::from_u32(v)
            {
                return (c, idx + 3 + end);
            }
            ('u', idx + 1)
        }
        b'u' if idx + 5 <= bytes.len() => {
            if let Ok(v) = u32::from_str_radix(&src[idx + 1..idx + 5], 16)
                && let Some(c) = char::from_u32(v)
            {
                return (c, idx + 5);
            }
            ('u', idx + 1)
        }
        _ => (esc as char, idx + 1),
    }
}

fn scan_number_literal(src: &str, start: usize) -> (Option<f64>, usize) {
    let bytes = src.as_bytes();
    let mut i = start;
    if bytes[i] == b'0'
        && matches!(
            bytes.get(i + 1),
            Some(b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
        )
    {
        let radix = match bytes[i + 1] {
            b'x' | b'X' => 16,
            b'b' | b'B' => 2,
            _ => 8,
        };
        i += 2;
        let digits_start = i;
        while i < bytes.len() && (bytes[i] == b'_' || (bytes[i] as char).is_digit(radix)) {
            i += 1;
        }
        let cleaned: String = src[digits_start..i].chars().filter(|&c| c != '_').collect();
        if bytes.get(i) == Some(&b'n') {
            i += 1;
        }
        let val = u64::from_str_radix(&cleaned, radix).ok().map(|v| v as f64);
        return (val, i);
    }

    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
        i += 1;
    }
    if bytes.get(i) == Some(&b'.') && bytes.get(i + 1).is_some_and(u8::is_ascii_digit) {
        i += 1;
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            i += 1;
        }
    }
    if matches!(bytes.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(bytes.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            i += 1;
        }
    }
    let cleaned: String = src[start..i].chars().filter(|&c| c != '_').collect();
    if bytes.get(i) == Some(&b'n') {
        i += 1;
    }
    let val = cleaned.parse::<f64>().ok().filter(|v| v.is_finite());
    (val, i)
}

fn is_js_keyword(s: &str) -> bool {
    matches!(
        s,
        "if" | "else"
            | "for"
            | "while"
            | "do"
            | "switch"
            | "case"
            | "default"
            | "break"
            | "continue"
            | "return"
            | "throw"
            | "try"
            | "catch"
            | "finally"
            | "function"
            | "async"
            | "await"
            | "yield"
            | "class"
            | "extends"
            | "super"
            | "this"
            | "new"
            | "typeof"
            | "instanceof"
            | "in"
            | "of"
            | "delete"
            | "void"
            | "const"
            | "let"
            | "var"
            | "import"
            | "export"
            | "from"
            | "as"
            | "true"
            | "false"
            | "null"
            | "undefined"
    )
}

/// Evaluates a compiled executable against its `.mjs` ground-truth source path.
pub fn eval_executable_against_source(
    program_name: &str,
    exe: &Path,
    source_path: &Path,
) -> Result<ProgramEvalReport, LiftError> {
    let gt = scan_js_source(source_path)?;
    let mapped = MappedExecutable::open(exe)?;
    let label = exe.display().to_string();
    let inspect = inspect_bytes(&label, mapped.bytes())?;
    if inspect.images.is_empty() {
        return Err(LiftError::NoImages(label));
    }
    let rt_desc = inspect.runtime_description.as_ref();

    let mut all_lifted: Vec<LiftedFunction> = Vec::new();
    for img_rep in &inspect.images {
        let start = img_rep.file_offset as usize;
        let end = start + img_rep.size as usize;
        let image = AotImage::parse(&mapped.bytes()[start..end])?;
        let symbols = ImageSymbols::load(&image, rt_desc)?;
        let engine = PatternEngine::new(&image, &symbols);
        let calls = symbols.call_resolver();
        let codes = SideTablePrefixCodes::parse(image.section_bytes(ImageSection::SideTables));
        let layouts = LayoutCatalog::new(&image);

        let lifted: Vec<LiftedFunction> = symbols
            .catalog()
            .functions
            .par_iter()
            .filter_map(|func| {
                let match_rep = engine.match_function_index(func.index).ok()?;
                let cfg = build_function_cfg(&image, func, &match_rep, codes.as_ref()).ok()?;
                Some(lift_function(
                    func,
                    &cfg,
                    &match_rep,
                    &calls,
                    symbols.constants(),
                    symbols.text(),
                    layouts,
                ))
            })
            .collect();
        all_lifted.extend(lifted);
    }

    let mut total_instructions = 0u64;
    let mut proven_instructions = 0u64;
    let mut program_functions = 0usize;

    let mut pred_strings = BTreeSet::new();
    let mut pred_numbers = BTreeSet::new();
    let mut pred_targets = BTreeSet::new();
    let mut pred_props_read = BTreeSet::new();
    let mut pred_props_written = BTreeSet::new();

    // Filter out Bun's compiled-in runtime module functions (`FunctionKindData::isInRuntimeModule`),
    // while keeping total_functions and proven_coverage_pct across the entire binary.
    let has_user_program_funcs = all_lifted.iter().any(|lf| !lf.facts.is_runtime_module);

    for lf in &all_lifted {
        total_instructions += lf.facts.total_instructions;
        proven_instructions += lf.facts.proven_instructions;

        if has_user_program_funcs && lf.facts.is_runtime_module {
            continue;
        }
        program_functions += 1;

        for s in &lf.facts.string_constants {
            pred_strings.insert(s.clone());
        }
        for &n in &lf.facts.number_constants {
            let norm = if n == 0.0 { 0.0 } else { n };
            pred_numbers.insert(norm.to_bits());
        }
        for edge in &lf.facts.call_edges {
            if matches!(
                edge.kind,
                CallEdgeKind::Direct
                    | CallEdgeKind::Tail
                    | CallEdgeKind::Construct
                    | CallEdgeKind::Builtin
            ) {
                pred_targets.insert(normalize_call_target(&edge.target_name));
            }
        }
        for p in &lf.facts.properties_read {
            pred_props_read.insert(p.clone());
        }
        for p in &lf.facts.properties_written {
            pred_props_written.insert(p.clone());
        }
    }

    let gt_strings: BTreeSet<String> = gt.string_constants.iter().cloned().collect();
    let gt_numbers: BTreeSet<u64> = gt.number_constants.iter().map(|&n| n.to_bits()).collect();
    let gt_targets: BTreeSet<String> = gt.call_targets.iter().cloned().collect();
    let gt_props_read: BTreeSet<String> = gt.properties_read.iter().cloned().collect();
    let gt_props_written: BTreeSet<String> = gt.properties_written.iter().cloned().collect();

    let strings = score_str_sets(&gt_strings, &pred_strings);
    let numbers = score_num_sets(&gt_numbers, &pred_numbers);
    let constants = combine_metrics(&strings, &numbers);
    let call_edges = score_call_targets(&gt_targets, &pred_targets);
    let properties_read = score_str_sets(&gt_props_read, &pred_props_read);
    let properties_written = score_str_sets(&gt_props_written, &pred_props_written);
    let properties = combine_metrics(&properties_read, &properties_written);

    let proven_coverage_pct = if total_instructions == 0 {
        0.0
    } else {
        (proven_instructions as f64) * 100.0 / (total_instructions as f64)
    };

    Ok(ProgramEvalReport {
        program: program_name.to_string(),
        executable: label,
        total_functions: all_lifted.len(),
        program_functions,
        total_instructions,
        proven_instructions,
        proven_coverage_pct,
        strings,
        numbers,
        constants,
        call_edges,
        properties_read,
        properties_written,
        properties,
    })
}

/// Evaluates all compiled programs in `corpus/held_out/*`.
pub fn eval_held_out_corpus(repo_root: &Path) -> Result<AggregateEvalMetrics, LiftError> {
    let mut pairs: Vec<(String, PathBuf, PathBuf)> = Vec::new();
    let held_out_src_dir = repo_root.join("corpus/held_out");
    if held_out_src_dir.is_dir() {
        let mut entries: Vec<PathBuf> = fs::read_dir(&held_out_src_dir)?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("mjs"))
            .collect();
        entries.sort();
        for src in entries {
            let stem = src
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown");
            let exe = repo_root
                .join("out/corpus/held_out")
                .join(stem)
                .join(format!("{stem}-aot"));
            if exe.is_file() {
                pairs.push((format!("held_out/{stem}"), exe, src));
            }
        }
    }

    let mut programs = Vec::with_capacity(pairs.len());
    for (name, exe, src) in pairs {
        programs.push(eval_executable_against_source(&name, &exe, &src)?);
    }

    Ok(aggregate_program_reports(programs))
}

fn normalize_call_target(raw: &str) -> String {
    let stripped = raw
        .strip_prefix("get ")
        .or_else(|| raw.strip_prefix("set "))
        .unwrap_or(raw);
    stripped.to_string()
}

fn score_str_sets(gt: &BTreeSet<String>, pred: &BTreeSet<String>) -> CategoryMetrics {
    let tp = gt.iter().filter(|g| pred.contains(*g)).count();
    make_metrics(gt.len(), pred.len(), tp)
}

fn score_num_sets(gt: &BTreeSet<u64>, pred: &BTreeSet<u64>) -> CategoryMetrics {
    let tp = gt.iter().filter(|g| pred.contains(*g)).count();
    make_metrics(gt.len(), pred.len(), tp)
}

fn score_call_targets(gt: &BTreeSet<String>, pred: &BTreeSet<String>) -> CategoryMetrics {
    let pred_lower: Vec<String> = pred.iter().map(|p| p.to_ascii_lowercase()).collect();
    let tp = gt
        .iter()
        .filter(|g| {
            let gl = g.to_ascii_lowercase();
            pred.contains(*g)
                || pred_lower
                    .iter()
                    .any(|pl| pl == &gl || pl.ends_with(&format!(".{gl}")) || pl.contains(&gl))
        })
        .count();
    make_metrics(gt.len(), pred.len(), tp.min(pred.len()))
}

fn make_metrics(gt: usize, pred: usize, tp: usize) -> CategoryMetrics {
    CategoryMetrics {
        ground_truth: gt,
        predicted: pred,
        true_positives: tp,
        recall_pct: pct(tp, gt),
        precision_pct: pct(tp, pred),
    }
}

fn combine_metrics(a: &CategoryMetrics, b: &CategoryMetrics) -> CategoryMetrics {
    let gt = a.ground_truth + b.ground_truth;
    let pred = a.predicted + b.predicted;
    let tp = a.true_positives + b.true_positives;
    make_metrics(gt, pred, tp)
}

fn aggregate_program_reports(programs: Vec<ProgramEvalReport>) -> AggregateEvalMetrics {
    let mut total_functions = 0usize;
    let mut total_instructions = 0u64;
    let mut proven_instructions = 0u64;
    let mut strings = CategoryMetrics::default();
    let mut numbers = CategoryMetrics::default();
    let mut call_edges = CategoryMetrics::default();
    let mut properties_read = CategoryMetrics::default();
    let mut properties_written = CategoryMetrics::default();

    for p in &programs {
        total_functions += p.total_functions;
        total_instructions += p.total_instructions;
        proven_instructions += p.proven_instructions;
        strings = combine_metrics(&strings, &p.strings);
        numbers = combine_metrics(&numbers, &p.numbers);
        call_edges = combine_metrics(&call_edges, &p.call_edges);
        properties_read = combine_metrics(&properties_read, &p.properties_read);
        properties_written = combine_metrics(&properties_written, &p.properties_written);
    }

    let constants = combine_metrics(&strings, &numbers);
    let properties = combine_metrics(&properties_read, &properties_written);
    let proven_coverage_pct = if total_instructions == 0 {
        0.0
    } else {
        (proven_instructions as f64) * 100.0 / (total_instructions as f64)
    };

    AggregateEvalMetrics {
        programs,
        total_functions,
        total_instructions,
        proven_instructions,
        proven_coverage_pct,
        strings,
        numbers,
        constants,
        call_edges,
        properties_read,
        properties_written,
        properties,
    }
}

fn pct(num: usize, den: usize) -> f64 {
    if den == 0 {
        0.0
    } else {
        (num as f64) * 100.0 / (den as f64)
    }
}
