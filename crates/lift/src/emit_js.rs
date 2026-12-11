//! Pseudo-JavaScript printer with provenance annotations and verbatim `asm { ... }` blocks.

use std::fmt::Write as _;
use std::io::{self, Write};

use crate::ir::{IrExpr, IrStmt, LiftedFunction, ProvenMeta};

/// Formats one [`LiftedFunction`] into a pseudo-JavaScript string.
pub fn format_function_pseudo_js(func: &LiftedFunction) -> String {
    let mut buf = Vec::with_capacity(1024);
    let _ = write_function_pseudo_js(&mut buf, func);
    String::from_utf8(buf).unwrap_or_default()
}

/// Streams one [`LiftedFunction`] as pseudo-JavaScript into `out`.
pub fn write_function_pseudo_js(out: &mut dyn Write, func: &LiftedFunction) -> io::Result<()> {
    let f = &func.facts;
    let pct = if f.total_instructions == 0 {
        0.0
    } else {
        (f.proven_instructions as f64) * 100.0 / (f.total_instructions as f64)
    };
    let module_label = func
        .module_path
        .as_deref()
        .map(|p| format!(" (module[{}]: {p})", func.module_id.unwrap_or(0)))
        .unwrap_or_default();

    writeln!(
        out,
        "// ============================================================================"
    )?;
    writeln!(
        out,
        "// Function [{}] {}{}",
        func.function_index, func.function_name, module_label
    )?;
    writeln!(
        out,
        "// root={} src={} range={:#x}..{:#x} frame={}B",
        func.root_function,
        func.source_function,
        func.code_start,
        func.code_end,
        func.frame_size_bytes
    )?;
    writeln!(
        out,
        "// provenance: {}/{} instructions proven ({pct:.1}%), {} unrecognized, {} inferred",
        f.proven_instructions,
        f.total_instructions,
        f.unrecognized_instructions,
        f.inferred_constructs
    )?;
    writeln!(
        out,
        "// ============================================================================"
    )?;

    let prefix = match (func.is_async, func.is_generator) {
        (true, true) => "async function*",
        (true, false) => "async function",
        (false, true) => "function*",
        (false, false) => "function",
    };
    let fn_ident = sanitize_fn_name(&func.function_name);
    writeln!(out, "{prefix} {fn_ident}({}) {{", func.params.join(", "))?;

    for stmt in &func.body {
        write_stmt(out, stmt, 1)?;
    }

    writeln!(out, "}}")?;
    writeln!(out)?;
    Ok(())
}

fn write_stmt(out: &mut dyn Write, stmt: &IrStmt, indent: usize) -> io::Result<()> {
    let pad = "  ".repeat(indent);
    match stmt {
        IrStmt::Let {
            name,
            value,
            provenance,
        } => {
            let expr_s = format_expr(value);
            let prov = format_proven(provenance);
            writeln!(out, "{pad}const {name} = {expr_s}; {prov}")
        }
        IrStmt::PropStore {
            target,
            key,
            value,
            provenance,
        } => {
            let t_s = format_expr(target);
            let v_s = format_expr(value);
            let prov = format_proven(provenance);
            if is_js_ident(key) {
                writeln!(out, "{pad}{t_s}.{key} = {v_s}; {prov}")
            } else {
                let k_esc = format_js_string(key);
                writeln!(out, "{pad}{t_s}[{k_esc}] = {v_s}; {prov}")
            }
        }
        IrStmt::ElemStore {
            target,
            index,
            value,
            provenance,
        } => {
            let t_s = format_expr(target);
            let i_s = format_expr(index);
            let v_s = format_expr(value);
            let prov = format_proven(provenance);
            writeln!(out, "{pad}{t_s}[{i_s}] = {v_s}; {prov}")
        }
        IrStmt::GlobalStore {
            slot,
            value,
            provenance,
        } => {
            let v_s = format_expr(value);
            let prov = format_proven(provenance);
            writeln!(out, "{pad}globalThis[{slot:?}] = {v_s}; {prov}")
        }
        IrStmt::CaptureStore {
            slot,
            value,
            provenance,
        } => {
            let v_s = format_expr(value);
            let prov = format_proven(provenance);
            writeln!(out, "{pad}/* capture {slot} */ {slot} = {v_s}; {prov}")
        }
        IrStmt::Expr { expr, provenance } => {
            let e_s = format_expr(expr);
            let prov = format_proven(provenance);
            writeln!(out, "{pad}{e_s}; {prov}")
        }
        IrStmt::If {
            cond,
            then_body,
            else_body,
            ..
        } => {
            let c_s = format_expr(cond);
            writeln!(out, "{pad}if ({c_s}) {{ /* [inferred: if] */")?;
            for s in then_body {
                write_stmt(out, s, indent + 1)?;
            }
            if !else_body.is_empty() {
                writeln!(out, "{pad}}} else {{ /* [inferred: else] */")?;
                for s in else_body {
                    write_stmt(out, s, indent + 1)?;
                }
            }
            writeln!(out, "{pad}}}")
        }
        IrStmt::While { cond, body, .. } => {
            let c_s = format_expr(cond);
            writeln!(out, "{pad}while ({c_s}) {{ /* [inferred: while] */")?;
            for s in body {
                write_stmt(out, s, indent + 1)?;
            }
            writeln!(out, "{pad}}}")
        }
        IrStmt::Return { value, provenance } => {
            let prov = format_proven(provenance);
            match value {
                Some(v) => writeln!(out, "{pad}return {}; {prov}", format_expr(v)),
                None => writeln!(out, "{pad}return; {prov}"),
            }
        }
        IrStmt::Throw { value, provenance } => {
            let prov = format_proven(provenance);
            match value {
                Some(v) => writeln!(out, "{pad}throw {}; {prov}", format_expr(v)),
                None => writeln!(out, "{pad}throw new Error(\"aot_throw\"); {prov}"),
            }
        }
        IrStmt::Await {
            dst,
            promise,
            provenance,
        } => {
            let p_s = format_expr(promise);
            let prov = format_proven(provenance);
            match dst {
                Some(name) => writeln!(out, "{pad}const {name} = await {p_s}; {prov}"),
                None => writeln!(out, "{pad}await {p_s}; {prov}"),
            }
        }
        IrStmt::Yield {
            dst,
            value,
            provenance,
        } => {
            let prov = format_proven(provenance);
            let rhs = match value {
                Some(v) => format!("yield {}", format_expr(v)),
                None => "yield".to_string(),
            };
            match dst {
                Some(name) => writeln!(out, "{pad}const {name} = {rhs}; {prov}"),
                None => writeln!(out, "{pad}{rhs}; {prov}"),
            }
        }
        IrStmt::UnrecognizedAsm {
            start_off,
            end_off,
            lines,
        } => {
            writeln!(
                out,
                "{pad}/* [unrecognized asm +{start_off:#06x}..+{end_off:#06x}] */"
            )?;
            writeln!(out, "{pad}asm {{")?;
            for line in lines {
                writeln!(out, "{pad}  {line}")?;
            }
            writeln!(out, "{pad}}}")
        }
    }
}

fn format_proven(p: &ProvenMeta) -> String {
    format!(
        "/* [proven: {} @ {} +{:#06x}..+{:#06x}] */",
        p.kind.name(),
        p.emitter_ref,
        p.start_off,
        p.end_off
    )
}

fn format_expr(expr: &IrExpr) -> String {
    match expr {
        IrExpr::Ident(s) => s.clone(),
        IrExpr::StringLit(s) => format_js_string(s),
        IrExpr::NumberLit(n) => {
            if n.fract() == 0.0 && n.abs() < (i64::MAX as f64) {
                format!("{}", *n as i64)
            } else {
                format!("{n}")
            }
        }
        IrExpr::BoolLit(b) => b.to_string(),
        IrExpr::Null => "null".to_string(),
        IrExpr::Undefined => "undefined".to_string(),
        IrExpr::Builtin(name) => format!("__builtin({name})"),
        IrExpr::Global(slot) => format!("globalThis[{}]", format_js_string(slot)),
        IrExpr::Capture(slot) => format!("__capture({slot})"),
        IrExpr::PropGet { obj, key } => {
            let o = format_expr(obj);
            if is_js_ident(key) {
                format!("{o}.{key}")
            } else {
                format!("{o}[{}]", format_js_string(key))
            }
        }
        IrExpr::ElemGet { obj, index } => {
            format!("{}[{}]", format_expr(obj), format_expr(index))
        }
        IrExpr::PropHas { obj, key } => {
            format!("({} in {})", format_js_string(key), format_expr(obj))
        }
        IrExpr::ElemHas { obj, index } => {
            format!("({} in {})", format_expr(index), format_expr(obj))
        }
        IrExpr::PropDelete { obj, key } => {
            let o = format_expr(obj);
            if is_js_ident(key) {
                format!("delete {o}.{key}")
            } else {
                format!("delete {o}[{}]", format_js_string(key))
            }
        }
        IrExpr::ElemDelete { obj, index } => {
            format!("delete {}[{}]", format_expr(obj), format_expr(index))
        }
        IrExpr::Call { callee, args } => {
            let args_s: Vec<String> = args.iter().map(format_expr).collect();
            format!("{}({})", format_expr(callee), args_s.join(", "))
        }
        IrExpr::Construct { callee, args } => {
            let args_s: Vec<String> = args.iter().map(format_expr).collect();
            format!("new {}({})", format_expr(callee), args_s.join(", "))
        }
        IrExpr::CallBuiltin { name, args } => {
            let args_s: Vec<String> = args.iter().map(format_expr).collect();
            format!("__builtin.{name}({})", args_s.join(", "))
        }
        IrExpr::NewObject { shape } => {
            if shape == "Object" || shape == "Dictionary" {
                "{}".to_string()
            } else {
                format!("{{ /* {shape} */ }}")
            }
        }
        IrExpr::NewArray { len_hint } => match len_hint {
            Some(n) => format!("new Array({n})"),
            None => "[]".to_string(),
        },
        IrExpr::NewClosure { name } => format!("/* closure */ ({name})"),
        IrExpr::NewClass { name } => format!("class /* {name} */ {{}}"),
        IrExpr::Unary { op, arg } => format!("{op}({})", format_expr(arg)),
        IrExpr::Binary { op, lhs, rhs } => {
            format!("({} {op} {})", format_expr(lhs), format_expr(rhs))
        }
        IrExpr::Strcat { parts } => {
            let parts_s: Vec<String> = parts.iter().map(format_expr).collect();
            format!("({})", parts_s.join(" + "))
        }
        IrExpr::TypeTest { value, tested } => {
            format!("__is({}: {tested})", format_expr(value))
        }
        IrExpr::Convert { kind, value } => {
            format!("{kind}({})", format_expr(value))
        }
        IrExpr::Cond { raw_cond, lhs, rhs } => match (lhs, rhs) {
            (Some(l), Some(r)) => {
                format!("__cond({raw_cond}: {}, {})", format_expr(l), format_expr(r))
            }
            (Some(l), None) => format!("__cond({raw_cond}: {})", format_expr(l)),
            _ => format!("__cond({raw_cond})"),
        },
        IrExpr::Opaque { label } => format!("/* {label} */ undefined"),
    }
}

fn format_js_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn is_js_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_' || first == '$')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
}

fn sanitize_fn_name(name: &str) -> String {
    if is_js_ident(name) {
        return name.to_string();
    }
    let mut out = String::with_capacity(name.len() + 4);
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '$' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        out.insert(0, '_');
    }
    out
}
