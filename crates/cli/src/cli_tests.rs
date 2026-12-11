use super::*;

#[test]
fn parses_inspect_and_completions_commands() {
    let cli = Cli::try_parse_from([
        "bun-aot-decompiler",
        "inspect",
        "/tmp/sample-aot",
        "--json",
        "--emit-stored-strings-jsonl",
        "/tmp/out.jsonl",
    ])
    .expect("inspect args parse");
    match cli.command {
        Command::Inspect {
            exe,
            json,
            emit_stored_strings_jsonl,
        } => {
            assert_eq!(exe, PathBuf::from("/tmp/sample-aot"));
            assert!(json);
            assert_eq!(
                emit_stored_strings_jsonl,
                Some(PathBuf::from("/tmp/out.jsonl"))
            );
        }
        Command::Disasm { .. } | Command::Decompile { .. } | Command::Completions { .. } => {
            panic!("expected Inspect")
        }
    }

    let decompile = Cli::try_parse_from([
        "bun-aot-decompiler",
        "decompile",
        "/tmp/sample-aot",
        "--out",
        "/tmp/out-dir",
        "--function",
        "computeFee",
        "--eval-source",
        "/tmp/src.mjs",
        "--json",
    ])
    .expect("decompile args parse");
    match decompile.command {
        Command::Decompile {
            exe,
            out,
            function,
            eval_source,
            json,
        } => {
            assert_eq!(exe, PathBuf::from("/tmp/sample-aot"));
            assert_eq!(out, PathBuf::from("/tmp/out-dir"));
            assert_eq!(function.as_deref(), Some("computeFee"));
            assert_eq!(eval_source, Some(PathBuf::from("/tmp/src.mjs")));
            assert!(json);
        }
        _ => panic!("expected Decompile"),
    }

    let disasm = Cli::try_parse_from([
        "bun-aot-decompiler",
        "disasm",
        "/tmp/sample-aot",
        "--function",
        "0x100",
        "--stats",
        "--json",
    ])
    .expect("disasm args parse");
    match disasm.command {
        Command::Disasm {
            exe,
            function,
            stats,
            json,
        } => {
            assert_eq!(exe, PathBuf::from("/tmp/sample-aot"));
            assert_eq!(function.as_deref(), Some("0x100"));
            assert!(stats);
            assert!(json);
        }
        _ => panic!("expected Disasm"),
    }

    let comp = Cli::try_parse_from(["bun-aot-decompiler", "completions", "zsh"])
        .expect("completions args parse");
    assert!(matches!(
        comp.command,
        Command::Completions { shell: Shell::Zsh }
    ));
}

#[test]
fn completions_generates_non_empty_zsh_script() {
    let mut cmd = Cli::command();
    let mut buf = Vec::new();
    clap_complete::generate(Shell::Zsh, &mut cmd, "bun-aot-decompiler", &mut buf);
    let text = String::from_utf8(buf).expect("valid utf8");
    assert!(text.contains("#compdef bun-aot-decompiler"));
}
