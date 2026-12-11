use super::*;

#[test]
fn parses_inspect_and_completions_commands() {
    let cli = Cli::try_parse_from([
        "bun-aot-decompile",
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
        Command::Completions { .. } => panic!("expected Inspect"),
    }

    let comp = Cli::try_parse_from(["bun-aot-decompile", "completions", "zsh"])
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
    clap_complete::generate(Shell::Zsh, &mut cmd, "bun-aot-decompile", &mut buf);
    let text = String::from_utf8(buf).expect("valid utf8");
    assert!(text.contains("#compdef bun-aot-decompile"));
}
