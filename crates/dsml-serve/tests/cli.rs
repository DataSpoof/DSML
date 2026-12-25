//! The command line refuses what it does not understand, and manages API keys.

use dsml_serve::cli::run;

fn dsml_serve(line: &str) -> Result<String, String> {
    let args: Vec<String> = line.split_whitespace().map(str::to_string).collect();
    run(&args, None)
        .map(|j| j.to_string_compact())
        .map_err(|e| e.to_string())
}

#[test]
fn misspelt_options_do_not_pass_silently() {
    let e = dsml_serve("serve --root x --model m --verfy").unwrap_err();
    assert!(e.contains("unknown option --verfy"), "{e}");
    let e = dsml_serve("serve --root x --verify key.txt").unwrap_err();
    assert!(e.contains("takes no value"), "{e}");
    let e = dsml_serve("serve --root --model m").unwrap_err();
    assert!(e.contains("needs a value"), "{e}");
    let e = dsml_serve("serve --root x --model m --tls-cert c.pem").unwrap_err();
    assert!(e.contains("dsml-serve-tls"), "{e}");
    let e = dsml_serve("serve --root x --model m --block-extraction").unwrap_err();
    assert!(e.contains("--watch-extraction"), "{e}");
}

#[test]
fn keys_are_issued_once_listed_and_revoked() {
    let file = std::env::temp_dir().join(format!("dsml-cli-keys-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&file);
    let f = file.display();
    let j = dsml_serve(&format!(
        "keys issue --file {f} --owner app --scope predict --scope read --model churn --days 30"
    ))
    .unwrap();
    let j = dsml_core::Json::parse(&j).unwrap();
    let (key, id) = (j.req_str("key").unwrap(), j.req_str("id").unwrap());
    let list = dsml_serve(&format!("keys list --file {f}")).unwrap();
    assert!(list.contains(id) && !list.contains(key));
    assert!(dsml_serve(&format!("keys issue --file {f} --owner x --scope root")).is_err());
    assert!(dsml_serve(&format!("keys revoke --file {f} --id nope")).is_err());
    dsml_serve(&format!("keys revoke --file {f} --id {id}")).unwrap();
    let list = dsml_serve(&format!("keys list --file {f}")).unwrap();
    assert!(list.contains("\"revoked\":true"));
    let _ = std::fs::remove_file(&file);
}
