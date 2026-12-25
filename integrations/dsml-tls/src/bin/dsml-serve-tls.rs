//! `dsml-serve` with built-in TLS: the same commands, plus `--tls-cert`, `--tls-key` and
//! `--tls-client-ca` for `serve`.

fn main() {
    dsml_serve::cli::main(Some(dsml_tls::from_args));
}
