//! A small command-line wrapper around ML-DSA, used by `scripts/check_mldsa.py`.
//!
//! `mldsa_tool public 65 SEED_HEX OUT`, `mldsa_tool sign 65 SEED_HEX MSG OUT`,
//! `mldsa_tool verify 65 PUBLIC MSG SIG`

use dsml_core::{DsmlError, Result};
use dsml_security::crypto::from_hex;
use dsml_security::mldsa::{public_key, sign, verify, Level};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    let level = |s: &str| match s {
        "65" => Ok(Level::MlDsa65),
        "87" => Ok(Level::MlDsa87),
        _ => Err(DsmlError::invalid("the level is 65 or 87")),
    };
    let seed = |s: &str| -> Result<[u8; 32]> {
        from_hex(s)
            .and_then(|v| v.try_into().ok())
            .ok_or_else(|| DsmlError::invalid("the seed is 64 hex characters"))
    };
    match a.as_slice() {
        ["public", l, s, out] => std::fs::write(out, public_key(level(l)?, &seed(s)?))?,
        ["sign", l, s, msg, out] => {
            std::fs::write(out, sign(level(l)?, &seed(s)?, &std::fs::read(msg)?, b"")?)?;
        }
        ["verify", l, public, msg, sig] => verify(
            level(l)?,
            &std::fs::read(public)?,
            &std::fs::read(msg)?,
            b"",
            &std::fs::read(sig)?,
        )?,
        _ => return Err(DsmlError::invalid("usage: public | sign | verify")),
    }
    println!("ok");
    Ok(())
}
