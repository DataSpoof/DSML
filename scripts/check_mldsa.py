"""Check DSML's ML-DSA against OpenSSL 3.5 or newer, in both directions.

    cargo build --release -p dsml-security --example mldsa_tool
    python scripts/check_mldsa.py target/release/examples/mldsa_tool [openssl command ...]

For random seeds and messages the public keys must be identical, OpenSSL must accept DSML's
signatures, DSML must accept OpenSSL's, and both must reject a changed message. On Windows, OpenSSL
from WSL works too: `python scripts/check_mldsa.py ...\\mldsa_tool.exe wsl openssl`.
"""
import os
import secrets
import subprocess
import sys
import tempfile


def main():
    tool = os.path.abspath(sys.argv[1])
    openssl = sys.argv[2:] or ["openssl"]
    n = int(os.environ.get("ROUNDS", "12"))
    os.chdir(tempfile.mkdtemp(prefix="mldsa"))  # both programs then use plain file names

    def run(cmd, ok=True):
        p = subprocess.run(cmd, capture_output=True)
        if (p.returncode == 0) != ok:
            sys.exit("%s\nexpected %s\n%s" % (cmd, "success" if ok else "failure", (p.stdout + p.stderr).decode(errors="replace")))

    for level, size in (("65", 1952), ("87", 2592)):
        for i in range(n):
            seed = secrets.token_hex(32)
            for name, data in (("msg", secrets.token_bytes(1 + i * 97)), ("other", b"something else")):
                with open(name, "wb") as f:
                    f.write(data)
            run(openssl + ["genpkey", "-algorithm", "ML-DSA-" + level, "-pkeyopt", "hexseed:" + seed, "-out", "key.pem"])
            run(openssl + ["pkey", "-in", "key.pem", "-pubout", "-outform", "DER", "-out", "pub.der"])
            run([tool, "public", level, seed, "pub.raw"])
            with open("pub.der", "rb") as a, open("pub.raw", "rb") as b:
                assert a.read()[-size:] == b.read(), "public keys differ"
            check = openssl + ["pkeyutl", "-verify", "-pubin", "-keyform", "DER", "-inkey", "pub.der", "-rawin", "-sigfile", "a.sig", "-in"]
            run([tool, "sign", level, seed, "msg", "a.sig"])
            run(check + ["msg"])
            run(check + ["other"], ok=False)
            run(openssl + ["pkeyutl", "-sign", "-inkey", "key.pem", "-rawin", "-in", "msg", "-out", "b.sig"])
            run([tool, "verify", level, "pub.raw", "msg", "b.sig"])
            run([tool, "verify", level, "pub.raw", "other", "b.sig"], ok=False)
        print("ML-DSA-%s: %d keys, signatures accepted both ways, changed messages rejected both ways" % (level, n))


main()
