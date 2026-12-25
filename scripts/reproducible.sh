#!/bin/sh
# Build the release programs twice, in different folders, and compare them byte for byte.
# Anyone can then check that a published binary really comes from the published source.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
work=${1:-$(mktemp -d)}
for n in one two-with-a-longer-name; do
    mkdir -p "$work/$n"
    (cd "$root" && tar -cf - Cargo.toml Cargo.lock crates) | tar -xf - -C "$work/$n"
    (
        cd "$work/$n"
        # without this, the programs would contain the names of the folders they were built in
        RUSTFLAGS="--remap-path-prefix=$PWD=/dsml --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo" \
            cargo build --release --locked --offline -p dsml -p dsml-serve --bin dsml --bin dsml-serve
    )
done
status=0
for p in dsml dsml-serve; do
    a=$(sha256sum <"$work/one/target/release/$p")
    b=$(sha256sum <"$work/two-with-a-longer-name/target/release/$p")
    if [ "$a" = "$b" ]; then echo "$p: identical, ${a%% *}"; else echo "$p: DIFFERENT"; status=1; fi
done
exit $status
