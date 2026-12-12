"""Run the operator cases written by `crates/dsml-serialization/tests/onnx_ops.rs` in onnxruntime
and compare with DSML's interpreter.

    DSML_ONNX_OPS_DIR=DIR cargo test -p dsml-serialization --test onnx_ops
    python scripts/onnx_ops_check.py DIR
"""

import os
import sys

import numpy as np
import onnxruntime as ort


def shape(s):
    return () if s == "-" else tuple(int(v) for v in s.split(","))


def main(d):
    ort.set_default_logger_severity(3)
    failures = 0
    count = 0
    for line in open(os.path.join(d, "manifest.txt"), encoding="utf-8"):
        name, xs, ys = line.split()
        x = np.fromfile(os.path.join(d, name + ".x"), dtype=np.float32).reshape(shape(xs))
        want = np.fromfile(os.path.join(d, name + ".y"), dtype=np.float64).reshape(shape(ys))
        try:
            sess = ort.InferenceSession(os.path.join(d, name + ".onnx"), providers=["CPUExecutionProvider"])
        except Exception as e:  # noqa: BLE001 - report and continue
            print("FAIL %-32s onnxruntime rejected the model: %s" % (name, str(e).splitlines()[0][:200]))
            failures += 1
            count += 1
            continue
        names = [o.name for o in sess.get_outputs()]
        got = sess.run(None, {"X": x})[names.index("Y")]
        count += 1
        if got.shape != want.shape:
            print("FAIL %-32s shape %s, DSML %s" % (name, got.shape, want.shape))
            failures += 1
            continue
        got = got.astype(np.float64)
        err = np.abs(got - want)
        tol = 1e-5 + 1e-4 * np.abs(got)
        if not np.all(err <= tol):
            i = int(np.argmax(err - tol))
            print("FAIL %-32s max err %.3e (onnxruntime %r, DSML %r)" % (name, err.max(), got.flat[i], want.flat[i]))
            failures += 1
        else:
            print("ok   %-32s max err %.2e" % (name, err.max() if err.size else 0.0))
    print("%d cases, %d failures" % (count, failures))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main(sys.argv[1])
