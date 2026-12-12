"""Write a GGUF file holding random blocks of every quantised ggml type, plus the values that
gguf-py dequantises them to, for `crates/dsml-serialization/tests/gguf_quants.rs`.

    pip install gguf numpy
    python scripts/gguf_ref.py <dir>
    DSML_GGUF_DIR=<dir> cargo test -p dsml-serialization --test gguf_quants

IQ1_M is not compared here: gguf-py's numpy IQ1_M dequantiser reads the delta sign with
`qh & 0x08 == 0`, which Python parses as `qh & (0x08 == 0)`, so it always negates delta. DSML follows
ggml's C reference (`dequantize_row_iq1_m`) instead, which a unit test covers.
"""
import json
import os
import sys

import numpy as np
from gguf import GGMLQuantizationType as Q
from gguf import GGUFWriter
from gguf.constants import GGML_QUANT_SIZES
from gguf.quants import dequantize

# Byte offsets of f16 scale fields inside each block; they get sane values so that
# no inf/NaN scale is produced (other bytes stay random).
F16_FIELDS = {
    Q.Q4_0: [0], Q.Q4_1: [0, 2], Q.Q5_0: [0], Q.Q5_1: [0, 2], Q.Q8_0: [0], Q.Q8_1: [0, 2],
    Q.Q2_K: [80, 82], Q.Q3_K: [108], Q.Q4_K: [0, 2], Q.Q5_K: [0, 2], Q.Q6_K: [208],
    Q.IQ2_XXS: [0], Q.IQ2_XS: [0], Q.IQ2_S: [0], Q.IQ3_XXS: [0], Q.IQ3_S: [0], Q.IQ1_S: [0],
    Q.IQ4_NL: [0], Q.IQ4_XS: [0], Q.TQ1_0: [52], Q.TQ2_0: [64],
}
TYPES = list(F16_FIELDS) + [Q.Q8_K, Q.MXFP4]


def main(d):
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(1)
    w = GGUFWriter(os.path.join(d, "quants.gguf"), "dsml-test")
    expected = {}
    for qt in TYPES:
        block, size = GGML_QUANT_SIZES[qt]
        rows, blocks_per_row = 3, 2
        raw = rng.integers(0, 256, size=(rows, blocks_per_row, size), dtype=np.uint8)
        for off in F16_FIELDS.get(qt, []):
            vals = rng.uniform(-2, 2, size=(rows, blocks_per_row)).astype(np.float16)
            raw[:, :, off:off + 2] = vals.view(np.uint8).reshape(rows, blocks_per_row, 2)
        if qt == Q.Q8_K:
            vals = rng.uniform(-2, 2, size=(rows, blocks_per_row)).astype(np.float32)
            raw[:, :, 0:4] = vals.view(np.uint8).reshape(rows, blocks_per_row, 4)
        if qt == Q.MXFP4:
            raw[:, :, 0] = rng.integers(100, 140, size=(rows, blocks_per_row))
        raw = raw.reshape(rows, blocks_per_row * size)
        name = qt.name
        try:
            deq = dequantize(raw, qt).astype(np.float32)
        except NotImplementedError as e:  # some gguf-py releases cannot dequantise every type
            print("skip", name, e)
            continue
        w.add_tensor(name, raw, raw_dtype=qt)
        assert deq.shape == (rows, blocks_per_row * block), (name, deq.shape)
        expected[name] = deq.reshape(-1).tolist()
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    with open(os.path.join(d, "quants.json"), "w") as f:
        json.dump(expected, f)
    print("wrote", len(expected), "tensors")


if __name__ == "__main__":
    main(sys.argv[1])
