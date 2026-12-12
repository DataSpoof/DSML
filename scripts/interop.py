"""Cross-implementation checks for DSML's std-only file-format codecs.

    python scripts/interop.py write-reference DIR   # reference files from pyarrow / Pillow / soundfile
    python scripts/interop.py check-dsml DIR        # read files written by DSML's interop tests
    python scripts/interop.py check-onnx DIR/onnx   # only the ONNX exports (needs onnxruntime)
    python scripts/interop.py write-gpt2 DIR        # only the GPT-2 reference (transformers or NumPy)

CI flow (job `interop` in .github/workflows/ci.yml):
    1. write-reference REF
    2. DSML_INTEROP_REF_DIR=REF DSML_INTEROP_DIR=OUT cargo test --test interop ...
       (DSML reads every reference file and writes its own files into OUT)
    3. check-dsml OUT

Every value is generated from closed-form formulas that the Rust tests recompute.
"""

import math
import os
import sys

N = 1000


def colour(i):
    return None if i % 11 == 5 else ["red", "green", "blue"][i % 3]


def write_reference(d):
    import numpy as np
    import pyarrow as pa
    import pyarrow.feather as feather
    import pyarrow.parquet as pq
    import soundfile as sf
    from PIL import Image

    os.makedirs(d, exist_ok=True)
    table = pa.table(
        {
            "x": pa.array([None if i % 7 == 3 else i * 0.5 for i in range(N)], pa.float64()),
            "k": pa.array(list(range(N)), pa.int64()),
            "i32": pa.array([i - 500 for i in range(N)], pa.int32()),
            "colour": pa.array([colour(i) for i in range(N)], pa.string()),
            "flag": pa.array([i % 2 == 0 for i in range(N)], pa.bool_()),
            "f": pa.array([i * 0.25 for i in range(N)], pa.float32()),
        }
    )
    pq.write_table(table, os.path.join(d, "ref_snappy_dict.parquet"))
    pq.write_table(table, os.path.join(d, "ref_v2_gzip.parquet"), data_page_version="2.0", compression="gzip")
    pq.write_table(table, os.path.join(d, "ref_plain.parquet"), use_dictionary=False, compression="none")
    pq.write_table(table, os.path.join(d, "ref_multi_rg.parquet"), row_group_size=300)
    feather.write_feather(table, os.path.join(d, "ref.arrow"), compression="uncompressed")
    with pa.OSFile(os.path.join(d, "ref.arrows"), "wb") as sink:
        with pa.ipc.new_stream(sink, table.schema) as w:
            for batch in table.to_batches(max_chunksize=400):
                w.write_batch(batch)

    w, h = 19, 11
    rgba = Image.new("RGBA", (w, h))
    for y in range(h):
        for x in range(w):
            rgba.putpixel((x, y), tuple((x * 7 + y * 13 + c * 60) % 256 for c in range(4)))
    rgba.save(os.path.join(d, "ref_rgba.png"))
    g16 = Image.new("I;16", (w, h))
    for y in range(h):
        for x in range(w):
            g16.putpixel((x, y), (x * 3001 + y * 977) % 65536)
    g16.save(os.path.join(d, "ref_gray16.png"))
    pal = Image.new("P", (w, h))
    pal.putpalette([255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255])
    for y in range(h):
        for x in range(w):
            pal.putpixel((x, y), (x + y) % 4)
    pal.save(os.path.join(d, "ref_palette.png"), transparency=3)
    rgba.convert("RGB").save(os.path.join(d, "ref_progressive.jpg"), progressive=True)
    # 4:4:4 progressive, plus Pillow's decoded pixels, so chroma upsampling does not matter
    prog = os.path.join(d, "ref_progressive444.jpg")
    rgba.convert("RGB").save(prog, progressive=True, subsampling=0, quality=90)
    with open(prog + ".rgb", "wb") as fh:
        fh.write(Image.open(prog).convert("RGB").tobytes())

    import gguf

    wts = np.sin(np.arange(4 * 64, dtype=np.float32) * np.float32(0.37)).reshape(4, 64).astype(np.float32)
    gw = gguf.GGUFWriter(os.path.join(d, "ref.gguf"), "ref-test")
    gw.add_uint32("ref.count", 7)
    gw.add_tensor("w_f32", wts)
    gw.add_tensor("w_f16", wts.astype(np.float16))
    q8 = gguf.quants.quantize(wts, gguf.GGMLQuantizationType.Q8_0)
    gw.add_tensor("w_q8_0", q8, raw_shape=q8.shape, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    gw.write_header_to_file()
    gw.write_kv_data_to_file()
    gw.write_tensors_to_file()
    gw.close()

    write_tokenizers(d)
    write_gpt2(d)

    import torch

    w = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    sd = {
        "layer.weight": w.t(),  # non-contiguous view
        "layer.bias": torch.nn.Parameter(torch.tensor([0.5, -1.5, 2.0], dtype=torch.float64)),
        "half": torch.tensor([1.0, 2.5], dtype=torch.float16),
        "nested": {"ids": torch.tensor([3, -4], dtype=torch.int64)},
    }
    torch.save(sd, os.path.join(d, "ref.pt"))
    # The legacy (pre-1.6) serialization, which torch still writes on request.
    torch.save(sd, os.path.join(d, "ref_legacy.pt"), _use_new_zipfile_serialization=False)

    sr = 16000
    t = np.arange(4000) / sr
    left = 0.5 * np.sin(2 * np.pi * 440 * t)
    right = 0.3 * np.sin(2 * np.pi * 660 * t)
    sf.write(os.path.join(d, "ref_stereo16.flac"), np.stack([left, right], 1), sr, subtype="PCM_16")
    sf.write(os.path.join(d, "ref_mono24.flac"), left, sr, subtype="PCM_24")
    print("reference files written to", d)


TOKENIZER_CORPUS = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning in Rust: fast, safe and portable!",
    "Café crème costs 3.50 euros; naïve résumé writers don't care.",
    "I'm sure they'll say we've done it   twice\n\nand again.",
] * 20
TOKENIZER_SAMPLES = [
    "The lazy fox isn't quick.",
    "Rust: portable, fast and SAFE!!",
    "Crème brûlée? 1234 naïve  words\nnew line",
    "unseen zebra xylophone",
]


def write_tokenizers(d):
    import json

    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

    toks = {}
    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    bpe.train_from_iterator(TOKENIZER_CORPUS, trainers.BpeTrainer(vocab_size=300, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    toks["bpe"] = bpe
    wp = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    wp.normalizer = normalizers.BertNormalizer(lowercase=True)
    wp.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    wp.decoder = decoders.WordPiece()
    wp.train_from_iterator(TOKENIZER_CORPUS, trainers.WordPieceTrainer(vocab_size=200, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]"]))
    wp.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", wp.token_to_id("[CLS]")), ("[SEP]", wp.token_to_id("[SEP]"))])
    toks["wordpiece"] = wp
    uni = Tokenizer(models.Unigram())
    uni.pre_tokenizer = pre_tokenizers.Metaspace()
    uni.decoder = decoders.Metaspace()
    uni.train_from_iterator(TOKENIZER_CORPUS, trainers.UnigramTrainer(vocab_size=150, special_tokens=["<unk>"], unk_token="<unk>"))
    toks["unigram"] = uni
    expected = {}
    for name, tok in toks.items():
        tok.save(os.path.join(d, "tok_%s.json" % name))
        expected[name] = [tok.encode(s).ids for s in TOKENIZER_SAMPLES]
    with open(os.path.join(d, "tok_expected.json"), "w", encoding="utf8") as f:
        json.dump({"samples": TOKENIZER_SAMPLES, "ids": expected}, f, ensure_ascii=False)


def _save_safetensors(path, tensors):
    """Minimal safetensors writer (F32 only) so the NumPy reference needs no extra package."""
    import json
    import struct

    import numpy as np

    header, blobs, off = {}, [], 0
    for name, arr in tensors.items():
        b = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def write_gpt2(d):
    """A small random GPT-2 and its logits: from `transformers` when installed (as in CI),
    otherwise from an independent NumPy forward pass of the GPT-2 equations."""
    import numpy as np

    os.makedirs(d, exist_ok=True)
    V, C, D, L, H = 37, 16, 24, 2, 3
    ids = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 36]
    try:
        import tempfile

        import torch
        import transformers

        cfg = transformers.GPT2Config(vocab_size=V, n_positions=C, n_embd=D, n_layer=L, n_head=H,
                                      resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
        torch.manual_seed(0)
        m = transformers.GPT2LMHeadModel(cfg).eval()
        with torch.no_grad():
            for prm in m.parameters():
                prm.add_(torch.randn_like(prm) * 0.05)
            logits = m(torch.tensor([ids])).logits[0].double().numpy()
        with tempfile.TemporaryDirectory() as tmp:
            m.save_pretrained(tmp, safe_serialization=True)
            with open(os.path.join(tmp, "model.safetensors"), "rb") as f, open(os.path.join(d, "ref_gpt2.safetensors"), "wb") as g:
                g.write(f.read())
        source = "transformers"
    except ImportError:
        rng = np.random.default_rng(0)
        r = lambda *s: (rng.standard_normal(s) * 0.2).astype(np.float32)
        t = {"wte.weight": r(V, D), "wpe.weight": r(C, D), "ln_f.weight": 1 + r(D), "ln_f.bias": r(D)}
        for i in range(L):
            p = "h.%d." % i
            t.update({p + "ln_1.weight": 1 + r(D), p + "ln_1.bias": r(D), p + "ln_2.weight": 1 + r(D), p + "ln_2.bias": r(D),
                      p + "attn.c_attn.weight": r(D, 3 * D), p + "attn.c_attn.bias": r(3 * D),
                      p + "attn.c_proj.weight": r(D, D), p + "attn.c_proj.bias": r(D),
                      p + "mlp.c_fc.weight": r(D, 4 * D), p + "mlp.c_fc.bias": r(4 * D),
                      p + "mlp.c_proj.weight": r(4 * D, D), p + "mlp.c_proj.bias": r(D)})
        _save_safetensors(os.path.join(d, "ref_gpt2.safetensors"), {"transformer." + k: v for k, v in t.items()})
        w = {k: v.astype(np.float64) for k, v in t.items()}

        def ln(x, g, b):
            m = x.mean(-1, keepdims=True)
            v = ((x - m) ** 2).mean(-1, keepdims=True)
            return (x - m) / np.sqrt(v + 1e-5) * g + b

        def gelu(x):
            return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

        T, dh = len(ids), D // H
        x = w["wte.weight"][ids] + w["wpe.weight"][:T]
        mask = np.triu(np.full((T, T), -np.inf), 1)
        for i in range(L):
            p = "h.%d." % i
            qkv = ln(x, w[p + "ln_1.weight"], w[p + "ln_1.bias"]) @ w[p + "attn.c_attn.weight"] + w[p + "attn.c_attn.bias"]
            q, k, v = (qkv[:, j * D:(j + 1) * D].reshape(T, H, dh).transpose(1, 0, 2) for j in range(3))
            a = q @ k.transpose(0, 2, 1) / np.sqrt(dh) + mask
            a = np.exp(a - a.max(-1, keepdims=True))
            a /= a.sum(-1, keepdims=True)
            o = (a @ v).transpose(1, 0, 2).reshape(T, D)
            x = x + o @ w[p + "attn.c_proj.weight"] + w[p + "attn.c_proj.bias"]
            hdn = gelu(ln(x, w[p + "ln_2.weight"], w[p + "ln_2.bias"]) @ w[p + "mlp.c_fc.weight"] + w[p + "mlp.c_fc.bias"])
            x = x + hdn @ w[p + "mlp.c_proj.weight"] + w[p + "mlp.c_proj.bias"]
        logits = ln(x, w["ln_f.weight"], w["ln_f.bias"]) @ w["wte.weight"].T
        source = "numpy"
    with open(os.path.join(d, "ref_gpt2.txt"), "w") as f:
        f.write("%d\n%s\n%s\n" % (H, " ".join(map(str, ids)), source))
    logits.astype("<f4").tofile(os.path.join(d, "ref_gpt2.logits"))
    print("wrote GPT-2 reference from", source)


def check_dsml(d):
    import numpy as np
    import pyarrow.feather as feather
    import pyarrow.ipc as ipc
    import pyarrow.parquet as pq
    import soundfile as sf
    from PIL import Image

    def check_table(t, what):
        x = t.column("x").to_pylist()
        c = t.column("colour").to_pylist()
        assert len(x) == N, what
        for i in range(N):
            want = None if i % 7 == 3 else i * 0.5
            assert x[i] == want, (what, i, x[i], want)
            assert c[i] == colour(i), (what, i, c[i])
        print("ok", what)

    for name in ["plain", "snappy", "gzip"]:
        check_table(pq.read_table(os.path.join(d, f"dsml_{name}.parquet")), f"parquet {name}")
    check_table(feather.read_table(os.path.join(d, "dsml.arrow")), "arrow file")
    with open(os.path.join(d, "dsml.arrows"), "rb") as f:
        check_table(ipc.open_stream(f).read_all(), "arrow stream")

    for n in ["dsml_rgba8.png", "dsml_rgba16.png"]:
        im = Image.open(os.path.join(d, n))
        im.load()
        assert im.size == (33, 17), n
        px = im.convert("RGBA").getpixel((5, 3))
        assert px == tuple((5 * 7 + 3 * 13 + c * 60) % 256 for c in range(4)), (n, px)
        print("ok", n)
    im = Image.open(os.path.join(d, "dsml_q90.jpg")).convert("RGB")
    exp = open(os.path.join(d, "dsml_q90.expected"), "rb").read()
    mse = sum((a - b) ** 2 for a, b in zip(im.tobytes(), exp)) / len(exp)
    psnr = 10 * math.log10(255**2 / max(mse, 1e-9))
    assert psnr > 35, psnr
    print("ok dsml_q90.jpg PSNR %.1f" % psnr)

    for n, ch, bits in [("dsml_stereo16.flac", 2, 16), ("dsml_mono24.flac", 1, 24)]:
        data, sr = sf.read(os.path.join(d, n), always_2d=True)
        assert sr == 16000 and data.shape == (4000, ch), (n, sr, data.shape)
        t = np.arange(4000) / sr
        want = [0.5 * np.sin(2 * np.pi * 440 * t), 0.3 * np.sin(2 * np.pi * 660 * t)][:ch]
        err = max(np.abs(data[:, c] - want[c]).max() for c in range(ch))
        assert err <= 1.0 / 2 ** (bits - 1) * 1.01, (n, err)
        print("ok", n, "max error", err)
    import gguf

    r = gguf.GGUFReader(os.path.join(d, "dsml.gguf"))
    arch = r.fields["general.architecture"]
    assert bytes(arch.parts[arch.data[0]]).decode() == "dsml-test"
    assert int(r.fields["dsml.answer"].parts[-1][0]) == 42
    wts = np.sin(np.arange(4 * 64, dtype=np.float32) * np.float32(0.37)).reshape(4, 64)
    for t in r.tensors:
        deq = gguf.quants.dequantize(t.data, t.tensor_type).reshape(4, 64)
        err = float(np.abs(deq - wts).max())
        # f32 is stored bit for bit; the expected values differ from Rust's f32::sin by <= 1 ulp
        tol = {"w_f32": 1.2e-7, "w_q8_0": 0.01, "w_q4_0": 0.2}[t.name]
        assert err <= tol, (t.name, err)
        print("ok gguf %s max error %.2e" % (t.name, err))

    onnx_dir = os.path.join(d, "onnx")
    if os.path.isdir(onnx_dir):
        check_onnx(onnx_dir)
    print("all DSML-written files verified")


def check_onnx(d):
    import numpy as np
    import onnxruntime as ort

    x = np.fromfile(os.path.join(d, "X.f32"), dtype=np.float32).reshape(-1, 5)
    for line in open(os.path.join(d, "manifest.txt")):
        # kind: 0 regressor, 1 classifier with probabilities, 2 classifier with scores only,
        # 3 transformer
        tag, kind = line.split()
        sess = ort.InferenceSession(os.path.join(d, tag + ".onnx"), providers=["CPUExecutionProvider"])
        names = [o.name for o in sess.get_outputs()]
        outs = dict(zip(names, sess.run(None, {"X": x})))
        want = np.fromfile(os.path.join(d, tag + ".pred"), dtype=np.float32)
        if kind in ("1", "2"):
            agree = float((outs["label"] == want).mean())
            perr = 0.0
            if kind == "1":
                proba = outs["probabilities"]
                want_p = np.fromfile(os.path.join(d, tag + ".proba"), dtype=np.float32).reshape(proba.shape)
                perr = float(np.abs(proba - want_p).max())
            assert perr < 1e-4 and agree == 1.0, (tag, perr, agree)
            print("ok onnx %-34s max |dp| %.2e" % (tag, perr))
        else:
            pred = outs["variable"].reshape(-1)
            err = float(np.abs(pred - want).max() / (np.abs(want).max() + 1e-9))
            assert err < 1e-4, (tag, err)
            print("ok onnx %-34s max rel err %.2e" % (tag, err))


if __name__ == "__main__":
    modes = {"write-reference": write_reference, "write-gpt2": write_gpt2, "check-dsml": check_dsml, "check-onnx": check_onnx}
    if len(sys.argv) != 3 or sys.argv[1] not in modes:
        sys.exit(__doc__)
    modes[sys.argv[1]](sys.argv[2])
