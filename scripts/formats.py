"""Write reference files for DSML's format readers (Parquet, ORC, Arrow IPC, HDF5, and the
Brotli/Zstandard/LZ4 codecs) with pyarrow and h5py, plus JSON files of the expected values.

    pip install pyarrow h5py numpy
    python scripts/formats.py <dir>
    DSML_FORMAT_DIR=<dir> cargo test -p dsml-core -p dsml-data

ORC timestamps are not generated: pyarrow's ORC writer needs the IANA time-zone database,
which Windows lacks.
"""
import sys
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.orc as orc, h5py, numpy as np, json, os, datetime, subprocess
out = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else 'format-files'); os.makedirs(out, exist_ok=True)
n = 3000
rng = np.random.default_rng(0)
i32 = pa.array([None if i % 13 == 0 else int(v) for i, v in enumerate(rng.integers(-1000, 100000, n))], pa.int32())
i64 = pa.array([int(v) for v in np.cumsum(rng.integers(0, 50, n))], pa.int64())
f64 = pa.array(rng.normal(size=n))
f32 = pa.array(rng.normal(size=n).astype(np.float32))
words = ['alpha', 'alphabet', 'alphanumeric', 'beta', 'betamax', 'gamma', 'ünï', '']
s = pa.array([None if i % 17 == 0 else words[i % 8] + str(i % 50) for i in range(n)])
b = pa.array([bool(i % 3) for i in range(n)])
flat = pa.table({'i32': i32, 'i64': i64, 'f64': f64, 'f32': f32, 's': s, 'b': b})
exp = {k: flat.column(k).to_pylist() for k in flat.column_names}
json.dump(exp, open(os.path.join(out, 'flat.json'), 'w'))
for codec in ['none', 'snappy', 'gzip', 'zstd', 'lz4', 'brotli']:
    for v in ['1.0', '2.0']:
        pq.write_table(flat, f'{out}/flat_{codec}_v{v[0]}.parquet', compression=codec, data_page_version=v, row_group_size=1000)
pq.write_table(flat, f'{out}/delta.parquet', use_dictionary=False, compression='zstd',
    column_encoding={'i32': 'DELTA_BINARY_PACKED', 'i64': 'DELTA_BINARY_PACKED', 's': 'DELTA_BYTE_ARRAY',
                     'f64': 'BYTE_STREAM_SPLIT', 'f32': 'BYTE_STREAM_SPLIT', 'b': 'RLE'}, data_page_version='2.0')
pq.write_table(flat.select(['s']), f'{out}/dlba.parquet', use_dictionary=False, column_encoding={'s': 'DELTA_LENGTH_BYTE_ARRAY'})
# INT96 timestamps
ts = pa.table({'t': pa.array([datetime.datetime(2020, 1, 1) + datetime.timedelta(seconds=37 * i, microseconds=i) for i in range(100)], pa.timestamp('us'))})
pq.write_table(ts, f'{out}/int96.parquet', use_deprecated_int96_timestamps=True)
json.dump([v.timestamp() if False else (v - datetime.datetime(1970,1,1)).total_seconds() for v in ts.column('t').to_pylist()], open(f'{out}/int96.json', 'w'))
# nested
nested = pa.table({
    'id': pa.array(range(200), pa.int64()),
    'pt': pa.array([None if i % 9 == 0 else {'x': float(i), 'y': None if i % 4 == 0 else i * 2} for i in range(200)],
                   pa.struct([('x', pa.float64()), ('y', pa.int32())])),
    'tags': pa.array([None if i % 7 == 0 else [f't{j}' for j in range(i % 4)] for i in range(200)], pa.list_(pa.string())),
    'vals': pa.array([[float(j) for j in range(i % 5)] for i in range(200)], pa.list_(pa.float64())),
})
pq.write_table(nested, f'{out}/nested.parquet')
json.dump(nested.to_pylist(), open(f'{out}/nested.json', 'w'))
# arrow IPC nested
import pyarrow.ipc as ipc
with ipc.new_file(f'{out}/nested.arrow', nested.schema) as w: w.write_table(nested)
# ORC
for codec in ['uncompressed', 'zlib', 'snappy', 'lz4', 'zstd']:
    orc.write_table(flat, f'{out}/flat_{codec}.orc', compression=codec, stripe_size=64 * 1024)
# codec streams
text = (open(pq.__file__).read() * 3).encode()
json.dump({'len': len(text)}, open(f'{out}/text.json', 'w'))
open(f'{out}/text.bin', 'wb').write(text)
for name in ['zstd', 'lz4', 'brotli']:
    c = pa.Codec(name)
    open(f'{out}/text.{name}', 'wb').write(c.compress(text).to_pybytes())
    open(f'{out}/rand.{name}', 'wb').write(c.compress(rng.bytes(70000)).to_pybytes())
# HDF5
for lib in ['earliest', 'latest']:
    with h5py.File(f'{out}/data_{lib}.h5', 'w', libver=lib) as f:
        f.create_dataset('contig', data=np.arange(60, dtype=np.float64).reshape(6, 10))
        g = f.create_group('grp/sub')
        g.create_dataset('chunked', data=np.arange(1000, dtype=np.int32).reshape(40, 25) - 300, chunks=(7, 6), compression='gzip', shuffle=True)
        g.create_dataset('f32', data=np.linspace(0, 1, 33, dtype=np.float32), chunks=(10,))
        f.create_dataset('compact', data=np.array([1, 2, 3], dtype=np.int16), compact=True) if False else None
        f.create_dataset('u8', data=np.arange(20, dtype=np.uint8))
        f['contig'].attrs['units'] = 'metres'
        f.attrs['version'] = 3

# expected values for the nested file in the readers' representation
rows = json.load(open(os.path.join(out, 'nested.json')))
def fl(v): return repr(float(v))
exp = {
 'id': [r['id'] for r in rows],
 'pt.x': [None if r['pt'] is None else r['pt']['x'] for r in rows],
 'pt.y': [None if r['pt'] is None or r['pt']['y'] is None else r['pt']['y'] for r in rows],
 'tags': [None if r['tags'] is None else '[' + ', '.join(json.dumps(t) for t in r['tags']) + ']' for r in rows],
 'vals': [None if r['vals'] is None else '[' + ', '.join(fl(v) for v in r['vals']) + ']' for r in rows],
}
json.dump(exp, open(os.path.join(out, 'nested_expected.json'), 'w'))

import decimal
exp={}
for lib in ['earliest','latest']:
    fn=f'{out}/more_{lib}.h5'
    with h5py.File(fn,'w',libver=lib) as f:
        f.create_dataset('be_i16', data=np.arange(-50,50,dtype='>i2').reshape(10,10))
        f.create_dataset('fletch', data=np.linspace(-1,1,300).reshape(20,15), chunks=(6,4), fletcher32=True, compression='gzip')
        f.create_dataset('u64', data=np.arange(0,2**40,2**33,dtype=np.uint64))
        f.create_dataset('compact', data=np.array([7,8,9],dtype=np.int64), compact=True) if hasattr(h5py,'version') and False else None
        dcpl=None
        g=f.create_group('a/b/c'); g.create_dataset('deep', data=np.eye(3,dtype=np.float32))
        f.create_dataset('single', data=np.arange(12,dtype=np.float64).reshape(3,4), chunks=(3,4), compression='gzip')
        f.create_dataset('scalar', data=np.float64(3.25))
        for i in range(20): f.create_dataset(f'many/d{i}', data=np.array([i]))
# expected for all h5 datasets
def walk(fn):
    res={}
    with h5py.File(fn,'r') as f:
        def v(name,obj):
            if isinstance(obj,h5py.Dataset):
                a=np.asarray(obj[()],dtype=np.float64)
                res['/'+name]={'shape':list(obj.shape),'data':a.ravel().tolist()}
        f.visititems(v)
    return res
for fn in ['data_earliest','data_latest','more_earliest','more_latest']:
    json.dump(walk(f'{out}/{fn}.h5'), open(f'{out}/{fn}.json','w'))
# ORC with richer types
n=2000
rng=np.random.default_rng(5)
vals=rng.integers(0,1000,n); vals[::97]=10**9  # outliers â†’ patched base
t=pa.table({
 'mono': pa.array(np.arange(n)*3+7, pa.int64()),
 'patched': pa.array(vals, pa.int64()),
 'small': pa.array(rng.integers(-3,3,n).astype(np.int8), pa.int8()),
 'short': pa.array(rng.integers(-300,300,n).astype(np.int16), pa.int16()),
 'date': pa.array([datetime.date(2000,1,1)+datetime.timedelta(days=int(i)) for i in range(n)], pa.date32()),
 'dec': pa.array([decimal.Decimal(int(i)*37-5000).scaleb(-2) for i in range(n)], pa.decimal128(10,2)),
 'cat': pa.array([['lo','mid','hi',None][i%4] for i in range(n)]),
 'bin': pa.array([bytes([i%256, (i*7)%256]) for i in range(n)], pa.binary()),
})
orc.write_table(t, f'{out}/rich.orc', compression='zstd')
e={'mono':t['mono'].to_pylist(),'patched':[int(x) for x in vals],'small':t['small'].to_pylist(),'short':t['short'].to_pylist(),
   'date':[(d-datetime.date(1970,1,1)).days for d in t['date'].to_pylist()],

   'dec':[float(x) for x in t['dec'].to_pylist()],'cat':t['cat'].to_pylist(),'bin':[b.hex() for b in t['bin'].to_pylist()]}
json.dump(e, open(f'{out}/rich.json','w'))

# Arrow IPC: compressed and nested
t = pq.read_table(f'{out}/delta.parquet')
for c in ['lz4', 'zstd']:
    with ipc.new_file(f'{out}/flat_{c}.arrow', t.schema, options=ipc.IpcWriteOptions(compression=c)) as w:
        w.write_table(t, max_chunksize=700)
with ipc.new_stream(f'{out}/nested_zstd.arrows', nested.schema, options=ipc.IpcWriteOptions(compression='zstd')) as w:
    w.write_table(nested, max_chunksize=64)

# Codec fuzz corpus: many inputs and levels from the reference encoders
os.makedirs(f'{out}/fuzz', exist_ok=True)
rng = np.random.default_rng(1)
for i in range(240):
    kind = i % 6
    n = int(rng.integers(1, 300000 if i % 10 == 0 else 6000))
    if kind == 0: d = rng.integers(0, 2, n).astype(np.uint8).tobytes()
    elif kind == 1: d = bytes(rng.integers(0, 4, n).astype(np.uint8))
    elif kind == 2: d = np.packbits(rng.integers(0, 2, n * 8)).tobytes()
    elif kind == 3: d = (b'abc' * n)[:n] + bytes(rng.integers(0, 256, n // 10).astype(np.uint8))
    elif kind == 4: d = np.cumsum(rng.integers(0, 3, n)).astype(np.int32).tobytes()
    else: d = (' '.join(rng.choice(['the', 'quick', 'Brown', 'fox', 'JUMPS', 'über', 'naïve', 'été'], n // 4))).encode()
    open(f'{out}/fuzz/{i}.raw', 'wb').write(d)
    for name, lo, hi in [('brotli', 0, 12), ('zstd', 1, 23), ('lz4', 1, 2)]:
        q = int(rng.integers(lo, hi))
        c = pa.Codec(name, compression_level=q if name != 'lz4' else None).compress(d).to_pybytes()
        open(f'{out}/fuzz/{i}.{name}', 'wb').write(c)
print('wrote reference files to', out)
