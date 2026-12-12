from nblib import md, py, rs, main

cells = [
    md("""Rust cells run with this `notebooks` folder as the working directory, so the files below go
in `notebooks/.nbdata/` and both languages can use them."""),
    py(r'''
import os, csv
os.makedirs(".nbdata", exist_ok=True)
rng = np.random.default_rng(0)
n = 500
age = rng.integers(18, 80, n).astype(float)
income = np.round(rng.normal(50_000, 15_000, n), 2)
plan = rng.choice(["basic", "pro", "enterprise"], n)
age[rng.random(n) < 0.05] = np.nan                     # some missing values
churn = ((age < 30) & (plan == "basic")) | (rng.random(n) < 0.1)
with open(".nbdata/customers.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["age", "income", "plan", "leaky_flag", "churned"])
    for a, i, p, c in zip(age, income, plan, churn):
        w.writerow(["NA" if np.isnan(a) else int(a), i, p, int(c), int(c)])   # leaky_flag copies the target
print(open(".nbdata/customers.csv").read()[:200])
'''),
    md("""## 1. CSV, the DataFrame and the data doctor
`read_csv` infers numeric and categorical columns, with limits on rows, columns, field length and
bytes (so a hostile file cannot exhaust memory). `diagnose` reports data-quality problems,
and `target_leakage` finds columns that give the target away."""),
    rs(r'''
use dsml::data::{read_csv, CsvOptions, Column};

let df = read_csv(".nbdata/customers.csv", &CsvOptions::default())?;
println!("{} rows x {} columns: {:?}", df.nrows(), df.ncols(), df.names());
for (name, col) in df.names().iter().zip(df.columns()) {
    let kind = if col.is_numeric() { "numeric" } else { "categorical" };
    println!("  {name:<10} {kind:<12} missing={:<3} unique={}", col.missing_count(), col.n_unique());
}
let report = dsml::data::doctor::diagnose(&df, Some("churned"));
println!("\n{}", report.render());
println!("leakage check: {:?}", dsml::data::leakage::target_leakage(&df, "churned", 0.95));
'''),
    md("""## 2. Schemas
A `Schema` can be inferred from a trusted file, saved as JSON and then used to validate new data
before training or prediction."""),
    rs(r'''
use dsml::data::{read_csv_str, CsvOptions, ColumnRule, Schema};

let schema = Schema::new(vec![
    ColumnRule::numeric("age").range(0.0, 120.0),
    ColumnRule::numeric("income").not_null(),
    ColumnRule::categorical("plan").allowed(&["basic", "pro", "enterprise"]),
]);
let good = read_csv_str("age,income,plan\n34,52000,pro\n61,48000,basic\n", &CsvOptions::default())?;
let bad = read_csv_str("age,income,plan\n-3,52000,gold\n200,NA,basic\n", &CsvOptions::default())?;
println!("good batch violations: {:?}", schema.violations(&good));
println!("bad batch violations:");
for v in schema.violations(&bad) { println!("  - {v}"); }
println!("schema as JSON: {}", schema.to_json());
'''),
    md("""## 3. Writing Parquet and Arrow from Rust, reading them with pyarrow
DSML's Parquet and Arrow IPC readers and writers are written in plain Rust. The files are standard
and other tools read them."""),
    rs(r'''
use dsml::data::{read_csv, CsvOptions};
use dsml::data::parquet::{write_parquet_file, read_parquet_file, ParquetCodec};
use dsml::data::arrow_ipc::{write_arrow_file, read_arrow_file};

let df = read_csv(".nbdata/customers.csv", &CsvOptions::default())?;
// equality that treats two missing values (NaN) as equal
let same = |a: &dsml::data::DataFrame, b: &dsml::data::DataFrame| a.names() == b.names()
    && a.columns().iter().zip(b.columns()).all(|(x, y)| match (x.as_numeric(), y.as_numeric()) {
        (Some(u), Some(v)) => u.len() == v.len() && u.iter().zip(v).all(|(p, q)| p == q || (p.is_nan() && q.is_nan())),
        _ => x == y,
    });
for (codec, name) in [(ParquetCodec::Uncompressed, "plain"), (ParquetCodec::Snappy, "snappy"), (ParquetCodec::Gzip, "gzip")] {
    let path = format!(".nbdata/customers_{name}.parquet");
    write_parquet_file(&df, &path, codec)?;
    let back = read_parquet_file(&path)?;
    println!("{path:<36} {:>6} bytes, round trip equal: {}", std::fs::metadata(&path)?.len(), same(&back, &df));
}
write_arrow_file(&df, ".nbdata/customers.arrow")?;
println!("arrow round trip equal: {}", same(&read_arrow_file(".nbdata/customers.arrow")?, &df));
'''),
    py(r'''
try:
    import pyarrow.parquet as pq, pyarrow.feather as feather
    t = pq.read_table(".nbdata/customers_snappy.parquet")
    print(t.schema)
    print(t.slice(0, 3).to_pydict())
    print("arrow file rows:", feather.read_table(".nbdata/customers.arrow").num_rows)
except ImportError:
    print("pyarrow not installed; skipped")
'''),
    md("""## 4. Reading ORC and HDF5 written by other tools
ORC files written by pyarrow and HDF5 files written by h5py are read by DSML (both readers are pure
Rust; writers for these two formats are not implemented)."""),
    py(r'''
have = {}
try:
    import pyarrow as pa, pyarrow.orc as orc
    orc.write_table(pa.table({"x": np.arange(10, dtype=np.int64), "y": np.linspace(0, 1, 10),
                              "label": [f"row{i}" for i in range(10)]}), ".nbdata/sample.orc")
    have["orc"] = True
except ImportError:
    print("pyarrow not installed: ORC part skipped")
try:
    import h5py
    with h5py.File(".nbdata/sample.h5", "w") as f:
        f.create_dataset("features", data=rng.normal(size=(6, 3)))
        f.create_group("meta").create_dataset("ids", data=np.arange(6, dtype=np.int32))
        np.save(".nbdata/features.npy", f["features"][:])
    have["h5"] = True
except ImportError:
    print("h5py not installed: HDF5 part skipped")
print("written:", have)
'''),
    rs(r'''
use dsml::data::{read_orc_file, Hdf5File};

if std::path::Path::new(".nbdata/sample.orc").exists() {
    let df = read_orc_file(".nbdata/sample.orc")?;
    println!("ORC: {:?}, first rows: {:?}", df.names(), df.head(3).columns());
}
if std::path::Path::new(".nbdata/sample.h5").exists() {
    let f = Hdf5File::open(".nbdata/sample.h5")?;
    println!("HDF5 datasets: {:?}", f.datasets()?);
    let feats = f.read("features")?;
    println!("features: shape {:?}, dtype {}", feats.shape, feats.dtype);
    println!("meta/ids: {:?}", f.read("meta/ids")?.data);
    nb::emit("h5_features", &feats.data);
}
'''),
    py(r'''
if "h5_features" in rs:
    print("identical to h5py:", np.array_equal(np.array(rs["h5_features"]).reshape(6, 3), np.load(".nbdata/features.npy")))
'''),
    md("""## 5. Splitting and resampling
Stratified, group and temporal splits, plus SMOTE for imbalanced classes."""),
    rs(r'''
use dsml::core::Rng;
use dsml::data::resample::smote;

let (x, y) = dsml::data::datasets::make_classification(300, 4, 3, 2, 1.0, 9);
// keep only 10% of class 1 to make the data imbalanced
let keep: Vec<usize> = (0..y.len()).filter(|&i| y[i] == 0.0 || i % 10 == 0).collect();
let (x, y) = (x.select_rows(&keep), keep.iter().map(|&i| y[i]).collect::<Vec<_>>());
let count = |y: &[f64], c: f64| y.iter().filter(|&&v| v == c).count();
println!("before SMOTE: class 0 = {}, class 1 = {}", count(&y, 0.0), count(&y, 1.0));
let (xs, ys) = smote(&x, &y, 5, &mut Rng::new(0))?;
println!("after SMOTE:  class 0 = {}, class 1 = {}", count(&ys, 0.0), count(&ys, 1.0));
let s = dsml::data::split::temporal_split(&xs, &ys, 0.2)?;
println!("temporal split: {} train rows, {} test rows (test rows come last)", s.x_train.nrows(), s.x_test.nrows());
'''),
]

main("03_data", "Data loading, quality and file formats",
     """`dsml::data`: CSV and JSON Lines, a typed DataFrame, the data doctor, schemas, leakage checks,
Parquet, Arrow IPC, ORC and HDF5, plus splitting and resampling.""", cells)
