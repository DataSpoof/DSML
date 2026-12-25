# Learn DSML one algorithm at a time

@N@ notebooks, one for each algorithm. Every notebook follows the same plan:

1. **What it is**, in plain words, and when to use it or not
2. **Real data**: patients, wines, strikes, sunspots, text messages, voices, photos
3. **Working Rust code** with DSML, and what the result means
4. **A picture** of the result
5. **Settings that matter**, and small tasks to try yourself

The notebooks are saved with their results, so you can read them on GitHub without installing anything.

## Run them yourself

You need [Rust](https://rustup.rs) and Python 3.9 or newer:

```sh
git clone https://github.com/DataSpoof/DSML
cd DSML
pip install notebook matplotlib numpy pandas
jupyter notebook examples/notebooks
```

The code cells that start with `%%rust` are compiled against the DSML code in this repository. The first one takes about a minute; later ones take a second or two. `nb::emit("name", &value)` hands a result over to Python for plotting. Most notebooks finish within seconds. The neural networks for text, images and speech need one to three minutes.

All data is in [`data/`](data/README.md) (4 MB), with sources and licences. Nothing is downloaded while you work.

Three things to know:

- **The datasets are small**, so that everything runs on a laptop. Scores on small test sets vary by a few points with the split.
- **Reinforcement learning** needs a world to act in rather than a dataset. Those notebooks use a map made from a real photo, spam rates from real messages, or a standard simulator, and say which.
- **Some vision notebooks** learn from outlines that a classical method drew, not from outlines drawn by hand. They say so too.

## Where to start
