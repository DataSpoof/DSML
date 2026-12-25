"""Rebuild ../data from public sources.

    python make_data.py [--downloads DIR]

Tables, graphs and photos come from datasets bundled with scikit-learn, statsmodels, networkx
and scikit-image, so nothing is downloaded for them. The text and speech files need the
originals in DIR (see ../data/README.md for the links):

    DIR/dl_sms/SMSSpamCollection   DIR/dl_alice/pg11.txt   DIR/dl_fsdd/*.wav
"""
import os
import shutil
import sys

import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def csv(name, df):
    df.to_csv(os.path.join(OUT, name + ".csv"), index=False, lineterminator="\n")
    print("%-16s %s" % (name, df.shape))


def text(name, s):
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as f:
        f.write(s)


def tables():
    import statsmodels.api as sm
    from sklearn import datasets as d

    iris = d.load_iris()
    df = pd.DataFrame(iris.data, columns=["sepal_length", "sepal_width", "petal_length", "petal_width"])
    csv("iris", df.assign(species=iris.target_names[iris.target]))
    wine = d.load_wine()
    df = pd.DataFrame(wine.data, columns=[c.replace("/", "_") for c in wine.feature_names])
    csv("wine", df.assign(cultivar=["cultivar_%d" % (t + 1) for t in wine.target]))
    bc = d.load_breast_cancer()
    df = pd.DataFrame(bc.data, columns=[c.replace(" ", "_") for c in bc.feature_names])
    csv("breast_cancer", df.assign(diagnosis=bc.target_names[bc.target]))
    dia = d.load_diabetes(scaled=False)
    names = ["age", "sex", "bmi", "blood_pressure", "cholesterol", "ldl", "hdl", "chol_hdl_ratio", "log_triglycerides", "glucose"]
    csv("diabetes", pd.DataFrame(dia.data, columns=names).assign(progression=dia.target))
    dig = d.load_digits()
    csv("digits", pd.DataFrame(dig.data.astype(int), columns=["p%d" % i for i in range(64)]).assign(digit=dig.target))
    lin = d.load_linnerud()
    df = pd.DataFrame(np.hstack([lin.data, lin.target]).astype(int), columns=["chinups", "situps", "jumps", "weight", "waist", "pulse"])
    csv("linnerud", df)

    load = lambda n: getattr(sm.datasets, n).load_pandas().data
    csv("engel", load("engel").round(2))
    df = load("stackloss")
    df.columns = ["stack_loss", "air_flow", "water_temp", "acid_conc"]
    csv("stackloss", df)
    df = load("longley")
    df.columns = ["employed", "gnp_deflator", "gnp", "unemployed", "armed_forces", "population", "year"]
    csv("longley", df)
    csv("statecrime", load("statecrime").reset_index())
    csv("strikes", load("strikes"))
    csv("randhie", load("randhie").sample(4000, random_state=0).round(4))
    df = load("anes96").drop(columns=["logpopul"])
    df["vote"] = np.where(df["vote"] == 1, "Dole", "Clinton")
    csv("anes96", df.astype({c: int for c in df.columns if c != "vote"}))
    csv("macrodata", load("macrodata"))
    csv("nile", load("nile").astype(int))
    csv("sunspots", load("sunspots").astype({"YEAR": int}).rename(columns=str.lower))
    el = load("elnino")
    csv("elnino", el.astype({"YEAR": int}).rename(columns=str.lower))
    co2 = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().interpolate()
    csv("co2", pd.DataFrame({"month": co2.index.strftime("%Y-%m"), "co2": co2.round(2).values}))
    mode = load("modechoice")
    csv("modechoice", mode.astype(int))


def graphs():
    import networkx as nx

    g = nx.karate_club_graph()
    csv("karate_edges", pd.DataFrame([(u, v) for u, v in g.edges()], columns=["a", "b"]))
    csv("karate_nodes", pd.DataFrame([(n, d["club"]) for n, d in g.nodes(data=True)], columns=["member", "club"]))
    g = nx.les_miserables_graph()
    ids = {n: i for i, n in enumerate(sorted(g))}
    csv("lesmis_nodes", pd.DataFrame(sorted(ids.items(), key=lambda t: t[1]), columns=["name", "id"])[["id", "name"]])
    csv("lesmis_edges", pd.DataFrame(sorted((ids[u], ids[v], d["weight"]) for u, v, d in g.edges(data=True)), columns=["a", "b", "scenes"]))


def photos():
    from skimage import data, io, transform

    def save(name, img, scale=1.0):
        img = img / 255.0 if img.dtype != bool else img.astype(float)
        if scale != 1.0:
            shape = (round(img.shape[0] * scale), round(img.shape[1] * scale)) + img.shape[2:]
            img = transform.resize(img, shape, anti_aliasing=True)
        io.imsave(os.path.join(OUT, name + ".png"), (img * 255).round().astype(np.uint8), check_contrast=False)
        print("%-16s %s" % (name, img.shape))

    save("coins", data.coins())
    save("camera", data.camera(), 0.5)
    save("cat", data.chelsea(), 0.6)
    save("retina", data.retina(), 0.18)
    cell = data.cell()
    save("cell", cell, 0.4)
    for n in ("brick", "grass", "gravel"):
        save(n, getattr(data, n)(), 0.5)


def downloads(src):
    raw = open(src + "/dl_sms/SMSSpamCollection", encoding="utf-8").read().splitlines()
    text("sms_spam.tsv", "\n".join(raw) + "\n")
    book = open(src + "/dl_alice/pg11.txt", encoding="utf-8-sig").read().replace("\r\n", "\n")
    start = book.index("*** START OF")
    book = book[book.index("\n", start): book.index("*** END OF")]
    book = book[book.index("Down the Rabbit-Hole\n\n\nAlice was") if "Down the Rabbit-Hole\n\n\nAlice was" in book else book.index("Alice was beginning"):]
    for a, b in (("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2014", "--"), ("_", "")):
        book = book.replace(a, b)
    text("alice.txt", book.strip() + "\n")
    os.makedirs(os.path.join(OUT, "speech"), exist_ok=True)
    for f in sorted(os.listdir(src + "/dl_fsdd")):
        if f.endswith(".wav"):
            shutil.copy(os.path.join(src, "dl_fsdd", f), os.path.join(OUT, "speech", f))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tables()
    graphs()
    photos()
    if "--downloads" in sys.argv:
        downloads(sys.argv[sys.argv.index("--downloads") + 1])
