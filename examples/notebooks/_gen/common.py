"""Template shared by every example notebook, plus the registry the spec files fill in."""

BOOKS = []  # one dict per notebook, in reading order

DOMAINS = {
    "01_regression": "Regression: predict a number",
    "02_classification": "Classification: predict a category",
    "03_ensembles_and_meta": "Combining and wrapping models",
    "04_clustering": "Clustering: find groups without labels",
    "05_dimensionality_reduction": "Dimensionality reduction and manifold learning",
    "06_anomaly_detection": "Anomaly detection",
    "07_preprocessing": "Preprocessing and feature engineering",
    "08_feature_selection": "Feature selection",
    "09_model_selection": "Model selection and AutoML",
    "10_explainability": "Explaining and monitoring models",
    "11_time_series": "Time series",
    "12_text": "Text and natural language",
    "13_language_models": "Language models",
    "14_deep_learning": "Deep learning building blocks",
    "15_vision": "Computer vision",
    "16_audio": "Audio and speech",
    "17_generative": "Generative models",
    "18_reinforcement_learning": "Reinforcement learning",
    "19_graphs": "Graphs and networks",
    "20_probabilistic": "Probabilistic models",
    "21_multimodal": "Multimodal learning",
    "22_compression_and_distributed": "Model compression and distributed training",
    "23_statistics": "Statistics and numerical methods",
}

SETUP = """import sys
sys.path.insert(0, "../../../notebooks")  # the folder with dsml_nb.py, which adds the %%rust magic
%load_ext dsml_nb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
plt.rcParams.update({"figure.figsize": (7, 3.6), "figure.dpi": 72, "axes.spines.top": False, "axes.spines.right": False})"""


def table(name, note):
    return ('df = pd.read_csv("../data/%s.csv")\nprint(df.shape)\ndf.head()' % name, note)


def photo(name, note):
    return ('img = plt.imread("../data/%s.png")\nprint(img.shape)\nplt.figure(figsize=(4, 3.4)); plt.imshow(img, cmap="gray"); plt.axis("off"); plt.show()' % name, note)


# name -> (preview code, description). Sources and licences are listed in ../data/README.md.
DATA = {
    "diabetes": table("diabetes", "**Diabetes study** (Efron et al., 2004). 442 patients, ten measurements such as body-mass index, blood pressure and blood tests, and `progression`: how far the disease advanced one year later."),
    "iris": table("iris", "**Iris** (Fisher, 1936). Petal and sepal sizes in centimetres for 150 flowers of three species."),
    "wine": table("wine", "**Wine recognition** (UCI). Thirteen chemical measurements of 178 Italian wines made from three grape cultivars."),
    "breast_cancer": table("breast_cancer", "**Breast Cancer Wisconsin** (UCI). Thirty measurements of cell nuclei from 569 biopsies, each diagnosed as malignant or benign."),
    "digits": table("digits", "**Handwritten digits** (UCI). 1,797 digits written by real people, scanned to 8×8 pixels (`p0`…`p63`, ink from 0 to 16)."),
    "linnerud": table("linnerud", "**Linnerud fitness data** (1975). Three exercises and three body measurements for 20 men at a fitness club."),
    "engel": table("engel", "**Engel's household budgets** (1857). Yearly income and food spending of 235 Belgian working-class families."),
    "stackloss": table("stackloss", "**Stack loss** (Brownlee, 1965). 21 days in a chemical plant: air flow, cooling-water temperature, acid concentration, and the ammonia lost through the stack. Several days are known outliers, which makes it the classic test for robust methods."),
    "longley": table("longley", "**Longley's US economy data** (1967). 16 years of economic indicators that nearly move in lockstep, so ordinary regression coefficients are unstable."),
    "statecrime": table("statecrime", "**US state crime data** (2009). Violent-crime and murder rates for the 50 states and Washington DC, with education, poverty and urbanisation figures."),
    "strikes": table("strikes", "**US strikes** (Kennan, 1985). The length in days of 62 strikes in US manufacturing, with a measure of unexpected industrial production."),
    "randhie": table("randhie", "**RAND Health Insurance Experiment** (1974–1982). A sample of 4,000 person-years. `mdvis` is the number of doctor visits; the other columns describe the insurance plan (`lncoins`, `idp`, `lpi`, `fmde`) and the person's health."),
    "anes96": table("anes96", "**American National Election Study 1996.** 944 voters: TV news habits, political self-placement from 1 (liberal) to 7 (conservative), party identification, age, education, income, and whom they voted for."),
    "macrodata": table("macrodata", "**US macroeconomic data.** Quarterly figures from 1959 to 2009: GDP, consumption, inflation, unemployment and more."),
    "nile": table("nile", "**River Nile flow.** Yearly volume at Aswan from 1871 to 1970. The flow dropped around 1898."),
    "sunspots": table("sunspots", "**Sunspots.** Average yearly sunspot activity from 1700 to 2008. The Sun follows a cycle of roughly 11 years."),
    "elnino": table("elnino", "**El Niño.** Monthly sea-surface temperature (°C) in the tropical Pacific, 1950–2010."),
    "co2": table("co2", "**Atmospheric CO₂ at Mauna Loa** (Keeling). Monthly average concentration in parts per million, 1958–2001."),
    "modechoice": table("modechoice", "**Travel mode choice** (Greene). 210 travellers between Sydney and Melbourne each chose among air (1), train (2), bus (3) and car (4). `choice` is 1 for the option taken; the other columns are waiting time, cost, travel time and household income."),
    "karate": ('df = pd.read_csv("../data/karate_edges.csv")\nprint(df.shape)\nprint(pd.read_csv("../data/karate_nodes.csv").club.value_counts())\ndf.head()', "**Zachary's karate club** (1977). Friendships among 34 members of a real club that split in two after a dispute between the instructor (Mr. Hi, member 0) and the president (Officer, member 33)."),
    "lesmis": ('names = pd.read_csv("../data/lesmis_nodes.csv").name\ndf = pd.read_csv("../data/lesmis_edges.csv")\nprint(len(names), "characters,", len(df), "links")\ndf.assign(a=names[df.a].values, b=names[df.b].values).sort_values("scenes", ascending=False).head()', "**Les Misérables** (compiled by Donald Knuth). 77 characters of Victor Hugo's novel, linked when they appear in the same chapter; `scenes` counts how often."),
    "sms": ('df = pd.read_csv("../data/sms_spam.tsv", sep="\\t", names=["label", "text"], quoting=3)\nprint(df.label.value_counts())\ndf.head()', "**SMS Spam Collection** (Almeida & Gómez Hidalgo, UCI). 5,574 real text messages labelled `ham` (wanted) or `spam`."),
    "alice": ('book = open("../data/alice.txt", encoding="utf-8").read()\nprint(len(book), "characters,", len(book.split()), "words")\nprint(book[23:420])', "***Alice's Adventures in Wonderland*** (Lewis Carroll, 1865), from Project Gutenberg."),
    "speech": ('import os, wave\nfiles = sorted(os.listdir("../data/speech"))\nprint(len(files), "recordings, for example", files[:3])\nw = wave.open("../data/speech/7_jackson_0.wav")\nsound = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16) / 32768\nplt.plot(np.arange(len(sound)) / w.getframerate(), sound); plt.xlabel("seconds"); plt.title("Jackson says \\"seven\\""); plt.show()', "**Free Spoken Digit Dataset.** Real recordings at 8 kHz of three people saying the digits 0–9. The file name is `digit_speaker_take.wav`."),
    "coins": photo("coins", "**Coins from Pompeii.** A museum photo of 24 ancient coins on an unevenly lit background (Brooklyn Museum)."),
    "camera": photo("camera", "**Camera operator.** A grey-scale photo with sharp edges and smooth sky (Lav Varshney, CC0)."),
    "cat": photo("cat", "**Chelsea the cat.** A colour photo with fine fur texture (Stéfan van der Walt, CC0)."),
    "retina": photo("retina", "**Human retina.** A medical photo of the back of a healthy eye; the blood vessels are the thin dark lines (Mikael Häggström, CC0)."),
    "cell": photo("cell", "**A living cell** seen through a quantitative-phase microscope (CC0). The background has faint bands that confuse simple thresholds."),
    "textures": ('fig, ax = plt.subplots(1, 3, figsize=(9, 3))\nfor a, n in zip(ax, ["brick", "grass", "gravel"]):\n    a.imshow(plt.imread(f"../data/{n}.png"), cmap="gray"); a.set_title(n); a.axis("off")\nplt.show()', "**Surface textures.** Photos of brick, grass and gravel (CC0)."),
    "simulator": (None, "**A simulator, not a dataset.** Reinforcement learning learns by acting and seeing what happens, so there is no table of examples to load. This notebook uses a standard physics benchmark that ships with DSML; every experience the agent learns from is generated while it runs."),
}


def fill(s, **kw):
    for k, v in kw.items():
        s = s.replace("@" + k + "@", str(v))
    return s


def md(s):
    return ("md", s.strip())


def py(s):
    return ("py", s.strip("\n"))


def rs(s):
    return ("rs", s.strip("\n"))


def book(domain, slug, title, api, what, good, bad, data, cells, tries, settings=None):
    """Register one notebook. `data` is a key (or keys) of DATA; `settings` is [(name, meaning)]."""
    assert domain in DOMAINS, domain
    keys = data.split() if isinstance(data, str) else list(data)
    assert all(b["path"] != domain + "/" + slug for b in BOOKS), slug
    out = [md("# %s\n\n%s\n\n**Use it when** %s\n\n**Think twice when** %s\n\nDSML API: `%s`" % (title, what.strip(), good, bad, api)),
           py(SETUP), md("## The data\n\n" + "\n\n".join(DATA[k][1] for k in keys))]
    out += [py(DATA[k][0]) for k in keys if DATA[k][0]]
    out += cells
    if settings:
        out.append(md("## Settings that matter\n\n| Setting | What it does |\n|---|---|\n" + "\n".join("| `%s` | %s |" % s for s in settings)))
    out.append(md("## Try it yourself\n\n" + "\n".join("%d. %s" % (i + 1, t) for i, t in enumerate(tries))))
    BOOKS.append({"path": domain + "/" + slug, "domain": domain, "title": title, "data": keys, "cells": out, "what": what})


# ---- reusable cells -------------------------------------------------------------------------
LOAD = '''let df = read_csv("../data/@DS@.csv", &CsvOptions::default())?;
@SEL@let (features, y, @CLS@) = df.split_target("@TARGET@")?;
let x = features.to_matrix(@COLS@)?;
'''
USES = "use dsml::prelude::*;\nuse dsml::data::csv::{read_csv, CsvOptions};\n"


def cols(c):
    return "None" if not c else "Some(&[%s])" % ", ".join('"%s"' % v for v in c)


def load(ds, target, columns=None, classes=False):
    return fill(LOAD, DS=ds, TARGET=target, COLS=cols(columns), CLS="classes" if classes else "_", SEL="")


def params(p):
    if not p:
        return "Params::new()"
    lit = lambda v: '"%s"' % v if isinstance(v, str) else str(v).lower() if isinstance(v, bool) else repr(v)
    return "params!{%s}" % ", ".join('"%s" => %s' % (k, lit(v)) for k, v in p.items())


def make(name, p, scale):
    e = 'dsml::make_estimator("%s", &%s)?' % (name, params(p))
    if scale:
        return 'Pipeline::new(%s)\n    .step("scale", Box::new(dsml::learn::preprocessing::StandardScaler::new()))' % e
    return e


SWEEP = '''
@LOAD@let values = [@VALUES@];
let mut scores = vec![];
for v in values {
    let model = @MAKE@;
    let cv = cross_val_score(@REF@, &x, &y, 5, "@METRIC@")?;
    let mean = cv.iter().sum::<f64>() / cv.len() as f64;
    println!("@PARAM@ = {v:<8} 5-fold @LABEL@ {mean:.3}");
    scores.push(mean);
}
nb::emit("values", &values.map(|v| v.to_string()));
nb::emit("scores", &scores);
'''
SWEEP_PLOT = '''
plt.plot(rs["values"], rs["scores"], "o-")
plt.xlabel("@PARAM@"); plt.ylabel("5-fold @LABEL@"); plt.title("Effect of @PARAM@"); plt.tight_layout(); plt.show()
'''


def sweep(name, ds, target, columns, p, scale, param, values, metric, label):
    q = {k: v for k, v in p.items() if k != param}
    mk = make(name, q, scale)
    inner = params(q)
    new = "params!{%s}" % ", ".join(([inner[8:-1]] if q else []) + ['"%s" => v' % param])
    mk = mk.replace(inner, new)
    lit = ", ".join('"%s"' % v if isinstance(v, str) else str(v).lower() if isinstance(v, bool) else repr(v) for v in values)
    return [
        md("## How much does `%s` matter?\n\nCross-validation trains on four fifths of the data and scores the remaining fifth, five times over. That gives a fairer picture than one split." % param),
        rs(USES + fill(SWEEP, LOAD=load(ds, target, columns), VALUES=lit, MAKE=mk, REF="&model" if scale else "model.as_ref()", METRIC=metric, LABEL=label, PARAM=param)),
        py(fill(SWEEP_PLOT, PARAM=param, LABEL=label)),
    ]
