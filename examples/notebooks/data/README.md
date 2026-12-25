# Datasets

Small, real datasets used by the notebooks. `../_gen/make_data.py` produced these files from the sources below. Some were shortened or had columns renamed; the notebooks describe what the columns mean.

## Tables

| File | What it is | Source |
|---|---|---|
| `iris.csv` | Iris flowers (Fisher, 1936) | [UCI](https://archive.ics.uci.edu/dataset/53/iris), via scikit-learn |
| `wine.csv` | Chemical analysis of wines (Forina et al.) | [UCI](https://archive.ics.uci.edu/dataset/109/wine), via scikit-learn |
| `breast_cancer.csv` | Breast Cancer Wisconsin, Diagnostic (Wolberg, Street, Mangasarian) | [UCI](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), via scikit-learn |
| `digits.csv` | Handwritten digits (Alpaydin, Kaynak) | [UCI](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), via scikit-learn |
| `diabetes.csv` | Diabetes progression (Efron, Hastie, Johnstone, Tibshirani, 2004) | via scikit-learn |
| `linnerud.csv` | Exercise and body measurements (Linnerud) | via scikit-learn |
| `engel.csv` | Household food spending (Engel, 1857) | statsmodels |
| `stackloss.csv` | Ammonia plant (Brownlee, 1965) | statsmodels |
| `longley.csv` | US economy, 1947–1962 (Longley, 1967) | statsmodels |
| `statecrime.csv` | US state crime rates, 2009 | statsmodels |
| `strikes.csv` | Length of US strikes (Kennan, 1985) | statsmodels |
| `randhie.csv` | RAND Health Insurance Experiment; 4,000 sampled rows | statsmodels |
| `anes96.csv` | American National Election Study 1996 | statsmodels |
| `modechoice.csv` | Travel choice between Sydney and Melbourne (Greene) | statsmodels |
| `macrodata.csv` | US macroeconomic series, 1959–2009 (Federal Reserve) | statsmodels |
| `nile.csv` | Flow of the Nile at Aswan, 1871–1970 | statsmodels |
| `sunspots.csv` | Yearly sunspot activity, 1700–2008 | statsmodels |
| `elnino.csv` | Pacific sea-surface temperature, 1950–2010 (NOAA) | statsmodels |
| `co2.csv` | CO₂ at Mauna Loa, 1958–2001 (Keeling, Whorf) | statsmodels |

The UCI datasets are under CC BY 4.0. [statsmodels](https://www.statsmodels.org/stable/datasets/index.html) lists the tables taken from it as public domain. Its datasets whose authors retain their rights are not used here.

## Networks

| File | What it is | Source |
|---|---|---|
| `karate_edges.csv`, `karate_nodes.csv` | Zachary's karate club (1977) | networkx |
| `lesmis_nodes.csv`, `lesmis_edges.csv` | Characters of *Les Misérables* (Knuth, *The Stanford GraphBase*, 1993) | networkx |

## Photos

All come from [`skimage.data`](https://scikit-image.org/docs/stable/api/skimage.data.html). Some were reduced in size.

| File | What it is | Rights |
|---|---|---|
| `coins.png` | Greek coins from Pompeii, Brooklyn Museum | no known copyright restrictions |
| `camera.png` | Camera operator, Lav Varshney | CC0 |
| `cat.png` | Chelsea, Stéfan van der Walt | CC0 |
| `retina.png` | Human retina, Mikael Häggström | CC0 |
| `cell.png` | Living cell under a phase microscope | CC0 |
| `brick.png`, `grass.png`, `gravel.png` | Surface textures | CC0 |

## Text

| File | What it is | Rights |
|---|---|---|
| `sms_spam.tsv` | [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (T. A. Almeida and J. M. Gómez Hidalgo, 2011) | CC BY 4.0 |
| `alice.txt` | Lewis Carroll, *Alice's Adventures in Wonderland* ([Project Gutenberg #11](https://www.gutenberg.org/ebooks/11)), without the Gutenberg header and footer | public domain in the US |

The SMS messages are real and were published by their collectors for research. Some contain phone numbers or rude words.

## Speech

`speech/` holds 240 recordings from the [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset) (Zohar Jackson and contributors): the digits 0–9 spoken by Jackson, Theo and Nicolas, takes 0–7 each. Licence: **CC BY-SA 4.0**. If you share changed versions of these recordings, use the same licence.
