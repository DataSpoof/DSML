# Learn DSML one algorithm at a time

245 notebooks, one for each algorithm. Every notebook follows the same plan:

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

| I want to | Start here | Then try |
|---|---|---|
| Predict a number | [Ridge regression](01_regression/ridge.ipynb) | [Random forest regression](01_regression/random_forest_regression.ipynb) |
| Predict a category | [Logistic regression](02_classification/logistic_regression.ipynb) | [Histogram gradient boosting classifier](02_classification/hist_gradient_boosting_classifier.ipynb) |
| Find groups without labels | [k-means](04_clustering/kmeans.ipynb) | [DBSCAN](04_clustering/dbscan.ipynb) |
| Forecast a time series | [Holt–Winters exponential smoothing](11_time_series/holt_winters.ipynb) | [ARIMA](11_time_series/arima.ipynb) |
| Work with text | [TF-IDF](12_text/tfidf.ipynb) | [GPT (transformer language model)](13_language_models/gpt_transformer.ipynb) |
| Work with images | [Connected components](15_vision/connected_components.ipynb) | [Convolutional neural network (CNN)](15_vision/convolutional_neural_network.ipynb) |
| Learn how neural networks work | [A neural network and its training loop](14_deep_learning/neural_network_from_layers.ipynb) | [Attention](14_deep_learning/attention.ipynb) |

## All notebooks

- [Regression: predict a number](#01_regression) (24)
- [Classification: predict a category](#02_classification) (22)
- [Combining and wrapping models](#03_ensembles_and_meta) (8)
- [Clustering: find groups without labels](#04_clustering) (11)
- [Dimensionality reduction and manifold learning](#05_dimensionality_reduction) (11)
- [Anomaly detection](#06_anomaly_detection) (4)
- [Preprocessing and feature engineering](#07_preprocessing) (16)
- [Feature selection](#08_feature_selection) (6)
- [Model selection and AutoML](#09_model_selection) (8)
- [Explaining and monitoring models](#10_explainability) (6)
- [Time series](#11_time_series) (10)
- [Text and natural language](#12_text) (16)
- [Language models](#13_language_models) (11)
- [Deep learning building blocks](#14_deep_learning) (15)
- [Computer vision](#15_vision) (14)
- [Audio and speech](#16_audio) (6)
- [Generative models](#17_generative) (4)
- [Reinforcement learning](#18_reinforcement_learning) (14)
- [Graphs and networks](#19_graphs) (16)
- [Probabilistic models](#20_probabilistic) (7)
- [Multimodal learning](#21_multimodal) (3)
- [Model compression and distributed training](#22_compression_and_distributed) (5)
- [Statistics and numerical methods](#23_statistics) (8)

<a id="01_regression"></a>

### Regression: predict a number

| Notebook | What the method does | Data |
|---|---|---|
| [Linear regression](01_regression/linear_regression.ipynb) | Draws the straight line (or flat plane) that passes as close as possible to the data, by minimising the squared errors. | engel, diabetes |
| [Ridge regression](01_regression/ridge.ipynb) | Linear regression with a penalty on the *squared* size of the coefficients. | longley |
| [Lasso](01_regression/lasso.ipynb) | Linear regression with a penalty on the *absolute* size of the coefficients. | diabetes |
| [Elastic Net](01_regression/elastic_net.ipynb) | Blends the Ridge and Lasso penalties. | diabetes |
| [Bayesian ridge regression](01_regression/bayesian_ridge.ipynb) | Ridge regression that chooses its own penalty. | diabetes |
| [Huber regression](01_regression/huber_regression.ipynb) | Treats small errors like least squares and large errors more gently, so a few wild rows cannot drag the line away. | engel, stackloss |
| [Quantile regression](01_regression/quantile_regression.ipynb) | Predicts a chosen quantile instead of the average. | engel |
| [RANSAC](01_regression/ransac.ipynb) | Fits a line to a few random points, counts how many other points agree with it, repeats, and keeps the line with the most supporters. | engel, stackloss |
| [Theil–Sen regression](01_regression/theil_sen.ipynb) | Fits many lines through small random groups of points and takes the median of their slopes. | engel, stackloss |
| [Poisson regression](01_regression/poisson_regression.ipynb) | Regression for **counts**: 0, 1, 2, 3… It models the logarithm of the expected count, so predictions are never negative, and it expects larger counts to vary more. | randhie |
| [Gamma regression](01_regression/gamma_regression.ipynb) | Regression for **positive, skewed amounts** such as durations and costs. | strikes |
| [SGD regression](01_regression/sgd_regression.ipynb) | Learns a linear model one row at a time with **stochastic gradient descent**: predict, look at the error, nudge the coefficients, repeat. | diabetes |
| [Isotonic regression](01_regression/isotonic_regression.ipynb) | Fits the best curve that **only ever goes up** (or only down). | engel |
| [k-nearest-neighbours regression](01_regression/knn_regression.ipynb) | Predicts the average of the *k* most similar training rows. | engel, diabetes |
| [Decision tree regression](01_regression/decision_tree_regression.ipynb) | Asks a chain of yes/no questions ("is bmi above 27?") and answers with the average of the training rows that end up in the same leaf. | engel, diabetes |
| [Random forest regression](01_regression/random_forest_regression.ipynb) | Averages hundreds of deep trees. | diabetes |
| [Extra trees regression](01_regression/extra_trees_regression.ipynb) | Like a random forest, but the split points are drawn at random instead of searched for. | diabetes |
| [AdaBoost regression](01_regression/adaboost_regression.ipynb) | Trains small trees one after another. | diabetes |
| [Gradient boosting regression](01_regression/gradient_boosting_regression.ipynb) | Builds small trees in sequence, each one predicting the *errors* left by the trees before it. | diabetes |
| [Histogram gradient boosting regression](01_regression/hist_gradient_boosting_regression.ipynb) | Gradient boosting that first sorts every feature into at most 255 bins. | randhie |
| [Support vector regression](01_regression/svr.ipynb) | Fits a tube around the data and only pays for points outside it. | engel, diabetes |
| [Neural network regression (MLP)](01_regression/mlp_regression.ipynb) | A multi-layer perceptron: layers of simple units, each a weighted sum followed by a bend (ReLU). | diabetes |
| [Gaussian process regression](01_regression/gaussian_process_regression.ipynb) | Imagines every smooth curve that could explain the data and averages those that fit. | nile |
| [Bayesian linear regression](01_regression/bayesian_linear_regression.ipynb) | Linear regression that returns a *distribution* over lines instead of one line. | engel |

<a id="02_classification"></a>

### Classification: predict a category

| Notebook | What the method does | Data |
|---|---|---|
| [Logistic regression](02_classification/logistic_regression.ipynb) | Adds up weighted features and squeezes the sum into a probability between 0 and 1. | breast cancer |
| [SGD classifier](02_classification/sgd_classifier.ipynb) | A linear classifier trained one row at a time with stochastic gradient descent. | digits |
| [Linear support vector classifier](02_classification/linear_svc.ipynb) | Finds the straight boundary with the widest possible margin between the classes. | breast cancer |
| [Decision tree classifier](02_classification/decision_tree_classifier.ipynb) | Asks a chain of yes/no questions and answers with the majority class of the training rows that reached the same leaf. | iris |
| [Random forest classifier](02_classification/random_forest_classifier.ipynb) | Lets hundreds of trees vote. | wine |
| [Extra trees classifier](02_classification/extra_trees_classifier.ipynb) | A random forest whose split points are drawn at random instead of optimised. | digits |
| [AdaBoost classifier](02_classification/adaboost_classifier.ipynb) | Trains tiny trees (often a single question each) in sequence. | breast cancer |
| [Gradient boosting classifier](02_classification/gradient_boosting_classifier.ipynb) | Builds small trees in sequence, each one correcting the probabilities predicted by the trees before it. | wine |
| [Histogram gradient boosting classifier](02_classification/hist_gradient_boosting_classifier.ipynb) | Gradient boosting on binned features: every column is first reduced to at most 255 levels, which makes training fast enough for millions of rows. | digits |
| [k-nearest-neighbours classifier](02_classification/knn_classifier.ipynb) | Finds the *k* most similar training rows and lets them vote. | digits |
| [Nearest centroid](02_classification/nearest_centroid.ipynb) | Computes the average row of each class and assigns new rows to the closest average. | digits |
| [Gaussian naive Bayes](02_classification/gaussian_nb.ipynb) | Describes each feature in each class with a bell curve, assumes the features are independent, and combines them with Bayes' rule. | wine |
| [Multinomial naive Bayes](02_classification/multinomial_nb.ipynb) | Learns how often each word appears in each class, then multiplies the evidence of all words in a new message. | sms |
| [Complement naive Bayes](02_classification/complement_nb.ipynb) | A variant of multinomial naive Bayes that learns each class from *all the other classes*. | sms |
| [Bernoulli naive Bayes](02_classification/bernoulli_nb.ipynb) | Looks only at whether a word is present or absent. | sms |
| [Categorical naive Bayes](02_classification/categorical_nb.ipynb) | Naive Bayes for columns that hold categories coded as 0, 1, 2… It counts how often each category appears in each class. | anes96 |
| [Linear discriminant analysis](02_classification/linear_discriminant_analysis.ipynb) | Describes every class with a bell-shaped cloud of the *same* shape and draws the straight boundaries between them. | wine |
| [Quadratic discriminant analysis](02_classification/quadratic_discriminant_analysis.ipynb) | Like linear discriminant analysis, but every class has its own cloud shape, so the boundaries can curve. | wine |
| [Support vector classifier (SVC)](02_classification/svc.ipynb) | Finds the boundary with the widest margin. | digits |
| [Neural network classifier (MLP)](02_classification/mlp_classifier.ipynb) | A multi-layer perceptron: layers of weighted sums, each followed by a bend (ReLU), ending in one probability per class. | digits |
| [Label propagation](02_classification/label_propagation.ipynb) | Starts from a few labelled rows and lets the labels flow to similar unlabelled rows, step by step, until everything is labelled. | digits |
| [Label spreading](02_classification/label_spreading.ipynb) | Like label propagation, but softer: at every step each row keeps part of its original label and takes the rest from its neighbours. | digits |

<a id="03_ensembles_and_meta"></a>

### Combining and wrapping models

| Notebook | What the method does | Data |
|---|---|---|
| [Bagging](03_ensembles_and_meta/bagging.ipynb) | Trains many copies of one model, each on a random sample of the rows, and averages them. | breast cancer |
| [Voting ensemble](03_ensembles_and_meta/voting.ipynb) | Asks several *different* models and combines their answers: by majority (`hard`) or by averaging their probabilities (`soft`). | breast cancer |
| [Stacking](03_ensembles_and_meta/stacking.ipynb) | Like voting, but a final model *learns* how much to trust each member. | breast cancer |
| [Probability calibration](03_ensembles_and_meta/probability_calibration.ipynb) | Many classifiers rank cases well but report probabilities that are too bold or too timid. | breast cancer |
| [One-vs-rest](03_ensembles_and_meta/one_vs_rest.ipynb) | Turns any two-class model into a many-class model by training one "this class or not?" model per class and picking the most confident. | digits |
| [One-vs-one](03_ensembles_and_meta/one_vs_one.ipynb) | Turns any two-class model into a many-class model by training one model for *every pair* of classes and letting them vote. | digits |
| [Multi-output regression](03_ensembles_and_meta/multi_output_regression.ipynb) | Predicts several numbers at once by training one copy of a model per target. | linnerud |
| [Self-training](03_ensembles_and_meta/self_training.ipynb) | Trains on the few labelled rows, labels the unlabelled rows it is *sure* about, adds them to the training set, and repeats. | breast cancer |

<a id="04_clustering"></a>

### Clustering: find groups without labels

| Notebook | What the method does | Data |
|---|---|---|
| [k-means](04_clustering/kmeans.ipynb) | Places *k* centres, assigns every point to the nearest one, moves each centre to the middle of its points, and repeats until nothing changes. | wine |
| [Mini-batch k-means](04_clustering/minibatch_kmeans.ipynb) | k-means that updates its centres from small random batches instead of the full data. | digits |
| [DBSCAN](04_clustering/dbscan.ipynb) | Grows clusters through crowded areas: a point with enough neighbours within `eps` belongs to a cluster, and so do those neighbours. | iris |
| [HDBSCAN](04_clustering/hdbscan.ipynb) | DBSCAN at every radius at once. | iris |
| [OPTICS](04_clustering/optics.ipynb) | Walks through the data from dense area to dense area and records how far it had to reach for each point. | iris |
| [Mean shift](04_clustering/mean_shift.ipynb) | Lets every point climb towards the densest spot nearby. | iris |
| [Agglomerative (hierarchical) clustering](04_clustering/agglomerative_clustering.ipynb) | Starts with every point alone and keeps merging the two closest groups until the requested number remains. | wine |
| [Spectral clustering](04_clustering/spectral_clustering.ipynb) | Builds a graph that links similar points, then cuts the graph where the links are weakest. | wine |
| [BIRCH](04_clustering/birch.ipynb) | Reads the data once and compresses it into a tree of small summaries, then clusters the summaries. | wine |
| [Gaussian mixture model](04_clustering/gaussian_mixture.ipynb) | Assumes the data comes from several overlapping bell-shaped clouds and works out their positions, shapes and sizes. | iris |
| [Affinity propagation](04_clustering/affinity_propagation.ipynb) | Points send each other messages about who would make a good representative. | iris |

<a id="05_dimensionality_reduction"></a>

### Dimensionality reduction and manifold learning

| Notebook | What the method does | Data |
|---|---|---|
| [Principal component analysis (PCA)](05_dimensionality_reduction/pca.ipynb) | Finds the directions in which the data varies most and keeps only the first few. | digits |
| [Incremental PCA](05_dimensionality_reduction/incremental_pca.ipynb) | PCA that reads the data in batches and refines its answer, so the full table never has to fit in memory. | digits |
| [Truncated SVD (latent semantic analysis)](05_dimensionality_reduction/truncated_svd.ipynb) | Like PCA without centring the data first, so it suits word counts and other tables full of zeros. | sms |
| [Kernel PCA](05_dimensionality_reduction/kernel_pca.ipynb) | PCA after an implicit bend of space. | wine |
| [Independent component analysis (FastICA)](05_dimensionality_reduction/fast_ica.ipynb) | Un-mixes signals. | speech |
| [Non-negative matrix factorisation (NMF)](05_dimensionality_reduction/nmf.ipynb) | Explains each row as a sum of parts. | digits |
| [Factor analysis](05_dimensionality_reduction/factor_analysis.ipynb) | Explains many correlated measurements by a few hidden causes, and gives every measurement its own noise level. | anes96 |
| [t-SNE](05_dimensionality_reduction/tsne.ipynb) | Draws a map in which neighbours stay neighbours. | digits |
| [Isomap](05_dimensionality_reduction/isomap.ipynb) | Measures distance *along* the data, like walking on a hilly surface instead of flying straight, and draws a flat map that respects those walking distances. | digits |
| [Locally linear embedding (LLE)](05_dimensionality_reduction/locally_linear_embedding.ipynb) | Describes every point as a blend of its neighbours, then looks for a flat map in which the same blends still work. | digits |
| [Multidimensional scaling (MDS)](05_dimensionality_reduction/multidimensional_scaling.ipynb) | Takes only a table of distances and draws points whose distances match the table. | statecrime |

<a id="06_anomaly_detection"></a>

### Anomaly detection

| Notebook | What the method does | Data |
|---|---|---|
| [Isolation forest](06_anomaly_detection/isolation_forest.ipynb) | Cuts the data with random splits. | breast cancer |
| [Local outlier factor (LOF)](06_anomaly_detection/local_outlier_factor.ipynb) | Compares how crowded a point's surroundings are with how crowded its neighbours' surroundings are. | breast cancer |
| [Elliptic envelope](06_anomaly_detection/elliptic_envelope.ipynb) | Fits one robust bell-shaped cloud to the central part of the data and measures how far each point lies from it. | breast cancer |
| [One-class SVM](06_anomaly_detection/one_class_svm.ipynb) | Draws a tight, flexible border around the data. | breast cancer |

<a id="07_preprocessing"></a>

### Preprocessing and feature engineering

| Notebook | What the method does | Data |
|---|---|---|
| [Standard scaler](07_preprocessing/standard_scaler.ipynb) | Shifts every column to an average of 0 and rescales it to a spread of 1. | wine |
| [Min-max scaler](07_preprocessing/minmax_scaler.ipynb) | Squeezes every column into a fixed range, normally 0 to 1. | wine |
| [Max-abs scaler](07_preprocessing/maxabs_scaler.ipynb) | Divides every column by its largest absolute value. | wine |
| [Robust scaler](07_preprocessing/robust_scaler.ipynb) | Subtracts the median and divides by the range of the middle half of the data. | wine |
| [Normalizer](07_preprocessing/normalizer.ipynb) | Rescales every **row** (not column) to length 1, so only the *proportions* inside a row remain. | wine |
| [Power transformer](07_preprocessing/power_transformer.ipynb) | Bends every column with a power curve chosen so that the result looks as bell-shaped as possible, then standardises it. | wine |
| [Quantile transformer](07_preprocessing/quantile_transformer.ipynb) | Replaces every value by its rank: the smallest becomes 0, the largest 1, the median 0.5. | wine |
| [One-hot encoding](07_preprocessing/one_hot_encoder.ipynb) | Turns a column of categories into one yes/no column per category, so that a model does not think category 3 is "more" than category 1. | anes96 |
| [Ordinal encoding](07_preprocessing/ordinal_encoder.ipynb) | Gives every category a whole number. | karate |
| [Target encoding](07_preprocessing/target_encoder.ipynb) | Replaces each category by the average target of its rows, pulled towards the overall average when the category is rare. | randhie |
| [Simple imputation](07_preprocessing/simple_imputer.ipynb) | Fills every gap in a column with one value: the average, the median, the most common value or a constant. | wine |
| [k-nearest-neighbours imputation](07_preprocessing/knn_imputer.ipynb) | Fills a gap with the average of the most similar rows that do have the value. | wine |
| [Iterative imputation](07_preprocessing/iterative_imputer.ipynb) | Predicts each column with gaps from all the other columns, and repeats until the guesses settle. | wine |
| [Polynomial features](07_preprocessing/polynomial_features.ipynb) | Adds squares, cubes and products of the columns, so that a *straight-line* model can draw curves and use interactions. | engel |
| [Binning (KBinsDiscretizer)](07_preprocessing/kbins_discretizer.ipynb) | Cuts a numeric column into ranges and replaces each value by its bin. | sunspots |
| [SMOTE and resampling](07_preprocessing/smote.ipynb) | Balances rare classes by inventing new rows *between* existing neighbours of the rare class, instead of copying them. | breast cancer |

<a id="08_feature_selection"></a>

### Feature selection

| Notebook | What the method does | Data |
|---|---|---|
| [Variance threshold](08_feature_selection/variance_threshold.ipynb) | Drops columns that barely change. | breast cancer |
| [Select k best](08_feature_selection/select_k_best.ipynb) | Scores each column on its own against the target and keeps the *k* best. | breast cancer |
| [Recursive feature elimination (RFE)](08_feature_selection/recursive_feature_elimination.ipynb) | Trains a model, drops the least useful column, and repeats until the wanted number is left. | breast cancer |
| [RFE with cross-validation (RFECV)](08_feature_selection/rfe_with_cross_validation.ipynb) | Recursive feature elimination that also finds out *how many* columns to keep, by cross-validating every size. | breast cancer |
| [Select from model](08_feature_selection/select_from_model.ipynb) | Trains one model and keeps the columns it considers important enough. | breast cancer |
| [Sequential feature selection](08_feature_selection/sequential_feature_selection.ipynb) | Starts with nothing and adds the one column that improves the cross-validated score most, again and again (or starts with everything and removes). | breast cancer |

<a id="09_model_selection"></a>

### Model selection and AutoML

| Notebook | What the method does | Data |
|---|---|---|
| [Cross-validation](09_model_selection/cross_validation.ipynb) | Splits the data into *k* parts and lets each part be the test set once. | breast cancer |
| [Grid search](09_model_selection/grid_search.ipynb) | Tries every combination of the values you list and keeps the one with the best cross-validated score. | breast cancer |
| [Randomised search](09_model_selection/randomized_search.ipynb) | Draws random settings from ranges you define. | breast cancer |
| [Successive halving](09_model_selection/successive_halving.ipynb) | A tournament. | digits |
| [Bayesian optimisation](09_model_selection/bayesian_optimization.ipynb) | Builds a cheap statistical model of "settings → score" from the trials so far, and uses it to choose the next most promising trial. | diabetes |
| [Tree-structured Parzen estimator (TPE)](09_model_selection/tpe.ipynb) | Splits past trials into "good" and "bad", learns where good settings are common and bad ones rare, and samples there next. | diabetes |
| [Hyperband](09_model_selection/hyperband.ipynb) | Runs several knockout tournaments (see successive halving) that differ in how early they judge. | digits |
| [AutoML](09_model_selection/automl.ipynb) | Tries several model families, tunes each one within a time budget, ranks them on a leaderboard and can blend the best. | wine |

<a id="10_explainability"></a>

### Explaining and monitoring models

| Notebook | What the method does | Data |
|---|---|---|
| [Permutation importance](10_explainability/permutation_importance.ipynb) | Shuffles one column at a time and watches how much the score drops. | diabetes |
| [Shapley values](10_explainability/shap_values.ipynb) | Splits one prediction fairly among the features, with an idea from game theory: a feature's share is its average contribution over many orders of joining the team. | diabetes |
| [LIME](10_explainability/lime.ipynb) | Nudges one row in many small ways, watches the model's answers, and fits a simple linear model that is right *near that row*. | diabetes |
| [Partial dependence and ICE curves](10_explainability/partial_dependence.ipynb) | Moves one feature through its range while everything else stays put, and draws the average prediction. | diabetes |
| [Counterfactual explanations](10_explainability/counterfactuals.ipynb) | Answers "what would have to be different for the decision to change?" by looking for a small change that flips the prediction. | anes96 |
| [Drift detection](10_explainability/drift_detection.ipynb) | Compares today's data with the data a model was trained on and warns when a column no longer looks the same, before accuracy quietly decays. | macrodata |

<a id="11_time_series"></a>

### Time series

| Notebook | What the method does | Data |
|---|---|---|
| [Seasonal decomposition](11_time_series/seasonal_decomposition.ipynb) | Splits a series into a slow **trend**, a repeating **season** and whatever is **left over**. | co2 |
| [Autocorrelation (ACF and PACF)](11_time_series/acf_pacf.ipynb) | Measures how strongly a series resembles itself some steps earlier. | sunspots |
| [Augmented Dickey–Fuller test](11_time_series/adf_stationarity_test.ipynb) | Tests whether a series wanders like a random walk or keeps returning to a stable level (is *stationary*). | macrodata, sunspots |
| [ARIMA](11_time_series/arima.ipynb) | Predicts the next value from the last few values (AR) and the last few surprises (MA), after differencing away a trend (I). | sunspots |
| [Automatic ARIMA](11_time_series/auto_arima.ipynb) | Fits many ARIMA orders and keeps the one with the best AIC, a score that rewards fit and punishes extra parameters. | nile |
| [Holt–Winters exponential smoothing](11_time_series/holt_winters.ipynb) | Keeps running estimates of level, slope and season, and updates each a little with every new observation. | co2 |
| [Forecasting with machine learning (lag features)](11_time_series/lag_forecaster.ipynb) | Turns forecasting into ordinary regression: the last values become the columns, the next value the target. | elnino |
| [Moving averages (SMA and EMA)](11_time_series/moving_averages.ipynb) | Smooths a noisy series. | nile |
| [CUSUM change detection](11_time_series/cusum_change_detection.ipynb) | Adds up small deviations from a target. | nile |
| [Rolling z-score anomalies](11_time_series/rolling_zscore_anomalies.ipynb) | Compares each value with the average and spread of the values just before it and flags it when it is too far away. | elnino |

<a id="12_text"></a>

### Text and natural language

| Notebook | What the method does | Data |
|---|---|---|
| [Bag of words (CountVectorizer)](12_text/count_vectorizer.ipynb) | Makes one column per word and counts how often each word occurs in each text. | sms |
| [TF-IDF](12_text/tfidf.ipynb) | Counts words, but turns down words that occur everywhere (*the*, *you*) and turns up words that are typical of a few texts. | sms |
| [Hashing vectorizer](12_text/hashing_vectorizer.ipynb) | Skips the vocabulary: a hash function sends each word straight to one of a fixed number of columns. | sms |
| [Byte-pair encoding (BPE)](12_text/bpe_tokenizer.ipynb) | Starts with single characters and keeps merging the most frequent neighbouring pair. | alice |
| [WordPiece](12_text/wordpiece_tokenizer.ipynb) | Splits a word greedily into the longest pieces it knows; continuing pieces start with `##`. | alice |
| [Porter stemmer](12_text/porter_stemmer.ipynb) | Cuts word endings with a fixed set of rules, so that *running*, *runs* and *run* count as the same word. | alice |
| [Word2Vec](12_text/word2vec.ipynb) | Learns a vector for every word by predicting its neighbours. | alice |
| [Topic modelling (LDA)](12_text/lda_topic_model.ipynb) | Assumes that each text mixes a few hidden topics and each topic prefers certain words, then works out both. | alice |
| [BM25 search](12_text/bm25_search.ipynb) | Ranks texts for a query. | alice |
| [Keyword extraction with RAKE](12_text/rake_keywords.ipynb) | Cuts a text at stop words and punctuation and scores the phrases in between. | alice |
| [Keyword extraction with TextRank](12_text/textrank_keywords.ipynb) | Links words that occur near each other and runs PageRank on that network. | alice |
| [Extractive summarisation](12_text/extractive_summarization.ipynb) | Ranks the sentences of a text by how much they have in common with the others and returns the best ones, in their original order. | alice |
| [Rule-based sentiment](12_text/sentiment_analysis.ipynb) | Looks up words in a list of positive and negative terms and handles simple negation and emphasis. | sms |
| [Sequence tagging (averaged perceptron)](12_text/sequence_tagging.ipynb) | Gives every word a tag, using the word itself, its shape, its neighbours and the previous tag. | sms |
| [Text classification pipeline](12_text/text_classifier.ipynb) | Text in, label out: TF-IDF and a linear model in one object. | sms |
| [String similarity](12_text/string_similarity.ipynb) | Three ways to compare texts: edits needed (Levenshtein), shared words (Jaccard), and shared words with counts (cosine). | sms |

<a id="13_language_models"></a>

### Language models

| Notebook | What the method does | Data |
|---|---|---|
| [GPT (transformer language model)](13_language_models/gpt_transformer.ipynb) | Learns to predict the next piece of text from everything before it. | alice |
| [Sampling: temperature, top-k, top-p](13_language_models/temperature_top_k_top_p.ipynb) | Decides how a language model picks the next token from its list of probabilities: always the likeliest, or with some luck. | alice |
| [Beam search](13_language_models/beam_search.ipynb) | Follows several promising continuations at once and returns the one with the best total probability, not only the best next step. | alice |
| [LoRA fine-tuning](13_language_models/lora_fine_tuning.ipynb) | Adapts a trained model to a new kind of text by adding tiny extra matrices and leaving the original weights alone. | alice, sms |
| [Weight quantisation by rounding (RTN)](13_language_models/rtn_quantization.ipynb) | Stores every weight in 2 to 8 bits instead of 32 by rounding to the nearest step. | alice |
| [GPTQ quantisation](13_language_models/gptq.ipynb) | Rounds weight by weight and, after each rounding, adjusts the remaining weights so that the layer's output on real text changes as little as possible. | alice |
| [AWQ quantisation](13_language_models/awq.ipynb) | Finds the inputs that are large on real text and gives their weights finer steps, by scaling before rounding. | alice |
| [Quantisation-aware training (QAT)](13_language_models/quantization_aware_training.ipynb) | Continues training while pretending that the weights are already rounded. | alice |
| [Fast attention](13_language_models/flash_attention.ipynb) | Attention compares every token with every other one. | alice |
| [Retrieval-augmented generation (RAG)](13_language_models/retrieval_augmented_generation.ipynb) | Looks up passages that fit a question and puts them into the prompt, so that a language model can answer from your documents instead of from memory. | alice |
| [Guardrails](13_language_models/guardrails.ipynb) | Checks what goes into a language model and what comes out: blocks known tricks and hides personal data. | sms |

<a id="14_deep_learning"></a>

### Deep learning building blocks

| Notebook | What the method does | Data |
|---|---|---|
| [A neural network and its training loop](14_deep_learning/neural_network_from_layers.ipynb) | A network is a chain of simple steps. | digits |
| [LSTM](14_deep_learning/lstm.ipynb) | Reads a sequence step by step and keeps a memory. | sunspots |
| [GRU](14_deep_learning/gru.ipynb) | A lighter relative of the LSTM: two gates instead of three and no separate memory. | elnino |
| [Attention](14_deep_learning/attention.ipynb) | Lets every part of an input look at every other part and take what it needs. | digits |
| [Transformer encoder](14_deep_learning/transformer_encoder.ipynb) | Stacks attention and small networks into blocks with shortcuts around them. | sms |
| [SGD with momentum](14_deep_learning/sgd_momentum.ipynb) | Moves the weights like a heavy ball rolling downhill: it keeps some of its speed, so it crosses small bumps and does not zigzag. | digits |
| [Adagrad](14_deep_learning/adagrad.ipynb) | Gives every weight its own step size, which shrinks as the weight gets used. | digits |
| [RMSProp](14_deep_learning/rmsprop.ipynb) | Like Adagrad, but it forgets the distant past, so the steps do not shrink forever. | digits |
| [Adam](14_deep_learning/adam.ipynb) | Combines momentum with a separate step size for every weight. | digits |
| [AdamW (Adam with weight decay)](14_deep_learning/adamw.ipynb) | Adam that also pulls all weights gently towards zero, independently of the step size. | digits |
| [Learning-rate schedules](14_deep_learning/learning_rate_schedules.ipynb) | Changes the step size during training: large steps first to get close, small steps later to settle in. | digits |
| [Batch normalisation](14_deep_learning/batch_normalization.ipynb) | After each layer, shifts and scales every feature so that it has mean 0 and spread 1 within the current batch. | digits |
| [Layer normalisation](14_deep_learning/layer_normalization.ipynb) | Shifts and scales all features *of one example* to mean 0 and spread 1. | digits |
| [Dropout](14_deep_learning/dropout.ipynb) | Switches off a random part of the network in every training step. | digits |
| [Early stopping](14_deep_learning/early_stopping.ipynb) | Watches the error on held-out data and stops when it no longer improves. | digits |

<a id="15_vision"></a>

### Computer vision

| Notebook | What the method does | Data |
|---|---|---|
| [Gaussian blur](15_vision/gaussian_blur.ipynb) | Replaces every pixel by a weighted average of its surroundings; near pixels count most. | camera |
| [Sobel edge detection](15_vision/sobel_edges.ipynb) | Measures how fast brightness changes horizontally and vertically. | camera |
| [Otsu's threshold](15_vision/otsu_threshold.ipynb) | Splits an image into dark and bright by choosing the cut that makes both groups as uniform as possible. | coins |
| [Connected components](15_vision/connected_components.ipynb) | Gives every separate white area of a black-and-white image its own number, so that you can count and measure objects. | coins |
| [Histogram equalisation](15_vision/histogram_equalization.ipynb) | Spreads brightness values so that all grey levels are used about equally. | retina |
| [Harris corner detector](15_vision/harris_corners.ipynb) | Finds points where the image changes in *every* direction. | camera |
| [HOG features](15_vision/hog_features.ipynb) | Describes an image by the directions of its edges, counted in small cells. | textures |
| [Non-maximum suppression (NMS)](15_vision/non_maximum_suppression.ipynb) | Object detectors usually report the same object many times. | coins |
| [Convolutional neural network (CNN)](15_vision/convolutional_neural_network.ipynb) | Learns small filters that slide over the image, first for edges, then for patterns made of edges. | textures |
| [Grid object detector (YOLO style)](15_vision/grid_detector.ipynb) | Divides the image into a grid. | coins |
| [DETR (detection transformer)](15_vision/detr.ipynb) | Asks a fixed number of learned *queries* "what do you see?" and matches their answers one to one with the real objects while training. | coins |
| [U-Net segmentation](15_vision/unet_segmentation.ipynb) | Labels every single pixel. | coins |
| [Instance segmentation](15_vision/instance_segmentation.ipynb) | Finds each object *and* its exact outline. | coins |
| [Image augmentation](15_vision/image_augmentation.ipynb) | Creates changed copies of training images: flipped, turned, cropped, brighter. | cat |

<a id="16_audio"></a>

### Audio and speech

| Notebook | What the method does | Data |
|---|---|---|
| [Log-mel spectrogram](16_audio/log_mel_spectrogram.ipynb) | Turns sound into a picture: time from left to right, pitch from bottom to top, brightness for loudness. | speech |
| [MFCC features](16_audio/mfcc.ipynb) | Compresses each moment of sound into about 13 numbers that describe the shape of the mouth more than the pitch of the voice. | speech |
| [Pitch estimation](16_audio/pitch_estimation.ipynb) | Finds how fast a voice vibrates by looking for the time shift at which the sound best matches itself. | speech |
| [Voice activity detection](16_audio/voice_activity_detection.ipynb) | Marks where somebody speaks, by comparing the loudness of each short piece with the background noise (the quietest tenth of the recording). | speech |
| [Resampling](16_audio/resampling.ipynb) | Changes the number of samples per second. | speech |
| [Speech recognition with CTC](16_audio/ctc_speech_recognition.ipynb) | Learns to write down what is said without being told *when* each word occurs. | speech |

<a id="17_generative"></a>

### Generative models

| Notebook | What the method does | Data |
|---|---|---|
| [Variational autoencoder (VAE)](17_generative/variational_autoencoder.ipynb) | Squeezes each image into a few numbers and learns to rebuild it. | digits |
| [Generative adversarial network (GAN)](17_generative/generative_adversarial_network.ipynb) | Two networks compete: a forger draws images, a detective tries to tell them from real ones. | digits |
| [Diffusion model (DDPM)](17_generative/diffusion_model.ipynb) | Learns to remove a little noise from an image. | digits |
| [N-gram language model](17_generative/ngram_language_model.ipynb) | Counts which word follows which. | alice |

<a id="18_reinforcement_learning"></a>

### Reinforcement learning

| Notebook | What the method does | Data |
|---|---|---|
| [Value iteration](18_reinforcement_learning/value_iteration.ipynb) | Computes how good every square is by repeatedly looking one step ahead, until nothing changes. | coins |
| [Policy iteration](18_reinforcement_learning/policy_iteration.ipynb) | Starts with any plan, works out exactly how good it is, improves it everywhere, and repeats. | coins |
| [Q-learning](18_reinforcement_learning/q_learning.ipynb) | Learns by trial and error how good each action is in each situation. | coins |
| [SARSA](18_reinforcement_learning/sarsa.ipynb) | Like Q-learning, but it learns about the plan it *actually follows*, including its own random experiments. | coins |
| [Dyna-Q](18_reinforcement_learning/dyna_q.ipynb) | Q-learning with a memory. | coins |
| [Bandits: epsilon-greedy](18_reinforcement_learning/bandit_epsilon_greedy.ipynb) | Picks the option that looks best so far, but tries a random one now and then. | sms |
| [Bandits: UCB1](18_reinforcement_learning/bandit_ucb1.ipynb) | Gives every option a bonus for being little explored, then picks the highest total. | sms |
| [Bandits: Thompson sampling](18_reinforcement_learning/bandit_thompson_sampling.ipynb) | Keeps a belief about every option, draws one random guess from each belief, and picks the highest. | sms |
| [REINFORCE (policy gradient)](18_reinforcement_learning/reinforce.ipynb) | Plays whole games and then makes the moves of good games more likely and those of bad games less likely. | simulator |
| [Deep Q-network (DQN)](18_reinforcement_learning/dqn.ipynb) | Q-learning with a neural network instead of a table. | simulator |
| [Advantage actor–critic (A2C)](18_reinforcement_learning/a2c.ipynb) | Two networks work together: the actor chooses moves, the critic judges situations. | simulator |
| [Proximal policy optimisation (PPO)](18_reinforcement_learning/ppo.ipynb) | Actor–critic with a safety belt: it reuses each batch of games several times but refuses to change its behaviour too much at once. | simulator |
| [Soft actor–critic (SAC)](18_reinforcement_learning/soft_actor_critic.ipynb) | Learns smooth, adjustable actions and is rewarded for staying a little unpredictable, which keeps it exploring. | simulator |
| [Model-based control with CEM planning](18_reinforcement_learning/model_based_planning.ipynb) | First learns how the world reacts, then plans inside that learned model: it imagines hundreds of action sequences, keeps the best, and refines them. | simulator |

<a id="19_graphs"></a>

### Graphs and networks

| Notebook | What the method does | Data |
|---|---|---|
| [PageRank](19_graphs/pagerank.ipynb) | You are important if important nodes link to you. | lesmis |
| [Degree centrality](19_graphs/degree_centrality.ipynb) | Counts links, as a share of all possible ones. | lesmis |
| [Closeness centrality](19_graphs/closeness_centrality.ipynb) | Asks how near a node is to everyone else. | lesmis |
| [Betweenness centrality](19_graphs/betweenness_centrality.ipynb) | Counts how often a node lies on the shortest route between two others. | lesmis |
| [Clustering coefficient](19_graphs/clustering_coefficient.ipynb) | Checks how many of your friends know each other: 1 means all of them, 0 means none. | lesmis |
| [Dijkstra's shortest paths](19_graphs/dijkstra.ipynb) | Expands outwards from the start, always continuing from the nearest unfinished node. | lesmis |
| [Bellman–Ford](19_graphs/bellman_ford.ipynb) | Improves all distances again and again until nothing changes. | nile |
| [A* search](19_graphs/a_star.ipynb) | Dijkstra with a sense of direction: it adds an optimistic guess of the remaining distance, so it looks towards the target first. | coins |
| [Floyd–Warshall](19_graphs/floyd_warshall.ipynb) | Computes the distance between *every* pair of nodes at once, by allowing one more stop-over at a time. | karate |
| [Minimum spanning tree](19_graphs/minimum_spanning_tree.ipynb) | Connects all nodes with the cheapest possible set of links and no loops. | statecrime |
| [Louvain communities](19_graphs/louvain.ipynb) | Moves nodes between groups as long as that puts more links inside groups than chance would, then treats groups as nodes and repeats. | karate |
| [Label propagation communities](19_graphs/label_propagation.ipynb) | Everyone starts with their own label and keeps adopting the most common label among their neighbours, until the labels settle. | karate |
| [Link prediction](19_graphs/link_prediction.ipynb) | Scores pairs that are not linked yet by the friends they share. | lesmis |
| [DeepWalk embeddings](19_graphs/deepwalk.ipynb) | Takes random walks through the network, treats them as sentences, and runs Word2Vec on them. | karate |
| [Graph convolutional network (GCN)](19_graphs/graph_convolutional_network.ipynb) | A neural network in which every node mixes its own features with those of its neighbours. | karate |
| [Breadth-first search and connected components](19_graphs/bfs_and_components.ipynb) | Breadth-first search visits a network ring by ring: first direct neighbours, then their neighbours. | lesmis |

<a id="20_probabilistic"></a>

### Probabilistic models

| Notebook | What the method does | Data |
|---|---|---|
| [Hidden Markov model](20_probabilistic/hidden_markov_model.ipynb) | Assumes that a system switches between hidden states, and that each state produces typical observations. | macrodata |
| [Kalman filter](20_probabilistic/kalman_filter.ipynb) | Tracks a hidden value through noisy measurements. | nile |
| [Bayesian A/B test](20_probabilistic/bayesian_ab_test.ipynb) | Compares two success rates and answers directly: how likely is B better than A, and by how much? | sms |
| [Metropolis–Hastings sampling](20_probabilistic/metropolis_hastings.ipynb) | Explores a probability distribution by random steps: moves to more likely places are always accepted, moves to less likely ones sometimes. | nile |
| [Hamiltonian Monte Carlo (HMC)](20_probabilistic/hamiltonian_monte_carlo.ipynb) | Samples like a ball rolling over the landscape of probabilities. | nile |
| [Conformal prediction for classification](20_probabilistic/conformal_classification.ipynb) | Wraps any classifier and returns a *set* of answers that contains the true one with a chosen probability. | digits |
| [Conformal prediction intervals](20_probabilistic/conformal_regression.ipynb) | Wraps any regression model and adds an interval that contains the true value with a chosen probability, whatever the model and the shape of the errors. | diabetes |

<a id="21_multimodal"></a>

### Multimodal learning

| Notebook | What the method does | Data |
|---|---|---|
| [Contrastive learning (CLIP style)](21_multimodal/contrastive_dual_encoder.ipynb) | Two networks, one per kind of data, learn to place matching pairs close together in a common space. | digits, speech |
| [Early fusion](21_multimodal/early_fusion.ipynb) | Puts the features of all sources side by side in one table and trains a single model on it. | digits, speech |
| [Late fusion](21_multimodal/late_fusion.ipynb) | Trains one model per source and averages their probabilities. | digits, speech |

<a id="22_compression_and_distributed"></a>

### Model compression and distributed training

| Notebook | What the method does | Data |
|---|---|---|
| [8-bit and 4-bit quantisation](22_compression_and_distributed/int8_int4_quantization.ipynb) | Stores weights as small whole numbers plus a scale instead of 32-bit decimals. | digits |
| [Pruning](22_compression_and_distributed/pruning.ipynb) | Sets the smallest weights to zero. | digits |
| [Knowledge distillation](22_compression_and_distributed/knowledge_distillation.ipynb) | Trains a small *student* on the opinions of a large *teacher*. | digits |
| [Data-parallel training](22_compression_and_distributed/data_parallel_sgd.ipynb) | Splits the data among several workers. | digits |
| [Federated averaging](22_compression_and_distributed/federated_averaging.ipynb) | Several owners train one model together without showing each other their data. | digits |

<a id="23_statistics"></a>

### Statistics and numerical methods

| Notebook | What the method does | Data |
|---|---|---|
| [t-test](23_statistics/t_test.ipynb) | Asks whether two averages differ by more than chance would explain. | nile |
| [One-way ANOVA](23_statistics/anova.ipynb) | Compares the averages of three or more groups with a single test: is the spread *between* groups large compared with the spread *inside* them? | iris |
| [Chi-square test](23_statistics/chi_square_test.ipynb) | Compares counts in a table with the counts you would expect if rows and columns had nothing to do with each other. | anes96 |
| [Kolmogorov–Smirnov test](23_statistics/kolmogorov_smirnov_test.ipynb) | Compares two whole distributions, not only their averages, by the largest gap between their cumulative curves. | macrodata |
| [Mann–Whitney U test](23_statistics/mann_whitney_test.ipynb) | Compares two groups by *ranks*: if you pick one value from each, how often is the first larger? | strikes |
| [Singular value decomposition (SVD)](23_statistics/svd_image_compression.ipynb) | Splits any table into simple layers, ordered from most to least important. | camera |
| [Fast Fourier transform (FFT)](23_statistics/fast_fourier_transform.ipynb) | Rewrites a signal as a sum of waves and tells you how strong each frequency is. | sunspots |
| [L-BFGS optimisation](23_statistics/lbfgs_optimizer.ipynb) | Finds the lowest point of a smooth function. | engel |
