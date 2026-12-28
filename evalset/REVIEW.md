# 30 questions to check by hand

For each: is the question fair, and is the reference answer right? Open the link if unsure.
Note the number of any that is wrong or unclear, with a few words on why.

**1. I only want my PyTorch Lightning training recorded automatically by MLflow, not the scikit-learn preprocessing that runs before it. How do I do that?** `mlf-13`

- Reference answer: Either call only mlflow.pytorch.autolog(), or call mlflow.sklearn.autolog(disable=True) and then mlflow.autolog().
- Source: [enable--disable-autologging-for-specific-libraries](https://mlflow.org/docs/3.19.0/ml/tracking/autolog/#enable--disable-autologging-for-specific-libraries), [supported-libraries](https://mlflow.org/docs/3.19.0/ml/tracking/autolog/#supported-libraries)

**2. I want to pick the best ten columns for a k-nearest-neighbours model, but recursive elimination complains the model has no coefficients or importances. What can I use, and what does it cost me?** `skl-12`

- Reference answer: Use SequentialFeatureSelector, forward or backward. It relies on cross-validated scores, so it needs no coef_ or feature_importances_, but it is usually slower because many more models are fitted.
- Source: [sequential-feature-selection](https://scikit-learn.org/1.10/modules/feature_selection.html#sequential-feature-selection)

**3. Each patient has many scans and only 4% of scans show the disease. Which splitter keeps a patient out of both sides at once and also keeps the 4% roughly even from fold to fold?** `skl-06`

- Reference answer: StratifiedGroupKFold. It keeps each group within a single split while trying to preserve the class distribution in every fold.
- Source: [stratifiedgroupkfold](https://scikit-learn.org/1.10/modules/cross_validation.html#stratifiedgroupkfold), [group-k-fold](https://scikit-learn.org/1.10/modules/cross_validation.html#group-k-fold), [cross-validation-for-classifiers](https://yaksh-patel.github.io/blog/2026/12/28/ds-pipeline-07-classification/#cross-validation-for-classifiers), [cross-validation-variants](https://yaksh-patel.github.io/blog/2026/12/28/ds-pipeline-04-eda-preprocessing/#cross-validation-variants)

**4. In my sparse matrix a blank cell really means unknown, not 0. How do I tell LightGBM that?** `lgb-17`

- Reference answer: Set zero_as_missing=true. Zeros and the unrecorded entries of a sparse matrix are then treated as missing; by default the unrecorded entries count as zeros.
- Source: [missing-value-handle](https://lightgbm.readthedocs.io/en/v4.7.0/Advanced-Topics.html#missing-value-handle), [zero_as_missing](https://lightgbm.readthedocs.io/en/v4.7.0/Parameters.html#zero_as_missing)

**5. I split a small Parquet table into folders by date and by store to speed up queries, and everything became far slower. What went wrong, and how should I choose the folders?** `ser-02`

- Reference answer: You created thousands of tiny files, the small files problem. Partition only by the column you nearly always filter on, usually a date, and only if each partition stays large (DuckDB suggests 100 MB to 10 GB per file).
- Source: [partitioning-and-how-to-overdo-it](https://yaksh-patel.github.io/blog/2026/12/28/ds-pipeline-03-raw-data/#partitioning-and-how-to-overdo-it)

**6. After SimpleImputer my array has one column fewer than the raw table, and the next step crashes. Where did it go and how do I keep it?** `skl-14`

- Reference answer: By default the imputers drop a column that is entirely missing in the training data. Set keep_empty_features=True to keep it, filled with a constant that is usually zero.
- Source: [keeping-the-number-of-features-constant](https://scikit-learn.org/1.10/modules/impute.html#keeping-the-number-of-features-constant), [the-code](https://yaksh-patel.github.io/blog/2026/12/28/ds-pipeline-04-eda-preprocessing/#the-code)

**7. In the NYC taxi trip-time project, fake random columns were mixed in with the real ones. Which ways of choosing columns let every fake one through, and which kept them all out even on the small sample?** `ser-15`

- Reference answer: Keeping anything with tree importance (split count or gain) or mean absolute SHAP above zero let all ten fake columns through. Boruta was the one that let none in at either sample size.
- Source: [ten-planted-noise-columns](https://yaksh-patel.github.io/blog/2026/12/28/ds-pipeline-05-features/#ten-planted-noise-columns)

**8. I forecast unit sales that grow exponentially, and forecasts that come in too low hurt more than ones that are too high. Which built-in sklearn error measure works on the log scale and is harsher on low forecasts?** `skl-17`

- Reference answer: Mean squared logarithmic error (mean_squared_log_error, or its root). It suits targets with exponential growth and penalises an under-prediction more than an over-prediction.
- Source: [mean-squared-logarithmic-error](https://scikit-learn.org/1.10/modules/model_evaluation.html#mean-squared-logarithmic-error), [metrics-and-how-each-one-misleads](https://yaksh-patel.github.io/blog/2026/12/28/ds-pipeline-06-regression/#metrics-and-how-each-one-misleads)

**9. I passed CountVectorizer a list of words to ignore that includes "we've", but a column called "ve" still turns up. Why?** `skl-11`

- Reference answer: The default tokenizer splits "we've" into "we" and "ve", so the listed form never matches and "ve" stays unless it is listed too. The list needs the same preprocessing and tokenization as the vectorizer.
- Source: [using-stop-words](https://scikit-learn.org/1.10/modules/feature_extraction.html#using-stop-words)

**10. I asked LightGBM for per-row feature contributions and the output has one more column than I have features. What is the extra one?** `lgb-09`

- Reference answer: The last column is the expected value of the model output over the training data. The other columns are the SHAP values, one per feature.
- Source: [predict_contrib](https://lightgbm.readthedocs.io/en/v4.7.0/Parameters.html#predict_contrib)

**11. Which optimiser should I choose for MLPClassifier when I only have a few hundred rows, and does the advice change for a big dataset?** `skl-31`

- Reference answer: On small datasets L-BFGS converges faster and to better solutions. On relatively large ones Adam is robust, and SGD with momentum can beat both if its learning rate is well tuned.
- Source: [tips-on-practical-use](https://scikit-learn.org/1.10/modules/neural_networks_supervised.html#tips-on-practical-use)

**12. I switched boosting to rf and training just errors out straight away. What else do I have to set?** `lgb-02`

- Reference answer: Random forest mode needs row and column sampling: set bagging_fraction and feature_fraction to values other than 1, and also set bagging_freq.
- Source: [i-tried-to-use-random-forest-mode-and-lightgbm-cra](https://lightgbm.readthedocs.io/en/v4.7.0/FAQ.html#i-tried-to-use-random-forest-mode-and-lightgbm-crashes)

**13. I have a million rows and want to squash a very wide table with a random projection, keeping pairwise distances within about 10%. Roughly how many output columns does scikit-learn say I need?** `skl-30`

- Reference answer: About 11,841. johnson_lindenstrauss_min_dim(n_samples=1e6, eps=0.1) gives that conservative minimum, and it depends only on the number of samples and the allowed distortion.
- Source: [the-johnson-lindenstrauss-lemma](https://scikit-learn.org/1.10/modules/random_projection.html#the-johnson-lindenstrauss-lemma)

**14. MLflow: I tag everything with the team name. Filtering runs by that tag works, but the same filter in search_logged_models doesn't. Why?** `mlf-16`

- Reference answer: search_logged_models doesn't support filtering by tags, unlike search_runs. You can filter on metrics, params and attributes instead.
- Source: [key-differences-from-search_runs](https://mlflow.org/docs/3.19.0/ml/search/search-models/#key-differences-from-search_runs)

**15. I only have 80 samples and thousands of columns, and I get 65% accuracy. How can I check in scikit-learn that this isn't just luck?** `skl-07`

- Reference answer: Use permutation_test_score. It shuffles the target many times, rescoring each time, and the p-value is the fraction of shuffles that score at least as well as the real data.
- Source: [permutation-test-score](https://scikit-learn.org/1.10/modules/cross_validation.html#permutation-test-score)

**16. After moving to MLflow 3, building the model path with get_artifact_uri and loading it fails with 'resource not found'. What should I use instead?** `mlf-12`

- Reference answer: MLflow 3 stores model artifacts in a different location from run artifacts. Use the model_uri returned by log_model, or models:/<model_id>.
- Source: [load_model-throws-resourcenotfound-error-whats-wro](https://mlflow.org/docs/3.19.0/ml/mlflow-3/#load_model-throws-resourcenotfound-error-whats-wrong)

**17. I deleted hundreds of old experiment runs, but our S3 bucket is as big as before. How do I really free the space?** `mlf-07`

- Reference answer: Deleting a run only marks it as deleted so that it can be restored. Run the mlflow gc command to remove the metadata and artifacts of deleted runs for good.
- Source: [deletion-behavior](https://mlflow.org/docs/3.19.0/self-hosting/architecture/artifact-store/#deletion-behavior), [deletion-behavior](https://mlflow.org/docs/3.19.0/self-hosting/architecture/backend-store/#deletion-behavior), [the-database-or-storage-is-full-deleting-runsmodel](https://mlflow.org/docs/3.19.0/self-hosting/troubleshooting/#the-database-or-storage-is-full-deleting-runsmodels-does-not-work)

**18. I let a decision tree grow fully and now it memorises the training set. How can I trim it back afterwards by trading size against fit, instead of guessing a depth?** `skl-24`

- Reference answer: Use minimal cost-complexity pruning through the ccp_alpha parameter. It penalises the number of leaves and removes the weakest links until their effective alpha exceeds ccp_alpha.
- Source: [minimal-cost-complexity-pruning](https://scikit-learn.org/1.10/modules/tree.html#minimal-cost-complexity-pruning)

**19. My table has a handful of wildly wrong rows. How do TheilSenRegressor and HuberRegressor each deal with them, and what happens to Theil-Sen once I have lots of columns?** `skl-34`

- Reference answer: Theil-Sen is based on a generalised median, while Huber keeps outliers but gives them less weight through a linear loss. Theil-Sen loses its robustness in high dimension and becomes no better than ordinary least squares.
- Source: [theil-sen-estimator-generalized-median-based-estim](https://scikit-learn.org/1.10/modules/linear_model.html#theil-sen-estimator-generalized-median-based-estimator), [huber-regression](https://scikit-learn.org/1.10/modules/linear_model.html#huber-regression)

**20. One-hot encoding product codes gives me hundreds of columns that are almost all zeros, because most codes occur once or twice. Can the encoder lump those together?** `skl-22`

- Reference answer: Yes. OneHotEncoder and OrdinalEncoder have min_frequency, which groups categories rarer than a count or fraction, and max_categories, which caps the number of output columns per feature.
- Source: [infrequent-categories](https://scikit-learn.org/1.10/modules/preprocessing.html#infrequent-categories)

**21. LocalOutlierFactor won't let me call predict on rows that arrived today. What do I need to change, and is it then safe to score my training rows too?** `skl-19`

- Reference answer: Create it with novelty=True before fitting; then predict works on new data. Do not use predict on the training rows, as the results would be wrong; read negative_outlier_factor_ for those.
- Source: [novelty-detection-with-local-outlier-factor](https://scikit-learn.org/1.10/modules/outlier_detection.html#novelty-detection-with-local-outlier-factor), [novelty-and-outlier-detection](https://scikit-learn.org/1.10/modules/outlier_detection.html#novelty-and-outlier-detection)

**22. Only one case in ten is positive. Is it worth oversampling or using SMOTE before I train a boosted tree model, or is there something simpler?** `ser-05`

- Reference answer: Usually not: train normally, calibrate and move the threshold. In the tests, rebalancing did not beat doing nothing once the threshold was tuned, and it distorted the predicted probabilities.
- Source: [class-imbalance-what-helps-and-what-harms](https://yaksh-patel.github.io/blog/2026/12/28/ds-pipeline-07-classification/#class-imbalance-what-helps-and-what-harms)

**23. The experiment tracking page takes ages to open now that we have thousands of runs saved in a local folder. What's the fix?** `mlf-02`

- Reference answer: The usual cause is the file-based backend, which has no indexing. Move to a database backend, for example sqlite:///mlflow.db, migrating the existing runs. A smaller fix is installing LibYAML and reinstalling PyYAML.
- Source: [mlflow-uisdk-is-slow](https://mlflow.org/docs/3.19.0/self-hosting/troubleshooting/#mlflow-uisdk-is-slow), [file-store-performance](https://mlflow.org/docs/3.19.0/self-hosting/architecture/backend-store/#file-store-performance), [local-file-system-legacy](https://mlflow.org/docs/3.19.0/self-hosting/architecture/backend-store/#local-file-system-legacy), [top](https://mlflow.org/docs/3.19.0/self-hosting/)

**24. StandardScaler throws a ValueError on my word-count matrix. I don't want to blow up memory by making it dense. What are my options?** `skl-21`

- Reference answer: Centering would destroy sparsity, so pass with_mean=False to StandardScaler, or use MaxAbsScaler, which was designed for sparse data.
- Source: [scaling-sparse-data](https://scikit-learn.org/1.10/modules/preprocessing.html#scaling-sparse-data)

**25. How much does Modal charge today for an hour on a T4 compared with an H100?** `una-21`

- Reference answer: The Modal guide calls the T4 cost-effective and the H100 best for large models but quotes no prices, and current pricing is not in the corpus.
- Source: none: the docs should not answer this

**26. How do I save a prompt template in MLflow's Prompt Registry from Python and load a specific version of it later?** `una-05`

- Reference answer: The Prompt Registry is only mentioned as a source of webhook events; the corpus has no section on registering or loading prompts.
- Source: none: the docs should not answer this

**27. What should I set n_iter_no_change and validation_fraction to on RandomForestClassifier so it stops adding trees once the held-out score flattens?** `una-17`

- Reference answer: False premise: the random forest docs describe no early stopping parameters. In this corpus early_stopping, validation_fraction and n_iter_no_change belong to the histogram gradient boosting estimators and SGD.
- Source: none: the docs should not answer this

**28. What values does LightGBM's auto_class_weights parameter accept for an imbalanced binary problem?** `una-13`

- Reference answer: False premise: LightGBM has no auto_class_weights parameter in these docs (that name belongs to CatBoost). The documented options for imbalance are is_unbalance and scale_pos_weight.
- Source: none: the docs should not answer this

**29. I ran LightGBM's built-in cross-validation function from Python. What does it hand back, and how do I read the best number of boosting rounds out of it?** `una-01`

- Reference answer: The corpus only shows the call lgb.cv(param, train_data, num_round, nfold=5); the Python API reference that describes its return value is not included.
- Source: none: the docs should not answer this

**30. Which Python versions can I install scikit-learn 1.10 on? Our servers are still on an old interpreter.** `una-03`

- Reference answer: The user guide pages in the corpus never state the supported or minimum Python version for scikit-learn 1.10; the install page is not included.
- Source: none: the docs should not answer this
