# ML Lab – Viva Questions

Short answers you can say directly. Basics first, then practical-wise.

---

## Part A – Basics (asked in almost every viva)

**1. What is Machine Learning?**
A branch of AI where a computer learns patterns from data and makes predictions without being explicitly programmed for every rule.

**2. Difference between AI, ML and Data Science?**
AI is the broad idea of machines acting intelligently. ML is a part of AI that learns from data. Data Science is about extracting insights from data using statistics, ML and visualization.

**3. Types of Machine Learning?**
Supervised (labelled data – regression, classification), Unsupervised (no labels – clustering), Semi-supervised (few labels) and Reinforcement learning (learning by reward).

**4. Supervised vs Unsupervised learning?**
Supervised has input with known output (target). Unsupervised has only input; the model finds groups or patterns itself.

**5. Regression vs Classification?**
Regression predicts a continuous value (price, marks). Classification predicts a category (spam / not spam).

**6. What is a feature and a target?**
Feature = input column (X) used for prediction. Target = output column (y) we want to predict.

**7. What is a dataset? What are training and testing data?**
A dataset is a collection of records. Training data is used to teach the model; testing data checks how well it works on unseen data.

**8. Why do we split data into train and test? Why 80:20?**
To check performance on unseen data and avoid fooling ourselves. 80:20 is a common choice – enough data to learn and enough to test.

**9. What is `random_state`?**
A fixed seed so the random split is the same every time we run the code – results become reproducible.

**10. What is `stratify=y`?**
It keeps the same class proportion in train and test sets. Used in classification.

**11. What is overfitting and underfitting?**
Overfitting: model memorises training data, does well on train but badly on test. Underfitting: model is too simple, does badly on both.

**12. What is feature scaling? Why is it needed?**
Bringing all features to a similar range. Needed for distance-based and regularized models (KNN, SVM, Ridge, Lasso) so large-valued features don't dominate.

**13. StandardScaler – what does it do?**
Converts each feature to mean 0 and standard deviation 1: z = (x − mean) / std.

**14. Why `fit_transform` on train but only `transform` on test?**
Scaler must learn mean/std only from training data. Using test data for fitting would leak information (data leakage).

**15. What is `fit()` and `predict()`?**
`fit()` trains the model on data. `predict()` uses the trained model to give outputs for new data.

**16. Libraries used and why?**
pandas – load and handle data; numpy – math on arrays; matplotlib – graphs; scikit-learn – ML models, splitting and metrics.

**17. What is a CSV file?**
Comma Separated Values – a plain text table where each row is a record and columns are separated by commas.

**18. What is `df.head()`, `df.info()`, `isnull().sum()`?**
head() shows first 5 rows; info() shows columns, data types and non-null counts; isnull().sum() counts missing values per column.

**19. What is a hyperparameter?**
A setting chosen before training, not learned from data – e.g. K in KNN, alpha in Ridge, max_depth in a tree.

**20. What is a model's bias and variance?**
Bias = error from too-simple assumptions. Variance = error from being too sensitive to training data.

---

## Part B – Practical-wise

### PR1 – Correlation and Regression
1. **What is correlation?** It measures strength and direction of the linear relationship between two variables.
2. **Range of Pearson r?** −1 to +1. +1 perfect positive, −1 perfect negative, 0 no linear relation.
3. **Correlation vs Regression?** Correlation only measures relationship; regression predicts one variable from another.
4. **Does correlation mean causation?** No. Two things moving together doesn't mean one causes the other.
5. **What correlation did you get?** About 0.81 between study hours and score – strong positive.

### PR2 – Simple Linear Regression
1. **Equation?** Y = b₀ + b₁X (b₀ intercept, b₁ slope).
2. **What is slope?** Change in marks for 1 extra hour of study.
3. **What is intercept?** Predicted marks when hours = 0.
4. **How is the best line found?** Least Squares – minimise sum of squared errors.
5. **Limitations?** One feature only, assumes linear relation, sensitive to outliers.

### PR3 – Multiple Linear Regression
1. **Difference from simple LR?** Uses two or more input features.
2. **Equation?** Y = b₀ + b₁X₁ + b₂X₂ + … + bₙXₙ.
3. **Meaning of a coefficient?** Change in price for 1 unit change in that feature, keeping others constant.
4. **What is multicollinearity?** When input features are highly correlated with each other; makes coefficients unstable.
5. **Your R² was low (~0.46). Why?** Only 3 features were used; price depends on many other factors too.

### PR4 – Polynomial Regression
1. **What is it?** Regression that fits a curve using powers of X (X², X³ …).
2. **Is it linear or non-linear?** Non-linear in X but linear in coefficients, so LinearRegression is used after PolynomialFeatures.
3. **What does degree mean?** Highest power of X; controls curve complexity.
4. **Risk of high degree?** Overfitting.
5. **Which did better in your output?** Almost the same – data is nearly linear, so degree 2 gave no big improvement.

### PR5 – Overfitting, Underfitting, Bias–Variance
1. **Underfitting sign?** High train and high test error.
2. **Overfitting sign?** Very low train error, high test error.
3. **Bias–variance tradeoff?** Increasing complexity lowers bias but raises variance; best model balances both.
4. **How to reduce overfitting?** More data, regularization, simpler model, cross-validation.
5. **Why synthetic data?** We know the true pattern, so it's easy to see under/overfitting.

### PR6 – Ridge Regression
1. **What is Ridge?** Linear regression with L2 penalty (α Σb²) added to the cost.
2. **Effect of L2?** Shrinks coefficients towards zero, but not exactly zero.
3. **What is alpha?** Strength of regularization. α = 0 → normal linear regression; large α → more shrinkage.
4. **Why scale features before Ridge?** Penalty should affect all coefficients fairly.
5. **When to use Ridge?** When features are correlated (multicollinearity).

### PR7 – Lasso vs Ridge
1. **What is Lasso?** Linear regression with L1 penalty (α Σ|b|).
2. **Main advantage?** Feature selection – it can make coefficients exactly zero.
3. **Which feature was removed?** Newspaper – coefficient became 0.
4. **Ridge vs Lasso in one line?** Ridge shrinks, Lasso shrinks and selects.
5. **Full form of LASSO?** Least Absolute Shrinkage and Selection Operator.

### PR8 – Regression Metrics
1. **MSE?** Average of squared errors; penalises big errors.
2. **MAE?** Average of absolute errors; easy to interpret.
3. **RMSE?** √MSE; same unit as target.
4. **R²?** Fraction of variation explained; closer to 1 is better.
5. **Why Adjusted R²?** R² always increases with more features; Adjusted R² penalises useless features.

### PR9 – KNN
1. **What is KNN?** Classifies a point by majority vote of its K nearest neighbours.
2. **Why called lazy learner?** No training phase; it just stores data and computes at prediction time.
3. **Distance used?** Euclidean distance.
4. **How to choose K?** Try values; small K → noisy, large K → over-smooth. Odd K avoids ties.
5. **Why scaling is important here?** KNN is distance-based; unscaled big features dominate.

### PR10 – Linear SVM
1. **What is SVM?** Finds the best hyperplane separating classes with maximum margin.
2. **Support vectors?** Points closest to the hyperplane; they decide its position.
3. **Margin?** Distance between hyperplane and nearest points; SVM maximises it.
4. **What is C?** Trade-off between wide margin and misclassification (soft margin).
5. **Why SVM for text?** Works well with high-dimensional data like word counts.

### PR11 – Classification Metrics
1. **Confusion matrix?** Table of actual vs predicted classes (TP, TN, FP, FN).
2. **Precision?** TP / (TP + FP) – of predicted positives, how many are correct.
3. **Recall?** TP / (TP + FN) – of actual positives, how many were caught.
4. **F1-score?** Harmonic mean of precision and recall.
5. **Why not only accuracy?** On imbalanced data accuracy can be high even if the minority class is missed.

### PR12 – Decision Tree
1. **What is a decision tree?** Tree of if–else questions on features; leaves give the class.
2. **Gini impurity?** 1 − Σpᵢ²; 0 means pure node. Split with lowest Gini is chosen.
3. **Entropy / Information gain?** Another split criterion; choose split with highest information gain.
4. **Need for scaling?** No – trees split on thresholds, scale doesn't matter.
5. **Why 100% accuracy?** Very small dataset (13 test rows) and income alone separates classes – not proof of a great model.

### PR13 – Pruning
1. **What is pruning?** Removing unnecessary branches to reduce overfitting.
2. **Pre vs post pruning?** Pre stops growth early (max_depth, min_samples_leaf); post grows full tree then cuts.
3. **max_depth = 3?** Tree can have at most 3 levels.
4. **min_samples_leaf = 5?** Every leaf must have at least 5 samples.
5. **How rules were extracted?** `export_text()` – each root-to-leaf path is an IF–THEN rule.

### PR14 – K-Means
1. **What is K-Means?** Unsupervised algorithm that groups data into K clusters around centroids.
2. **Steps?** Choose K → init centroids → assign points → update centroids → repeat till stable.
3. **How to choose K?** Elbow method (WCSS vs K).
4. **What is a centroid?** Mean point of a cluster.
5. **Why no train/test split?** It's unsupervised – there is no target to test against.

### PR15 – Bagging and Random Forest
1. **Ensemble learning?** Combining many models for a better prediction.
2. **Bagging?** Train many trees on bootstrap samples, take majority vote; reduces variance.
3. **Bootstrap sample?** Random sample with replacement from the training data.
4. **Random Forest vs Bagging?** RF also picks random features at each split, so trees are less similar.
5. **Why RF better than one tree?** Averaging many trees reduces overfitting and gives stable results.
