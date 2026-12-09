# ML Lab – Viva Questions

Written for someone starting from zero.
Each answer = **what to say** (bold line) + a simple explanation/example so you actually understand it.

---

## Part A – Basics (asked in almost every viva)

**1. What is Machine Learning?**
**The computer learns patterns from past data and uses them to predict new things.**
Like a student who solves many past papers and then guesses answers for new questions – no one writes rules for every case, the computer figures them out from examples.

**2. Difference between AI, ML and Data Science?**
**AI is the big goal (smart machines), ML is one way to get there (learning from data), Data Science is using data to find answers.**
Think of circles: AI is the biggest circle, ML sits inside it. Data Science overlaps both – it uses statistics, ML and graphs to understand data.

**3. Types of Machine Learning?**
**Supervised, Unsupervised, Semi-supervised and Reinforcement learning.**
- Supervised – learn with answers given (like practice questions with an answer key).
- Unsupervised – no answers, find groups yourself (like sorting a mixed box of buttons by look).
- Semi-supervised – only a few answers given.
- Reinforcement – learn by reward and punishment (like training a dog).

**4. Supervised vs Unsupervised?**
**Supervised data has the correct output (label); unsupervised data doesn't.**
Supervised: "here are emails marked spam/not spam, learn it." Unsupervised: "here are customers, group the similar ones."

**5. Regression vs Classification?**
**Regression predicts a number, Classification predicts a category.**
Predicting house *price* = regression. Predicting *spam or not spam* = classification.

**6. Feature and Target?**
**Feature = input (X), Target = what we want to predict (y).**
To predict marks from study hours: hours = feature, marks = target.

**7. Why split data into training and testing?**
**To check the model on data it has never seen.**
Like giving a student a new exam paper instead of the same practice paper – otherwise we don't know if it learned or just memorised. Usually 80% train, 20% test.

**8. What is `random_state`?**
**It fixes the randomness so we get the same split every time.**
Like shuffling cards the same way each time – results don't change on every run.

**9. What is `stratify=y`?**
**It keeps the same class ratio in train and test.**
If 30% emails are spam, both train and test will also have ~30% spam – the test stays fair.

**10. Overfitting vs Underfitting?**
**Overfitting = memorised, not understood. Underfitting = didn't learn enough.**
Overfit student: scores 100 in practice, fails new paper. Underfit student: scores low in both.

**11. What is Bias and Variance?**
**Bias = error from being too simple. Variance = error from being too sensitive to training data.**
High bias → underfitting. High variance → overfitting. We want a balance.

**12. What is feature scaling and why is it needed?**
**Bringing all features to a similar range.**
Area = 5000 and bedrooms = 3 – without scaling, the model thinks area is "bigger" and more important just because the number is large. Needed for KNN, SVM, Ridge, Lasso.

**13. What does StandardScaler do?**
**Makes each feature have mean 0 and standard deviation 1: z = (x − mean) / std.**
It tells "how far is this value from the average", so all features speak the same language.

**14. Why `fit_transform` on train but only `transform` on test?**
**The scaler should learn only from training data.**
If it learns from test data too, the model gets a sneak peek of the exam – this is called data leakage.

**15. What do `fit()` and `predict()` do?**
**`fit()` = train/learn, `predict()` = give answers for new data.**

**16. Which libraries did you use and why?**
**pandas – load and handle the table; numpy – maths; matplotlib – graphs; scikit-learn – ready ML models and metrics.**

**17. What is a hyperparameter?**
**A setting we choose before training; the model doesn't learn it.**
Like choosing oven temperature before baking – e.g. K in KNN, alpha in Ridge, max_depth in a tree.

**18. What is a model's "error"?**
**Difference between actual value and predicted value.**
Actual marks 60, predicted 55 → error = 5.

**19. What is `df.head()`, `df.info()`, `isnull().sum()`?**
**First 5 rows; column names and types; count of missing values in each column.**
Basic check of the data before using it.

**20. What is a CSV file?**
**A simple table saved as text, values separated by commas.** Opens in Excel too.

---

## Part B – Practical-wise

### PR1 – Correlation and Regression
1. **What is correlation?**
**It tells how strongly two things move together and in which direction.**
More study hours → more marks = positive correlation.
2. **What is the range of r?**
**−1 to +1.** +1 = move perfectly together, −1 = perfectly opposite, 0 = no straight-line relation.
3. **Correlation vs Regression?**
**Correlation only says "they are related"; regression gives an equation to predict.**
4. **Does correlation mean causation?**
**No.** Ice-cream sales and swimming both rise in summer, but one doesn't cause the other – heat causes both.
5. **What did you get?**
**r ≈ 0.81 between study hours and score – a strong positive relation.**

### PR2 – Simple Linear Regression
1. **What is it?**
**Drawing the best straight line through data to predict one value from another.**
2. **Equation?**
**Y = b₀ + b₁X.** b₁ (slope) = how much marks increase per extra hour; b₀ (intercept) = marks at 0 hours.
3. **How is the best line chosen?**
**Least Squares – the line with the smallest total squared error.**
We square errors so positive and negative errors don't cancel out and big mistakes count more.
4. **Example?**
**If Marks = 20 + 8 × Hours, then 5 hours → 60 marks.**
5. **Limitations?**
**Only one input, assumes a straight-line relation, outliers can pull the line.**

### PR3 – Multiple Linear Regression
1. **How is it different from simple LR?**
**Uses many inputs instead of one.**
House price depends on area, bedrooms, bathrooms – not just one thing.
2. **Equation?**
**Y = b₀ + b₁X₁ + b₂X₂ + …**
3. **What does a coefficient mean?**
**How much the price changes when that feature increases by 1, keeping others the same.**
4. **What is multicollinearity?**
**When input features are strongly related to each other** (e.g. area and number of rooms). The model gets confused about which one deserves credit.
5. **Why was your R² low (~0.46)?**
**We used only 3 features; real price also depends on location, furnishing, etc.**

### PR4 – Polynomial Regression
1. **What is it?**
**Fitting a curve instead of a straight line.**
Salary may grow faster with more years – a curve fits better than a line.
2. **How does it make a curve?**
**By adding X², X³ … as new features, then using normal linear regression.**
3. **What is degree?**
**Highest power of X – higher degree = more bendy curve.**
4. **Danger of high degree?**
**Overfitting – the curve wiggles through every point, including noise.**
5. **Result?**
**Both were almost equal – this data is nearly straight, so the curve gave no real gain.**

### PR5 – Overfitting, Underfitting, Bias–Variance
1. **How do you spot underfitting?**
**Training error and testing error are both high** – model is too simple (degree 1 on curved data).
2. **How do you spot overfitting?**
**Training error is very low but testing error is high** – it memorised the training points.
3. **What is the bias–variance tradeoff?**
**Making the model more complex reduces bias but increases variance; the best model is in the middle.**
Like studying: too little = don't know concepts; only mugging up = fail new questions.
4. **How to reduce overfitting?**
**More data, simpler model, regularization (Ridge/Lasso), cross-validation.**
5. **Why synthetic data?**
**We know the true pattern, so it's easy to see which model under/overfits.**

### PR6 – Ridge Regression
1. **What is Ridge?**
**Linear regression with a penalty on large coefficients (L2).**
2. **Why penalise coefficients?**
**Very large coefficients mean the model is over-reacting to some features → overfitting. Penalty keeps them small and stable.**
3. **What is L2?**
**Penalty = α × sum of squares of coefficients.** Shrinks them towards zero but never exactly zero.
4. **What is alpha?**
**How strong the penalty is.** α = 0 → plain linear regression; very large α → everything shrinks too much → underfit.
5. **When to use Ridge?**
**When features are correlated, e.g. area, bedrooms and bathrooms all rise together.**

### PR7 – Lasso vs Ridge
1. **What is Lasso?**
**Linear regression with L1 penalty (α × sum of absolute coefficients).**
2. **Main benefit?**
**It can make useless features' coefficients exactly 0 – automatic feature selection.**
3. **What happened in your output?**
**Newspaper got coefficient 0 – newspaper ads barely affect sales, so Lasso dropped it.**
4. **Ridge vs Lasso in one line?**
**Ridge shrinks all features; Lasso shrinks and can remove some.**
5. **Full form?**
**Least Absolute Shrinkage and Selection Operator.**

### PR8 – Regression Metrics
1. **What is MAE?**
**Average of how wrong we are (ignoring sign).** MAE = 4 → predictions are off by about 4 marks on average.
2. **What is MSE?**
**Average of squared errors – big mistakes are punished much more.**
3. **What is RMSE?**
**√MSE – brings the error back to the original unit (marks, ₹).**
4. **What is R²?**
**How much of the ups and downs in the target the model explains.** R² = 0.90 → model explains 90% of the variation.
5. **Why Adjusted R²?**
**R² increases even if we add useless features; Adjusted R² penalises them, so it's fair for comparing models.**

### PR9 – KNN
1. **What is KNN?**
**A new point gets the class that most of its K nearest neighbours have.**
"Tell me who your friends are, and I'll tell you who you are."
2. **Why is it called a lazy learner?**
**It doesn't learn anything at training time – it just remembers the data and does all work at prediction time.**
3. **How is "nearest" measured?**
**Euclidean distance – straight-line distance between two points.**
4. **How to choose K?**
**Too small → affected by noise; too large → ignores local pattern. Usually odd K (like 5) to avoid ties.**
5. **Why scaling is important?**
**KNN depends on distance; a feature with big numbers would dominate the distance.**

### PR10 – Linear SVM
1. **What is SVM?**
**It draws the best line (hyperplane) that separates two classes with the widest gap.**
Like a road between two villages – make the road as wide as possible.
2. **What is margin?**
**The width of that gap; SVM maximises it so new points are classified safely.**
3. **What are support vectors?**
**The points closest to the line – they alone decide where the line goes.**
4. **What is C?**
**Controls strictness: high C = few mistakes allowed (narrow margin), low C = some mistakes allowed (wider margin).**
5. **Why SVM for spam?**
**Emails have thousands of word-count features; SVM works well in such high dimensions.**

### PR11 – Classification Metrics
1. **What is a confusion matrix?**
**A table of actual vs predicted classes showing where the model got confused.**
TP = spam caught, TN = normal mail passed, FP = normal mail wrongly marked spam, FN = spam that slipped through.
2. **Precision?**
**Out of everything we called spam, how much really was spam.** TP / (TP + FP).
3. **Recall?**
**Out of all actual spam, how much we caught.** TP / (TP + FN).
4. **F1-score?**
**One score that balances precision and recall (harmonic mean).**
5. **Why not just accuracy?**
**If 95% emails are normal, a model that says "never spam" gets 95% accuracy but is useless.**

### PR12 – Decision Tree
1. **What is a decision tree?**
**A flowchart of yes/no questions that ends in an answer.**
"Income > 50k? → Yes → will buy." Just like how we make decisions.
2. **How does it choose the question to ask?**
**It picks the split that makes the groups most pure (least mixed) – measured by Gini.**
3. **What is Gini impurity?**
**How mixed a group is: 0 = all same class (pure), higher = more mixed.** Gini = 1 − Σpᵢ².
4. **Does it need scaling?**
**No – it only compares values with a threshold, so units don't matter.**
5. **Why 100% accuracy?**
**Tiny dataset (13 test rows) and income alone separates the classes – easy data, not a magic model.**

### PR13 – Pruning
1. **What is pruning?**
**Cutting unnecessary branches of a tree to stop overfitting.**
Like trimming a plant so it grows healthy.
2. **Pre-pruning vs post-pruning?**
**Pre = stop the tree from growing too big; post = grow fully, then cut weak branches.**
3. **What do max_depth = 3 and min_samples_leaf = 5 mean?**
**At most 3 levels of questions; every final box must have at least 5 samples.**
4. **How did you get rules?**
**`export_text()` – each path from top to bottom becomes an IF–THEN rule.**
e.g. IF income ≤ 53500 THEN No, ELSE Yes.
5. **Does pruning always increase accuracy?**
**No – it mainly makes the tree simpler and better for new data.**

### PR14 – K-Means
1. **What is K-Means?**
**Groups similar data points into K clusters without any labels.**
Like a shop grouping customers by income and spending to target offers.
2. **How does it work?**
**Pick K centres → put each point in the nearest centre's group → move centres to the middle of their group → repeat till centres stop moving.**
3. **What is a centroid?**
**The centre (average point) of a cluster.**
4. **How to choose K?**
**Elbow method – plot error vs K and pick where the curve bends like an elbow.**
5. **Why no train/test split?**
**It's unsupervised – there is no correct answer column to test against.**

### PR15 – Bagging and Random Forest
1. **What is ensemble learning?**
**Combining many models to get a better answer than one model.**
Asking 100 people instead of 1 – the majority is usually right.
2. **What is Bagging?**
**Train many trees on different random samples of data, then take majority vote.**
3. **What is a bootstrap sample?**
**A random sample taken with replacement – some rows repeat, some are left out.**
4. **Random Forest vs Bagging?**
**Random Forest also gives each tree a random set of features at each split, so the trees are more different from each other.**
5. **Why is Random Forest better than one tree?**
**One tree can overfit; many different trees voting together cancel out each other's mistakes.**
