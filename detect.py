import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/raw/creditcard.csv")
day1 = df["Time"] < 86400
train, test = df[day1], df[~day1]

# V1-V28 are anonymised card details. Time is just seconds from the start.
features = [c for c in df.columns if c.startswith("V")] + ["Amount"]
X_train, y_train = train[features], train["Class"]
X_test, y_test = test[features], test["Class"]
print(f"Train {len(train):,} ({int(y_train.sum())} fraud)")
print(f"Test  {len(test):,} ({int(y_test.sum())} fraud)")

def report(name, pred):
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    flagged = tp + fp
    print(f"\n{name}")
    print(f"  caught {tp} of {tp + fn} frauds, missed {fn}")
    print(f"  flagged {flagged:,} transactions, {fp:,} were legitimate")
    if flagged:
        print(f"  of the flags, {tp / flagged:.0%} were fraud")
    print(f"  right on {(tn + tp) / len(y_test):.2%} of rows")

report("Always say legitimate", np.zeros(len(y_test), dtype=int))

amount_only = Pipeline([
    ("scale", StandardScaler()),
    ("model", LogisticRegression(max_iter=500, class_weight="balanced")),
])
amount_only.fit(train[["Amount"]], y_train)
report("Amount only", amount_only.predict(test[["Amount"]]))

plain = Pipeline([
    ("scale", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000)),
])
plain.fit(X_train, y_train)
report("Logistic regression", plain.predict(X_test))

forest = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=5,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)
forest.fit(X_train, y_train)
report("Random forest", forest.predict(X_test))