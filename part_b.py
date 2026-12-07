import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, GridSearchCV

from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

os.makedirs("outputs", exist_ok=True)

#task 1 load the cleaned data and table ,split into train and test sets
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")

#filter recharges up to april 2026(31-03-2026) to avoid data leakage
recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])
cutoff_date = pd.Timestamp("2026-03-31")
recharges_cutoff = recharges[recharges["recharge_date"] <= cutoff_date]

#Count successful and failed recharges per subscriber
success_df = recharges_cutoff[recharges_cutoff["status"] == "success"]
failed_df = recharges_cutoff[recharges_cutoff["status"] == "failed"]

n_success = success_df.groupby("subscriber_id").size().rename("n_success_6m")
n_failed = failed_df.groupby("subscriber_id").size().rename("n_failed_6m")
last_success = success_df.groupby("subscriber_id")["recharge_date"].max()
recency_days = (cutoff_date - last_success).dt.days.rename("recency_days")

# Merge new features onto subscribers

df = subscribers.merge(n_success, on="subscriber_id", how="left")
df = df.merge(n_failed, on="subscriber_id", how="left")
df = df.merge(recency_days, on="subscriber_id", how="left")

df["n_success_6m"] = df["n_success_6m"].fillna(0)
df["n_failed_6m"] = df["n_failed_6m"].fillna(0)

numeric_features = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d", "n_success_6m", "n_failed_6m", "recency_days"
]
categorical_features = ["city", "plan_id", "payment_mode", "auto_renew"]

X = df[numeric_features + categorical_features]
y = df["churned"]

# Split 1: hold out 20% for test
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

# Split 2: split remaining 80% into 60% train and 20% validation(should be 1440/480/480)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42)

print("=== TASK 2: DATA SPLIT ===")
print(f"Train: {len(X_train)} rows ({y_train.sum()} churned)")
print(f"Val:   {len(X_val)} rows ({y_val.sum()} churned)")
print(f"Test:  {len(X_test)} rows ({y_test.sum()} churned)")

#  Task 3: Preprocessing pipeline (no leakage)

def make_preprocessor():
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("num", num_pipe, numeric_features),
        ("cat", cat_pipe, categorical_features)
    ])

# Task 4: Baseline, simple models & overfitting check

print("\n=== TASK 4: BASELINE & OVERFITTING ON VALIDATION ===")

#  Majority-class baseline (always predict 0 = stays)
y_val_zero = np.zeros(len(y_val))
print(f"Majority Baseline -> Accuracy: {accuracy_score(y_val, y_val_zero):.3f}, Churn F1: {f1_score(y_val, y_val_zero):.3f}")

#  Logistic Regression baseline
lr_pipe = Pipeline([("prep", make_preprocessor()), ("clf", LogisticRegression(max_iter=1000))])
lr_pipe.fit(X_train, y_train)
lr_pred = lr_pipe.predict(X_val)
print(f"Logistic Regression -> Acc: {accuracy_score(y_val, lr_pred):.3f}, Prec: {precision_score(y_val, lr_pred):.3f}, Rec: {recall_score(y_val, lr_pred):.3f}, F1: {f1_score(y_val, lr_pred):.3f}")

#  Default Decision Tree vs Default Random Forest
dt_pipe = Pipeline([("prep", make_preprocessor()), ("clf", DecisionTreeClassifier(random_state=42))])
dt_pipe.fit(X_train, y_train)
print(f"Default Decision Tree -> Train Acc: {accuracy_score(y_train, dt_pipe.predict(X_train)):.3f}, Val F1: {f1_score(y_val, dt_pipe.predict(X_val)):.3f}")

rf_pipe = Pipeline([("prep", make_preprocessor()), ("clf", RandomForestClassifier(n_estimators=100, random_state=42))])
rf_pipe.fit(X_train, y_train)
print(f"Default Random Forest -> Train Acc: {accuracy_score(y_train, rf_pipe.predict(X_train)):.3f}, Val F1: {f1_score(y_val, rf_pipe.predict(X_val)):.3f}")

#Sweep Decision Tree max_depth from 1 to 10
print("\nDecision Tree max_depth sweep:")
for d in range(1, 11):
    tree = Pipeline([("prep", make_preprocessor()), ("clf", DecisionTreeClassifier(max_depth=d, random_state=42))])
    tree.fit(X_train, y_train)
    tr_acc = accuracy_score(y_train, tree.predict(X_train))
    va_f1 = f1_score(y_val, tree.predict(X_val))
    print(f"  depth={d:2d} -> train_acc={tr_acc:.3f}, val_f1={va_f1:.3f}")

#  task 5: Tune with 5-fold stratified cross validation (train only)

print("\n=== TASK 5: GRID SEARCH CV (TRAIN ONLY) ===")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

#  Logistic Regression
lr_grid = GridSearchCV(
    Pipeline([("prep", make_preprocessor()), ("clf", LogisticRegression(max_iter=1000))]),
    param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
    scoring="f1",
    cv=cv
)
lr_grid.fit(X_train, y_train)
print("LR combinations:", len(lr_grid.cv_results_["params"]), "| Total fits:", len(lr_grid.cv_results_["params"]) * 5)
print(f"LR best params: {lr_grid.best_params_} | Best CV F1: {lr_grid.best_score_:.3f} (std: {lr_grid.cv_results_['std_test_score'][lr_grid.best_index_]:.3f})")

#   Random Forest
rf_grid = GridSearchCV(
    Pipeline([("prep", make_preprocessor()), ("clf", RandomForestClassifier(random_state=42))]),
    param_grid={
        "clf__n_estimators":[50,100,150],
        "clf__max_depth":[3,4,5,6,8],
        "clf__max_features": [3, 4, 5]
    },
    scoring="f1",
    cv=cv
)
rf_grid.fit(X_train, y_train)
print("RF combinations:", len(rf_grid.cv_results_["params"]), "| Total fits:", len(rf_grid.cv_results_["params"]) * 5)
print(f"RF best params: {rf_grid.best_params_} | Best CV F1: {rf_grid.best_score_:.3f} (std: {rf_grid.cv_results_['std_test_score'][rf_grid.best_index_]:.3f})")

#  task 6: Cost-sensitive threshold tuning on validation & final test evaluation

print("\n=== TASK 6: THRESHOLD TUNING & TEST EVALUATION ===")
def find_best_threshold(model, X_v, y_v):
    probs = model.predict_proba(X_v)[:, 1]
    best_t, best_cost = 0.5, float("inf")
    for t in np.arange(0.10, 0.91, 0.05):
        t = round(float(t), 2)
        preds = (probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_v, preds).ravel()
        cost = 1200 * fn + 300 * fp
        if cost < best_cost:
            best_cost = cost
            best_t = t
    return best_t, best_cost

rf_best_t, rf_val_cost = find_best_threshold(rf_grid.best_estimator_, X_val, y_val)
lr_best_t, lr_val_cost = find_best_threshold(lr_grid.best_estimator_, X_val, y_val)
print(f"Validation Best Threshold -> RF: t={rf_best_t:.2f} (Cost INR {rf_val_cost:,}) | LR: t={lr_best_t:.2f} (Cost INR {lr_val_cost:,})")

def evaluate_on_test(name, model, threshold):
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    cost = 1200 * fn + 300 * fp
    print(f"{name} (t={threshold:.2f}) -> TN={tn}, FP={fp}, FN={fn}, TP={tp} | Prec={precision_score(y_test, preds):.3f}, Rec={recall_score(y_test, preds):.3f}, F1={f1_score(y_test, preds):.3f} | Cost=INR {cost:,}")
    return probs, preds

print(f"Policy 1 (No action): Cost = INR {1200 * int(y_test.sum()):,}")
print(f"Policy 2 (Offer everybody): Cost = INR {300 * len(y_test):,}")
rf_test_probs, rf_test_preds = evaluate_on_test("Tuned Random Forest", rf_grid.best_estimator_, rf_best_t)
lr_test_probs, lr_test_preds = evaluate_on_test("Tuned Logistic Reg ", lr_grid.best_estimator_, lr_best_t)

#  task 7 FEATURE IMPORTANCE, SAVE MODEL & SAVE TEST SCORES

print("\n=== TASK 7: TOP FEATURES & SAVING OUTPUTS ===")
best_rf = rf_grid.best_estimator_
feature_names = best_rf.named_steps["prep"].get_feature_names_out()
importances = best_rf.named_steps["clf"].feature_importances_
top_rf = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:5]
print("Top 5 Random Forest features:")
for feat, imp in top_rf:
    print(f"  {feat}: {imp:.3f}")

best_lr = lr_grid.best_estimator_
lr_coefs = best_lr.named_steps["clf"].coef_[0]
top_lr = sorted(zip(feature_names, lr_coefs), key=lambda x: abs(x[1]), reverse=True)[:5]
print("Top 5 Logistic Regression coefficients:")
for feat, coef in top_lr:
    print(f"  {feat}: {coef:+.3f}")

#  Save selected pipeline (Tuned Random Forest)
joblib.dump(best_rf, "outputs/churn_model.joblib")

test_scores = pd.DataFrame({
    "subscriber_id": df.loc[X_test.index, "subscriber_id"],
    "churn_probability": rf_test_probs,
    "churned": y_test
})
test_scores.to_csv("outputs/test_scores.csv", index=False)
print("part b done!")
