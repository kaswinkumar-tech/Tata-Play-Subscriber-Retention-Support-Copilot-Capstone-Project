import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

os.makedirs("outputs", exist_ok=True)

# Load clean subscribers (Part A) and test_scores (Part B)
subscribers = pd.read_csv("data/clean/subscribers.csv")
test_scores = pd.read_csv("outputs/test_scores.csv")

# task 1: CLUSTER WITH K-MEANS (K = 2 TO 8)
cluster_cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(subscribers[cluster_cols])

print("=== TASK 1: K-MEANS TABLE (K = 2 TO 8) ===")
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    print(f"K={k} -> Inertia: {km.inertia_:7.1f} | Silhouette: {sil:.3f}")

# task 2: PROFILE, NAME & ASSIGN SEGMENTS (CHOSEN K = 4)

kmeans_4 = KMeans(n_clusters=4, n_init=10, random_state=42)
subscribers["segment_id"] = kmeans_4.fit_predict(X_scaled)

profile = subscribers.groupby("segment_id").agg(
    size=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_hours=("hours_watched_per_week", "mean"),
    mean_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

print("\n=== TASK 2: CLUSTER PROFILES (K = 4) ===")
print(profile.round(2))

# Name segments using their business stats
premium_id = profile.loc[profile["mean_recharge"].idxmax(), "segment_id"]
at_risk_id = profile.loc[profile["churn_rate"].idxmax(), "segment_id"]
others = profile[~profile["segment_id"].isin([premium_id, at_risk_id])]
loyal_id = others.loc[others["mean_tenure"].idxmax(), "segment_id"]
casual_id = others.loc[others["mean_tenure"].idxmin(), "segment_id"]

name_map = {
    premium_id: "Premium",
    at_risk_id: "At-Risk",
    loyal_id: "Loyal Core",
    casual_id: "Casual Low-Spend"
}
subscribers["segment_name"] = subscribers["segment_id"].map(name_map)

# Hand-compute distance for new subscriber: tenure=4, hours=15, recharge=520
new_sub_df = pd.DataFrame([[4.0, 15.0, 520.0]], columns=cluster_cols)
new_sub_scaled = scaler.transform(new_sub_df)[0]

print("\n=== TASK 2: NEW SUBSCRIBER DISTANCE CHECK ===")
distances = []
for cid in range(4):
    center = kmeans_4.cluster_centers_[cid]
    dist = np.sqrt(np.sum((center - new_sub_scaled) ** 2))
    distances.append(dist)
    print(f"Cluster {cid} ({name_map[cid]}): distance = {dist:.2f}")

nearest_cid = int(np.argmin(distances))
pred_cid = int(kmeans_4.predict(new_sub_scaled.reshape(1, -1))[0])
print(f"Hand-computed nearest: {name_map[nearest_cid]} (dist={distances[nearest_cid]:.2f}) | kmeans.predict: {name_map[pred_cid]}")

# Save outputs/segments.csv
segments_df = subscribers[["subscriber_id", "segment_id", "segment_name"]].copy()
segments_df.to_csv("outputs/segments.csv", index=False)
print("Saved outputs/segments.csv (2,400 rows)!")

# task 3: COLLINEARITY & SPEND MODEL (LINEAR, RIDGE, LASSO)

print("\n=== TASK 3: CORRELATIONS ABOVE 0.90 ===")
watch_cols = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
corr_mat = subscribers[watch_cols].corr()
for i in range(len(watch_cols)):
    for j in range(i + 1, len(watch_cols)):
        val = corr_mat.iloc[i, j]
        if abs(val) > 0.90:
            print(f"  {watch_cols[i]} vs {watch_cols[j]}: {val:.3f}")

#(3a) Train spend model on active subscribers (churned == 0)
active = subscribers[subscribers["churned"] == 0].copy()
spend_cols = [
    "monthly_recharge_inr", "tenure_months", "hours_watched_per_week",
    "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d"
]
X_sp = active[spend_cols]
y_sp = active["next_cycle_recharge_inr"]

X_tr, X_te, y_tr, y_te = train_test_split(X_sp, y_sp, test_size=0.20, random_state=42)
print(f"\n=== TASK 3(b): SPEND MODEL (Train={len(X_tr)}, Test={len(X_te)}) ===")

alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 5, 10, 50, 100]

# Linear Regression
lin_model = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
lin_model.fit(X_tr, y_tr)
lin_pred = lin_model.predict(X_te)
print(f"Linear -> Test R2: {r2_score(y_te, lin_pred):.4f}, MAE: {mean_absolute_error(y_te, lin_pred):.2f}, RMSE: {root_mean_squared_error(y_te, lin_pred):.2f}")

# Ridge Regression
ridge_cv = GridSearchCV(
    Pipeline([("scaler", StandardScaler()), ("reg", Ridge())]),
    param_grid={"reg__alpha": alphas},
    scoring="r2",
    cv=5
)
ridge_cv.fit(X_tr, y_tr)
ridge_pred = ridge_cv.predict(X_te)
print(f"Ridge (best alpha={ridge_cv.best_params_['reg__alpha']}) -> CV R2: {ridge_cv.best_score_:.4f}, Test R2: {r2_score(y_te, ridge_pred):.4f}, MAE: {mean_absolute_error(y_te, ridge_pred):.2f}, RMSE: {root_mean_squared_error(y_te, ridge_pred):.2f}")

# (3c) Lasso Regression
lasso_cv = GridSearchCV(
    Pipeline([("scaler", StandardScaler()), ("reg", Lasso(max_iter=10000))]),
    param_grid={"reg__alpha": alphas},
    scoring="r2",
    cv=5
)
lasso_cv.fit(X_tr, y_tr)
lasso_pred = lasso_cv.predict(X_te)
print(f"Lasso (best alpha={lasso_cv.best_params_['reg__alpha']}) -> CV R2: {lasso_cv.best_score_:.4f}, Test R2: {r2_score(y_te, lasso_pred):.4f}, MAE: {mean_absolute_error(y_te, lasso_pred):.2f}, RMSE: {root_mean_squared_error(y_te, lasso_pred):.2f}")

# Lasso zeroed-out coefficients
print("\n=== TASK 3(c): LASSO COEFFICIENTS ===")
lasso_coefs = lasso_cv.best_estimator_.named_steps["reg"].coef_
for feat, coef in zip(spend_cols, lasso_coefs):
    status = "ZEROED OUT" if coef == 0 else f"{coef:.3f}"
    print(f"  {feat}: {status}")

# (3d) Stability experiment across five 80% subsamples
print("\n=== TASK 3(d): STABILITY EXPERIMENT (COEF OF hours_watched_per_week) ===")
idx_hours = spend_cols.index("hours_watched_per_week")
lin_hours_coefs = []
ridge_hours_coefs = []

for k in range(5):
    X_sub = X_tr.sample(frac=0.80, random_state=k)
    y_sub = y_tr.loc[X_sub.index]

    m_lin = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
    m_lin.fit(X_sub, y_sub)
    lin_hours_coefs.append(m_lin.named_steps["reg"].coef_[idx_hours])

    m_ridge = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=50))])
    m_ridge.fit(X_sub, y_sub)
    ridge_hours_coefs.append(m_ridge.named_steps["reg"].coef_[idx_hours])

print(f"Linear std (ddof=0): {np.std(lin_hours_coefs, ddof=0):.2f} (Ref: ~1.95)")
print(f"Ridge(alpha=50) std (ddof=0): {np.std(ridge_hours_coefs, ddof=0):.2f} (Ref: ~1.00)")

# Task 4: Revenue at Risk & Top 15 Priority List (480 Test Subscribers)

print("\n=== TASK 4: TOP 15 RETENTION PRIORITY LIST ===")
best_ridge = ridge_cv.best_estimator_

# Merge test_scores with subscribers and segments
test_full = test_scores.merge(subscribers, on=["subscriber_id", "churned"], how="left")
test_full["predicted_next_recharge_inr"] = best_ridge.predict(test_full[spend_cols]).round(2)
test_full["revenue_at_risk_inr"] = (test_full["churn_probability"] * test_full["predicted_next_recharge_inr"]).round(2)

# Sort highest revenue_at_risk_inr first and take top 15
top15 = test_full.sort_values("revenue_at_risk_inr", ascending=False).head(15).copy()

priority_cols = [
    "subscriber_id", "churn_probability", "predicted_next_recharge_inr",
    "revenue_at_risk_inr", "segment_name", "churned"
]
priority_df = top15[priority_cols]
priority_df.to_csv("outputs/retention_priority.csv", index=False)

print(priority_df.to_string(index=False))
print(f"\nTotal revenue at risk across all 480 test subscribers: INR {test_full['revenue_at_risk_inr'].sum():,.2f}")
print(f"Top 15 sum of revenue at risk: INR {priority_df['revenue_at_risk_inr'].sum():,.2f}")
print(f"Churned count in Top 15 (must be >= 8): {int(priority_df['churned'].sum())} of 15")
print("Saved outputs/retention_priority.csv!")
