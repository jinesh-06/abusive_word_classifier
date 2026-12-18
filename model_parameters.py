import joblib

bundle = joblib.load("models\svm_classifier\deberta_rbf_svm_nonlinear.joblib")

# 1. See what keys and object types are inside the dictionary
for key, value in bundle.items():
    print(f"Key: '{key}' -> Type: {type(value)}")

# 2. Inspect parameters of any scikit-learn object inside the dict
for key, value in bundle.items():
    if hasattr(value, "get_params"):
        print(f"\n--- Parameters for '{key}' ---")
        print(value.get_params())


# 3. Inspect learned parameters of any scikit-learn object inside the dict
import joblib

bundle = joblib.load(r"models\svm_classifier\deberta_rbf_svm_nonlinear.joblib")

pipeline = bundle["model"]
scaler = pipeline.named_steps["scaler"]
svm = pipeline.named_steps["svm"]

# 1. Saved metadata
print("Best C:", bundle["best_c"])
print("Best Gamma:", bundle["best_gamma"])
print("Feature count:", len(bundle["feature_columns"]))
print("Sample features:", bundle["feature_columns"][:10])

# 2. Learned StandardScaler parameters
print("Scaler mean (first 5):", scaler.mean_[:5])
print("Scaler scale/std (first 5):", scaler.scale_[:5])

# 3. Learned RBF SVC parameters
print("Classes:", svm.classes_)
print("Support vectors per class:", svm.n_support_)
print("Support vectors shape:", svm.support_vectors_.shape)
print("Dual coefficients shape:", svm.dual_coef_.shape)
print("Intercept:", svm.intercept_)

