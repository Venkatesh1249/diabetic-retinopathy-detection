import joblib

paths = {
    "Original SVM": "results/models/svm_model.pkl",
    "PCA Gamma SVM": "results/improvement_experiments/gamma_optimization/best_gamma_svm.pkl"
}

for name, path in paths.items():
    print("\n------------------------------")
    print(name)
    print("------------------------------")

    model = joblib.load(path)

    print("Model type:", type(model))
    print("Decision function:", hasattr(model, "decision_function"))
    print("Probability support:", getattr(model, "probability", "Not available"))
    print("Classes:", getattr(model, "classes_", "Not available"))
    print("Pipeline steps:", getattr(model, "named_steps", "Not a pipeline"))
