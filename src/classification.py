try:
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    _SKLEARN_AVAILABLE = True
except Exception:
    _SKLEARN_AVAILABLE = False


def run_classification(df):
    """Run a simple RandomForest classification if sklearn is available.

    If sklearn is missing, this function will print a message and return.
    """
    print("Running classification...")

    if not _SKLEARN_AVAILABLE:
        print("scikit-learn is not installed; skipping classification.")
        return

    if "target" not in df.columns:
        print("No target column found. Skipping classification.")
        return

    X = df.drop("target", axis=1)
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2
    )

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)

    print("Classification Accuracy:", accuracy)


# Provide an explicit alias/export in case import machinery is confused
classification = run_classification
__all__ = ["run_classification"]