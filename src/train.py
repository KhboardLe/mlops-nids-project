import mlflow
import mlflow.sklearn
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# from src.preprocessing import load_data
from preprocessing import load_data

print("Loading data...")

df = load_data("data/train.csv")

print("Preparing features and labels...")

X = df.drop("label", axis=1)
y = df["label"]

print("Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Starting MLflow experiment...")

mlflow.set_experiment("NIDS_Project")

with mlflow.start_run():

    print("Training Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    print("Making predictions...")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\nAccuracy:")
    print(accuracy)

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nLogging metrics to MLflow...")

    mlflow.log_metric("accuracy", accuracy)

    mlflow.sklearn.log_model(
        model,
        "random_forest_model"
    )

    print("\nSaving model...")

    joblib.dump(
        model,
        "models/random_forest.pkl"
    )

    print("\nModel saved successfully.")