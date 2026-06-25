import pandas as pd
import joblib

# Load trained model
model = joblib.load("tox_model.pkl")

# Load test data
test_df = pd.read_csv(r"C:\Users\rushi\Downloads\archive\test.csv")

# Make predictions
predictions = model.predict(test_df["comment_text"])

# Create submission dataframe
submission = pd.DataFrame(
    predictions,
    columns=[
        "toxic",
        "severe_toxic",
        "obscene",
        "threat",
        "insult",
        "identity_hate"
    ]
)

# Add ID column
submission.insert(0, "id", test_df["id"])

# Save predictions
submission.to_csv("predictions.csv", index=False)

print("Predictions saved to predictions.csv")
print(submission.head())