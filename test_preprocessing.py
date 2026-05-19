from src.preprocessing import load_data

df = load_data("data/train.csv")

print(df.head())

print(df["label"].value_counts())