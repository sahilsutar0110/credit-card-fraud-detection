import pandas as pd

def load_data(path):
    df = pd.read_csv(path)

    print("Dataset Shape:", df.shape)
    print("\nColumns:\n", df.columns)
    print("\nClass Distribution:\n", df["Class"].value_counts())

    return df