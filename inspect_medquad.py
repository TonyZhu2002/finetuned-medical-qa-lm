import pandas as pd

df = pd.read_csv("medquad.csv")
print(df.columns)
print(df.head(2))
print("Total rows:", len(df))
