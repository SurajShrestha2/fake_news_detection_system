import os
import pandas as pd

# find the root folder (one level above ml/)
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# load the dataset
df = pd.read_csv(os.path.join(root, "data", "raw", "WELFake_Dataset.csv"))

# show 8 titles for each label
for label in [0, 1]:
    print("LABEL", label)
    print(df[df["label"] == label]["title"].dropna().sample(8, random_state=1).to_string())
    print()