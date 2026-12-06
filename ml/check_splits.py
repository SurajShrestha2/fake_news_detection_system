import os
import pandas as pd

# find the root folder (one level above ml/)
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
folder = os.path.join(root, "data", "processed")

# load the three splits
train = pd.read_csv(os.path.join(folder, "train.csv"))
val = pd.read_csv(os.path.join(folder, "val.csv"))
test = pd.read_csv(os.path.join(folder, "test.csv"))

# check if any text appears in more than one split
train_texts = set(train["raw_text"])
val_texts = set(val["raw_text"])
test_texts = set(test["raw_text"])

print("Train and val overlap:", len(train_texts & val_texts))
print("Train and test overlap:", len(train_texts & test_texts))
print("Val and test overlap:", len(val_texts & test_texts))

# check for empty cleaned text
print("Empty cleaned_text in train:", train["cleaned_text"].isnull().sum())