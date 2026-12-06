import os
import pandas as pd
from sklearn.model_selection import train_test_split
from preprocess import remove_datelines, clean_text

# find the root folder (one level above ml/)
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# load the dataset
df = pd.read_csv(os.path.join(root, "data", "raw", "WELFake_Dataset.csv"))
print("Start:", len(df))

# drop the extra index column
df = df.drop(columns=["Unnamed: 0"])

# the original file has the labels backwards, so we flip them
# after this: 0 = FAKE, 1 = REAL
df["label"] = 1 - df["label"]

# drop rows with empty title or text
df = df.dropna(subset=["title", "text"])
print("After dropping nulls:", len(df))

# remove publisher names and watermarks from the text
df["raw_text"] = df["text"].apply(remove_datelines)

# drop articles with less than 50 words
df["word_count"] = df["raw_text"].str.split().str.len()
df = df[df["word_count"] >= 50]
print("After dropping short articles:", len(df))

# remove duplicates BEFORE splitting
df = df.drop_duplicates(subset=["title", "raw_text"])
df = df.drop_duplicates(subset=["raw_text"])


print("After dropping duplicates:", len(df))
# make the cleaned text (this takes a minute or two)
print("Cleaning text...")
df["cleaned_text"] = df["raw_text"].apply(clean_text)


# also remove articles that look the same after cleaning
# (same words, only spacing or case was different)
df = df.drop_duplicates(subset=["cleaned_text"])
print("After cleaned_text dedupe:", len(df))

# keep only the columns we need
df = df[["title", "raw_text", "cleaned_text", "label"]]

# split: 70% train, 15% validation, 15% test
train, temp = train_test_split(
    df, test_size=0.30, random_state=42, stratify=df["label"]
)
val, test = train_test_split(
    temp, test_size=0.50, random_state=42, stratify=temp["label"]
)

# save the splits
out_folder = os.path.join(root, "data", "processed")
os.makedirs(out_folder, exist_ok=True)
train.to_csv(os.path.join(out_folder, "train.csv"), index=False)
val.to_csv(os.path.join(out_folder, "val.csv"), index=False)
test.to_csv(os.path.join(out_folder, "test.csv"), index=False)

# show the sizes and label counts
print("Train:", len(train))
print("Val:", len(val))
print("Test:", len(test))
print("Train labels (0=FAKE, 1=REAL):")
print(train["label"].value_counts())


# save a split log: which original row went to which split
log_parts = []
for name, part in [("train", train), ("val", val), ("test", test)]:
    # part.index is the row number in the original WELFake file
    log_parts.append(pd.DataFrame({"original_row": part.index, "split": name}))
split_log = pd.concat(log_parts)

# write down the seed we used
split_log["seed"] = 42

split_log.to_csv(os.path.join(out_folder, "split_log.csv"), index=False)
print("Split log saved:", len(split_log))