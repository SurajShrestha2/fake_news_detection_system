import os
import pandas as pd

# find the root folder (one level above ml/)
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# load the dataset
df = pd.read_csv(os.path.join(root, "data", "raw", "WELFake_Dataset.csv"))

# fill empty values with blank so we can count words
df["title"] = df["title"].fillna("")
df["text"] = df["text"].fillna("")

# count words in each article
df["word_count"] = df["text"].str.split().str.len()

# articles with less than 50 words
short_articles = df[df["word_count"] < 50]
print("Articles under 50 words:", len(short_articles))

# duplicate articles
print("Duplicate title+text:", df.duplicated(subset=["title", "text"]).sum())
print("Duplicate text only:", df.duplicated(subset=["text"]).sum())