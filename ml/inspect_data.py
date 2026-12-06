import pandas as pd

# load the dataset
df = pd.read_csv("data/raw/WELFake_Dataset.csv")

# shape of the data
print("Shape:", df.shape)

# column names
print("Columns:", list(df.columns))

# how many empty values in each column
print("Nulls:")
print(df.isnull().sum())

# how many fake (0) and real (1) articles
print("Label counts:")
print(df["label"].value_counts())

# fill empty text with blank so we can count words
df["text"] = df["text"].fillna("")
df["title"] = df["title"].fillna("")

# count words in each article
df["word_count"] = df["text"].str.split().str.len()

# find articles with less than 50 words
short_articles = df[df["word_count"] < 50]
print("Articles under 50 words:", len(short_articles))

# find duplicate articles
print("Duplicate title+text:", df.duplicated(subset=["title", "text"]).sum())