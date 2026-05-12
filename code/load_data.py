import pandas as pd

# file paths
clinical_file = "data/clinicalquestions.csv"
crowd_file = "data/crowdsourcedquestions.csv"

# load datasets
clinical_df = pd.read_csv(clinical_file, encoding="latin1")
crowd_df = pd.read_csv(crowd_file, encoding="latin1")

# add source column
clinical_df["source"] = "clinical"
crowd_df["source"] = "crowd"

# print column names to understand dataset
print("Clinical Columns:")
print(clinical_df.columns)

print("\nCrowd Columns:")
print(crowd_df.columns)

# merge datasets
combined_df = pd.concat([clinical_df, crowd_df], ignore_index=True)

print("\nTotal rows after merging:", len(combined_df))

# save merged dataset
combined_df.to_csv("combined_dataset.csv", index=False)

print("\nCombined dataset saved successfully!")