import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

df = pd.read_csv("data.csv")

col = "Category"

col_index = df.columns.get_loc(col)

encoder = OneHotEncoder(sparse=False, drop='first')
encoded = encoder.fit_transform(df[[col]])

encoded_cols = encoder.get_feature_names_out([col])

encoded_df = pd.DataFrame(encoded, columns=encoded_cols)

df = df.drop(col, axis=1)

for i, new_col in enumerate(encoded_cols):
    df.insert(col_index + i, new_col, encoded_df[new_col])

missing_values = df.isnull().sum()
missing_percent = (missing_values / len(df)) * 100

print("Missing Values:\n", missing_values)
print("\nMissing Percentage:\n", missing_percent)

num_imputer = SimpleImputer(strategy='mean')
cat_imputer = SimpleImputer(strategy='most_frequent')

num_cols = df.select_dtypes(include=['int64', 'float64']).columns
cat_cols = df.select_dtypes(include=['object']).columns

df[num_cols] = num_imputer.fit_transform(df[num_cols])
df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])

print("\nData after handling missing values:")
print(df.head())
