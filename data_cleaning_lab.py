# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Question for dataset:
# Does having prior work experience (workex) affect a student’s likelihood of getting placed (status)?

# Independent Business Metric for Problem:
# An IBM for this problem may be the number of hiring opportunities in a given year.

# %%
#Reading in dataset and seeing its features
data = pd.read_csv("Placement_Data_Full_Class.csv")
data.head()
data.info()
data.describe()

# %%
# List of categorical variables
categorical_vars = ['gender', 'ssc_b', 'hsc_b', 'hsc_s', 'degree_t', 'workex', 'specialisation', 'status']

# Converting to category
for var in categorical_vars:
    data[var] = data[var].astype('category')
print(data.dtypes)

# %%
# Checking value counts of each category
for var in categorical_vars:
    print(f"\n{var} value counts:")
    print(data[var].value_counts())

# %% #Hot Encoding
categorical_vars = ['gender', 'ssc_b', 'hsc_b', 'hsc_s', 'degree_t', 'workex', 'specialisation']
data_encoded = pd.get_dummies(data, columns=categorical_vars, drop_first=True)

print(data_encoded.head())
print(data_encoded.columns)

# %%
#List of numeric data
continuous_vars = ['ssc_p', 'hsc_p', 'degree_p', 'etest_p', 'mba_p', 'salary']
from sklearn.preprocessing import MinMaxScaler
# Calculating the minimum and maximum values for each column and rescaling all values to 0 and 1.
scaler = MinMaxScaler()

# Fitting and transforming numeric columns
data_encoded[continuous_vars[:-1]] = scaler.fit_transform(data_encoded[continuous_vars[:-1]])
print(data_encoded.head())

# %%
# Dropping columns that aren't relevant
data_encoded = data_encoded.drop(columns=['sl_no', 'salary', 'status'])

print(data_encoded.head())
print(data_encoded.columns)

# %%
# Creating target variable
data_encoded['target'] = data['status'].apply(lambda x: 1 if x == 'Placed' else 0)

print(data_encoded['target'].value_counts())

# %%
from sklearn.model_selection import train_test_split

# Splitting the data
train_data, temp_data = train_test_split(
    data_encoded, 
    test_size=0.4,          
    stratify=data_encoded['target'], 
    random_state=42
)

tune_data, test_data = train_test_split(
    temp_data, 
    test_size=0.5,          
    stratify=temp_data['target'], 
    random_state=42
)

print(f"Train: {len(train_data)}, Tune: {len(tune_data)}, Test: {len(test_data)}")
print("Train target distribution:\n", train_data['target'].value_counts(normalize=True))
print("Tune target distribution:\n", tune_data['target'].value_counts(normalize=True))
print("Test target distribution:\n", test_data['target'].value_counts(normalize=True))

# What do your instincts tell you about the data. Can it address your problem, what areas/items are you worried about? 
# Yes the data can address my problem very well, the only thing I'm worried about is the fact that placement relies on so much more than just work experience and it may not even end up being useful to explore the relation. There are also more students placed than not, which could result in some bias.


## Dataset Two

# Question: 
# Do smaller colleges graduate students at higher rates than larger colleges?

# Independent Business Metric:
# An IBM for my question could be the Faculty-to-student ratio as smaller ratios often allow more attention per student.

# %%
# Reading dataset and inspecting rows
data = pd.read_csv("cc_institution_details.csv")
print(data.head())
print(data.info())

# Classifying variables
target_var = 'vsa_grad_after6_transfer'
size_var = 'student_count'
categorical_vars = ['control', 'level', 'state', 'hbcu', 'flagship']
numeric_vars = ['student_count', 'cohort_size', 'awards_per_value', 'awards_per_state_value', 'awards_per_natl_value', target_var]


# %%
# Converting categorical variables to 'category'
for var in categorical_vars:
    data[var] = data[var].astype('category')

# Converting numeric variables to floats
for var in numeric_vars:
    data[var] = pd.to_numeric(data[var], errors='coerce')
    
print(data.dtypes)

# Counting missing values for key variables
print(data[numeric_vars].isnull().sum())
print(data[categorical_vars].isnull().sum())

# %%
for var in categorical_vars:
    print(f"{var} value counts:")
    print(data[var].value_counts())
    print("\n")

# %%
# Collapsing data that isn't necessary
top_states = data['state'].value_counts().nlargest(10).index
data['state'] = data['state'].apply(lambda x: x if x in top_states else 'Other')
data['state'] = data['state'].astype('category')

# Fill missing HBCU and flagship values with 'No'
data['hbcu'] = data['hbcu'].cat.add_categories('No').fillna('No')
data['flagship'] = data['flagship'].cat.add_categories('No').fillna('No')

# %%
# One-hot encoding categorical variables
data_encoded = pd.get_dummies(data, columns=categorical_vars, drop_first=True)

print(data_encoded.head())
print(f"Number of columns after one-hot encoding: {data_encoded.shape[1]}")


# %%
## Calculating the minimum and maximum values for each column and rescaling all values to 0 and 1.
from sklearn.preprocessing import MinMaxScaler

continuous_vars = ['student_count', 'cohort_size', 'awards_per_value', 
                   'awards_per_state_value', 'awards_per_natl_value']

scaler = MinMaxScaler()
data_encoded[continuous_vars] = scaler.fit_transform(data_encoded[continuous_vars])
print(data_encoded[continuous_vars].head())

# %%
# Dropping unnecessary columns 
drop_cols = ['index', 'unitid', 'chronname', 'city', 'basic', 'long_x', 'lat_y', 'site']
data_encoded = data_encoded.drop(columns=drop_cols, errors='ignore')
print(data_encoded.columns)
print(data_encoded.shape)

# %%
target_var = 'vsa_grad_after6_transfer'
print(data_encoded[target_var].describe())

# %%
# Summary statistics
print(data_encoded[target_var].describe())

# %%
from sklearn.model_selection import train_test_split

# Defining predictors 
X = data_encoded.drop(columns=['vsa_grad_after6_transfer'])
y = data_encoded['vsa_grad_after6_transfer']

#Splitting data
# 70% train, 30% temp
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)

#  50% tune, 50% test 
X_tune, X_test, y_tune, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Checking sizes
print(f"Train: {X_train.shape}, Tune: {X_tune.shape}, Test: {X_test.shape}")


