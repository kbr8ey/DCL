# %%

import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

# %%
# Loading data
def load_data(file_path):
    return pd.read_csv(file_path)
# %%
# Correcting variable types
def correct_types(data, categorical_vars, numeric_vars):
    for var in categorical_vars:
        data[var] = data[var].astype('category')
    for var in numeric_vars:
        data[var] = pd.to_numeric(data[var], errors='coerce')
    return data
# %%
# One-hot encoding categorical variables
def one_hot_encode(data, categorical_vars):
    return pd.get_dummies(data, columns=categorical_vars, drop_first=True)
# %%
# Normalizing continuous variables, scaling numeric variables to 0 to 1 using MinMaxScaler.
def normalize_continuous(data, continuous_vars):
    scaler = MinMaxScaler()
    data[continuous_vars] = scaler.fit_transform(data[continuous_vars])
    return data
# %%
# Split train/tune/test
def split_train_test(data, target_var, test_size=0.3, tune_size=0.5, random_state=42):
    X = data.drop(columns=[target_var])
    y = data[target_var]
    
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=test_size, random_state=random_state)
    X_tune, X_test, y_tune, y_test = train_test_split(X_temp, y_temp, test_size=tune_size, random_state=random_state)
    
    return X_train, y_train, X_tune, y_tune, X_test, y_test









# %%
# Placement dataset functions
# Collapse rare factor levels for Placement dataset
def collapse_levels_placement(data):
 
    if 'workex' in data.columns:
        # Only add 'No' if it does not exist
        if 'No' not in data['workex'].cat.categories:
            data['workex'] = data['workex'].cat.add_categories('No')
        # Fill missing values
        data['workex'] = data['workex'].fillna('No')
    return data

# %%
# Dropping unneeded columns 
def drop_columns_placement(data):
    drop_cols = ['sl_no', 'salary']  # sl_no is ID, salary may not be used
    return data.drop(columns=drop_cols, errors='ignore')
# %%
#Full pipeline function 
def prep_placement_pipeline(file_path):
    data = load_data(file_path)
    
    categorical_vars = ['gender','ssc_b','hsc_b','hsc_s','degree_t','workex','specialisation']
    numeric_vars = ['ssc_p','hsc_p','degree_p','etest_p','mba_p']
    
    data = correct_types(data, categorical_vars, numeric_vars)
    data = collapse_levels_placement(data)
    data = one_hot_encode(data, categorical_vars)
    data = normalize_continuous(data, numeric_vars)
    data = drop_columns_placement(data)
    
    # Target variable is status
    data['status_bin'] = data['status'].apply(lambda x: 1 if x=='Placed' else 0)
    
    return split_train_test(data, target_var='status_bin')






# %%
# Functions for College Dataset
# Collapse variables 
def collapse_levels_college(data, top_states=10):
    
    top_states_list = data['state'].value_counts().nlargest(top_states).index
    data['state'] = data['state'].apply(lambda x: x if x in top_states_list else 'Other')
    data['state'] = data['state'].astype('category')
    
    for var in ['hbcu','flagship']:
        data[var] = data[var].cat.add_categories('No').fillna('No')
    return data
# %%
# Drop unneeded columns for College dataset
def drop_columns_college(data):
    drop_cols = ['index','unitid','chronname','city','basic','long_x','lat_y','site']
    return data.drop(columns=drop_cols, errors='ignore')
# %%
# Full pipeline function 
def prep_college_pipeline(file_path):
    data = load_data(file_path)
    
    categorical_vars = ['control','level','state','hbcu','flagship']
    numeric_vars = ['student_count','cohort_size','awards_per_value','awards_per_state_value','awards_per_natl_value','vsa_grad_after6_transfer']
    
    data = correct_types(data, categorical_vars, numeric_vars)
    data = collapse_levels_college(data)
    data = one_hot_encode(data, categorical_vars)
    continuous_vars = ['student_count','cohort_size','awards_per_value','awards_per_state_value','awards_per_natl_value']
    data = normalize_continuous(data, continuous_vars)
    data = drop_columns_college(data)
    
    # Target variable is graduation rate
    return split_train_test(data, target_var='vsa_grad_after6_transfer')




# Placement dataset
X_train, y_train, X_tune, y_tune, X_test, y_test = prep_placement_pipeline("Placement_Data_Full_Class.csv")

# College dataset
X_train_col, y_train_col, X_tune_col, y_tune_col, X_test_col, y_test_col = prep_college_pipeline("cc_institution_details.csv")





# %%
# Testing pipeline
def test_pipeline(pipeline_func, file_path, target_var, continuous_vars=None):
    
    print(f"--- Running pipeline for: {file_path} ---")
    
    # Run pipeline
    X_train, y_train, X_tune, y_tune, X_test, y_test = pipeline_func(file_path)
    
    print("\nData splits shapes:")
    print("X_train:", X_train.shape)


