# Import Libraries
import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn_features.transformers import DataFrameSelector

# Reading Dataset
File_Path = os.path.join(os.getcwd(),'train.csv')
df = pd.read_csv(File_Path)


df.columns = df.columns.str.replace(' ', '_')
df.columns=df.columns.str.lower()

df.rename(columns={'class': 'travel_class'}, inplace=True)
df.rename(columns={'departure/arrival_time_convenient': 'departure_arrival_time_convenient'}, inplace=True)
df.rename(columns={'on-board_service': 'onboard_service'}, inplace=True)

df.drop(["unnamed:_0", "id"], axis = 1, inplace = True)

X =df.drop(columns=['satisfaction'], axis=1)
y = df['satisfaction']

# Feature Selection
# Feature Selection is a techinque of finding out the features that contribute the most to our model i.e. the best predictors.
X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=.20, shuffle=True, random_state=45, stratify=y)

num_cols = df.select_dtypes(include='number').columns.to_list()
categ_cols = df.select_dtypes(include='object').columns.tolist()
categ_cols1 = X_train.select_dtypes(exclude='number').columns.tolist()


# Pipeline
# Create separate pipelines for numeric and categorical columns
# For Numeric
num_pipeline = Pipeline(steps=[
    ('selector',DataFrameSelector(num_cols)),
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

# For Categorical
categ_pipeline = Pipeline(steps=[
    ('selector',DataFrameSelector(categ_cols1)),
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('OHE', OneHotEncoder(sparse_output=False))
])


## all pipline
all_pipline = FeatureUnion(transformer_list=[
                ('numerical', num_pipeline),
                ('categorical', categ_pipeline)

])

_ = all_pipline.fit(X_train)

def process_new(X_new):
    df_new = pd.DataFrame([X_new])
    df_new.columns = X_train.columns

    # Adjust the Datatypes
    df_new['gender'] = df_new['gender'].astype('str')
    df_new['customer_type'] = df_new['customer_type'].astype('str')
    df_new['age'] = df_new['age'].astype('int')
    df_new['type_of_travel'] = df_new['type_of_travel'].astype('str')
    df_new['travel_class'] = df_new['travel_class'].astype('str')
    df_new['flight_distance'] = df_new['flight_distance'].astype('int')
    df_new['inflight_wifi_service'] = df_new['inflight_wifi_service'].astype('int')
    df_new['departure_arrival_time_convenient'] = df_new['departure_arrival_time_convenient'].astype('int')
    df_new['ease_of_online_booking'] = df_new['ease_of_online_booking'].astype('int')
    df_new['gate_location'] = df_new['gate_location'].astype('int')
    df_new['food_and_drink'] = df_new['food_and_drink'].astype('int')
    df_new['online_boarding'] = df_new['online_boarding'].astype('int')
    df_new['seat_comfort'] = df_new['seat_comfort'].astype('int')
    df_new['inflight_entertainment'] = df_new['inflight_entertainment'].astype('int')
    df_new['onboard_service'] = df_new['onboard_service'].astype('int')
    df_new['leg_room_service'] = df_new['leg_room_service'].astype('int')
    df_new['baggage_handling'] =df_new['baggage_handling'].astype('int')
    df_new['checkin_service'] =df_new['checkin_service'].astype('int')
    df_new['inflight_service'] = df_new['inflight_service'].astype('int')
    df_new['cleanliness'] = df_new['cleanliness'].astype('int')
    df_new['departure_delay_in_minutes'] = df_new['departure_delay_in_minutes'].astype('int')
    df_new['arrival_delay_in_minutes'] = df_new['arrival_delay_in_minutes'].astype('float')


    X_processed = all_pipline.transform(df_new)
    
    return X_processed

