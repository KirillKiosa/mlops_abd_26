import pickle
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso
from sklearn.base import clone
from sklearn.metrics import mean_squared_error as mse, mean_absolute_error as mae

def get_data():
    aparts = [{
            "latitude": 51.511100,
            "longitude": -0.198250,
            "accommodates": 2,
            "bathrooms": 1.0,
            "bedrooms": 1.0,
            "beds": 1.0,
            "minimum_nights": 4,
            "neighbourhood_cleansed": "Kensington and Chelsea",
            "property_type": "Entire rental unit",
            "room_type": "Entire home/apt",
            "price" : 260
        },
        {
            "latitude": 51.390740,
            "longitude": -0.273480,
            "accommodates": 2,
            "bathrooms": 1,
            "bedrooms": 1,
            "beds": 1,
            "minimum_nights": 1,
            "neighbourhood_cleansed": "Kingston upon Thames",
            "property_type": "Entire condo",
            "room_type": "Entire home/apt",
            "price": 255
        },
        {
            "latitude": 51.599540,
            "longitude": -0.064500,
            "accommodates": 6,
            "bathrooms": 1.5,
            "bedrooms": 3,
            "beds": 4,
            "minimum_nights": 2,
            "neighbourhood_cleansed": "Haringey",
            "property_type": "Entire home",
            "room_type": "Entire home/apt",
            "price": 250
        }
     ]

    return pd.DataFrame(aparts)

def build_pipeline():
    numeric_columns = ['latitude', 'longitude', 'accommodates',
           'bathrooms', 'bedrooms', 'beds', 'minimum_nights']

    category_columns = ["neighbourhood_cleansed", "property_type", "room_type"]

    numeric_pipeline = Pipeline([
        ('fill', SimpleImputer(strategy='median', add_indicator=True))
    ])

    categorical_pipeline = Pipeline([
        ('fill', SimpleImputer(strategy='constant', fill_value='missing')),
        ('encode', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer([
        ('numbers', numeric_pipeline, numeric_columns),
        ('category', categorical_pipeline, category_columns)
    ])

    model_pipe = Pipeline([
    ('prepare', clone(preprocessor)),
    ('model', Lasso(alpha=0.2))
])

    return model_pipe

def test_saved_pipeline():
    model_pipe = build_pipeline()
    df = get_data()
    X = df.drop("price", axis = "columns")
    y = df.price
    model_pipe.fit(X, y)

    pickle.dump(model_pipe, open("model.pkl", 'wb'))

    load_model = pickle.load(open("model.pkl", 'rb'))

    np.testing.assert_array_equal(
        model_pipe.predict(X), load_model.predict(X),
    )
