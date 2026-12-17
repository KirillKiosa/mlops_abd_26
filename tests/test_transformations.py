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

# Проверяем заполнение пропусков
def test_train_median():
    train = pd.DataFrame({"bathrooms": [1, 2, np.nan, 1, 2, 2],
                          "bedrooms": [2, 3, np.nan, 2, 3, 2],
                          "beds": [1, 3, 2, np.nan, 2, 4],
                           "minimum_nights": [1, 2, 2, 3, 4, np.nan]})
    new_data = pd.DataFrame({"bathrooms": [1, np.nan],
                          "bedrooms": [2, np.nan],
                          "beds": [1, np.nan],
                           "minimum_nights": [3, np.nan]})
    imputer = SimpleImputer(strategy="median")
    imputer.fit(train)

    result = imputer.transform(new_data)

    np.testing.assert_allclose(result.ravel(), [1, 2, 1, 3, 2, 2, 2, 2])
    np.testing.assert_allclose(imputer.statistics_, [2, 2, 2, 2])

# Количество предсказаний
def test_transformation():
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

    df = get_data()
    model_pipe.fit(df.drop("price", axis = "columns"), df.price)
    pred = model_pipe.predict(df.drop("price", axis = "columns"))

    assert len(pred) == 3
