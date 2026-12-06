import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso
from sklearn.base import clone
from sklearn.metrics import mean_squared_error as mse, mean_absolute_error as mae
import random
import pickle
import boto3
import os

ACCESS_KEY = os.getenv("ACCESS_KEY")
KEY_ID = os.getenv("KEY_ID")

S3_BUCKET = "mlops26-course-bucket"
S3_KEY = "prepared/listings.csv"

s3 = boto3.client(
    "s3",
    endpoint_url="https://storage.yandexcloud.net",
    aws_access_key_id=KEY_ID,
    aws_secret_access_key=ACCESS_KEY,
    region_name="ru-central1",
)

data = s3.get_object(Bucket=S3_BUCKET, Key=S3_KEY)
df = pd.read_csv(data["Body"])

# Преобразуем дату в datetime
df['snapshot_date'] = pd.to_datetime(df['snapshot_date'])

# Отсортируем датафрейм по времени и уберём дубликаты, как делали ранее
df = df.sort_values(by = "snapshot_date", ascending = True)
df = df.drop_duplicates(subset = "listing_id", keep = "last").reset_index(drop = True)

# Деление на train и test
number_of_ads = len(df)
train_data = df.iloc[:int(0.7*number_of_ads)]
X_train = train_data.drop(["price", "listing_id", "snapshot_date"], axis = 1)
y_train = train_data["price"]

test_data = df.iloc[int(0.7*number_of_ads):]
X_test = test_data.drop(["price", "listing_id", "snapshot_date"], axis = 1)
y_test = test_data["price"]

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

random.seed(42)

model_pipe.fit(X_train, y_train)
pred = model_pipe.predict(X_test)
print(f"MAE на тесте: {round(mae(y_test, pred), 3)}")
print(f"RMSE на тесте: {round(mse(y_test, pred)**0.5, 3)}")

pickle.dump(model_pipe, open("/artifacts/model.pkl", 'wb'))
print("Модель сохранена")