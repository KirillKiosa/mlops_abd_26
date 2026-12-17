import pandas as pd

# Проверка на наличие нужных колонок
def prepare_features(data):
    columns = ['latitude', 'longitude', 'accommodates', 'bathrooms', 'bedrooms', 'beds', 'minimum_nights', 'neighbourhood_cleansed', 'property_type', 'room_type']
    missing = [name for name in columns if name not in data.columns]
    if missing:
        raise ValueError(f"Не хватает столбцов: {missing}")
    return data.loc[:, columns].copy()

def test_select_features():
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
            "room_type": "Entire home/apt"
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
            "room_type": "Entire home/apt"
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
            "room_type": "Entire home/apt"
        }
     ]
    data = pd.DataFrame(aparts)

    result = prepare_features(data)

    assert list(result.columns) == ['latitude', 'longitude', 'accommodates', 'bathrooms', 'bedrooms', 'beds', 'minimum_nights', 'neighbourhood_cleansed', 'property_type', 'room_type']
    assert result.shape == (3, 10)
