# mlops_abd_26
### Задача 
Cоздать простой сервис для получения предсказаний цены жилья в Airbnb с предварительным обучением модели
### Данные: 
Данные о цене жилья на сайте Airbnb. Используемые признаки:
* latitude: широта жилья
* longitude: долгота жилья
* accommodates: вместимость жилья
* bathrooms: количество ванных комнат 
* bedrooms: количество спален
* beds: количество кроватей
* minimum_nights: минимум суток, на которое можно арендовать жилье
* neighbourhood_cleansed: район расположения жилья
* property_type: тип собственности
* room_type: категория жилья
### Структура:
* 01_training.ipynb: обучение модели
* 02_pipeline.ipynb: использование pipeline для обучения модели
* compose.yaml: инструкция для docker для обучения модели и вызова api
* train.py: обучение модели для docker
* app.py: создание и запуск FastAPI приложения
* Dockerfile.train: dockerile для обучения модели
* Dockerfile.api: dockerile для приложения
### Инструкции
* Для запуска 01_training.ipynb необходимо иметь файл secretkeys c ключами для доступа в S3
* Также необходимо иметь '.env' файл с этими же ключами, чтобы запустить 02_pipeline.ipynb и docker
* Для получения предсказаний используйте следующий шаблон (пишите код в python):

```
import json
# Создаём данные в json формате
data = {
    "rows": [
        {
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
            "latitude": 40.712800,
            "longitude": -74.006000,
            "accommodates": 4,
            "bathrooms": 2.0,
            "bedrooms": 2.0,
            "beds": 3.0,
            "minimum_nights": 2,
            "neighbourhood_cleansed": "Manhattan",
            "property_type": "Entire apartment",
            "room_type": "Entire home/apt"
        }
    ]
}

# Загружаем данные в json файл
with open("request.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4, ensure_ascii=False)


url = "http://127.0.0.1:8023/predict"

# Передаём url с данными и получаем предсказания
response = requests.post(url, json=data) 
print("Ответ:", response.json())
```


* 03_mlflow: файл с применением библиотеки mlflow для регистрации экспериментов
* Директория tests содержит 4 test_ файла с тестированием:
    - test_app.py: тест POST /predict (проверка работоспособности сервиса)
    - test_features.py: тест чтения/подготовки данных (проверка наличия всех нужных колонок)
    - test_pipeline.py: тест сохранения/загрузки Pipeline с совпадением предсказаний
    - test_transformations.py:  тест преобразований (заполнение пропусков медианой) и количества предсказаний Pipeline
* .github/workflows/tests.yaml: workflow для Github Actions
* streamlit_app.py: интерфейс анализа результатов инференса (метрики, статистика предсказаний, распределение значений, boxplot, сравнение предсказаний в базовой и новой выборках):
    - Файл с базовыми предсказаниями должен содержать колонку "predictions" с предсказаниями. Также он может содержать колонку "true_values" с истинными метками, чтобы посчитать метрики качества
    - Файл с новыми предсказаниями должен содержать колонку "predictions" с предсказаниями. Использование других колонок (если вдруг такие будут) не предполагается
