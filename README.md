# mlops-course-project - учебный проект 2026 

Цель проекта - обучить модель на данных из S3 и сделать её предсказания доступными через FastAPI

Обучение и оценку модели сначала проверим в Jupyter Notebook

Для итогового запуска Docker Compose сначала обучит и сохранит модель, затем поднимет API, которое будет использовать её для предсказаний

## Обучение модели

Модель предсказывает цену за ночь по характеристикам объявления Airbnb
В `01_training.ipynb` сравниваются CatBoost и бейзлайн со средней ценой
Основная метрика - MAE в единицах цены

### Данные

Ноутбук читает `prepared/listings.csv` напрямую из бакета
`mlops26-course-bucket` в Yandex Object Storage через `boto3`

- Март 2026 — обучение моделей
- Июнь 2026 — подбор гиперпараметров и проверка вариантов
- Сентябрь 2026 — итоговая оценка

### Запуск ноутбука

1. Активируйте виртуальное окружение и установите зависимости:

   ```bash
   pip install boto3 pandas numpy python-dotenv scikit-learn catboost optuna ipykernel
   ```

2. Создайте `.env` в корне репозитория и подставьте выданные для курса ключи:

   ```dotenv
   AWS_ACCESS_KEY_ID=
   AWS_SECRET_ACCESS_KEY=
   ```

3. Откройте `01_training.ipynb` в VS Code, и выполните все ячейки


## Обучение в Docker

Создайте `.env` с ключами S3 по инструкции выше. Из корня репозитория запустите:

```bash
docker compose up --build --exit-code-from train train
```

Сервис `train` читает `prepared/listings.csv` из S3, обучает Pipeline на мартовских
и июньских данных и выводит MAE на сентябре. Затем он сохраняет модель в `/models/model.pkl` в общем томе `model_data` и завершается с кодом `0`


## Запуск обучения и API

Создайте `.env` с ключами S3 по инструкции выше. Из корня репозитория запустите:

```bash
docker compose up --build
```

Сервис `train` обучает Pipeline, сохраняет `/models/model.pkl` в общий том
и завершается с кодом `0`. После этого сервис `api` загружает модель
из того же тома и принимает запросы на `http://localhost:8000`.

### Проверка предсказания

Отправьте запрос из второго терминала:

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "latitude": 51.5111,
    "longitude": -0.19825,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 4,
    "neighbourhood_cleansed": "Kensington and Chelsea",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

Ответ содержит поле `prediction` с прогнозом цены за ночь.
Тот же запрос можно выполнить на странице `http://localhost:8000/docs`
через `POST /predict` → `Try it out`.