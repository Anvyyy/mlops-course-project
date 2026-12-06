import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError
from catboost import CatBoostRegressor
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline


RANDOM_SEED = 42
S3_BUCKET = 'mlops26-course-bucket'
S3_KEY = 'prepared/listings.csv'


def read_s3_csv(bucket, key):
    s3 = boto3.client(
        's3',
        endpoint_url='https://storage.yandexcloud.net',
        region_name='ru-central1',
    )
    response = s3.get_object(Bucket=bucket, Key=key)
    with response['Body'] as body:
        return pd.read_csv(body)


def read_data(bucket, key, local_path=None):
    try:
        return read_s3_csv(bucket, key)
    except (BotoCoreError, ClientError, OSError) as error:
        if local_path is None:
            raise
        print(f'{error}: читаю локальный CSV {local_path}', flush=True)
        return pd.read_csv(local_path)


def build_pipeline():
    features = [
        'latitude', 'longitude', 'accommodates', 'bathrooms',
        'bedrooms', 'beds', 'minimum_nights',
        'neighbourhood_cleansed', 'property_type', 'room_type',
    ]
    select_features = ColumnTransformer(
        [('features', 'passthrough', features)],
        remainder='drop',
        verbose_feature_names_out=False,
    ).set_output(transform='pandas')

    cat_features = ('neighbourhood_cleansed', 'property_type', 'room_type')
    catboost = CatBoostRegressor(
        loss_function='RMSE',
        depth=14,
        iterations=2200,
        learning_rate=0.14616245259933597,
        cat_features=cat_features,
        random_seed=RANDOM_SEED,
        verbose=False,
        allow_writing_files=False,
        thread_count=4,
    )
    regressor = TransformedTargetRegressor(
        regressor=catboost,
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return Pipeline([
        ('select_features', select_features),
        ('regressor', regressor),
    ])


def main():
    load_dotenv('.env')
    df = read_data(S3_BUCKET, S3_KEY).drop_duplicates()
    print(f'Прочитано из S3 после удаления полных дублей: {len(df)} строк', flush=True)

    df['snapshot_date'] = pd.to_datetime(df['snapshot_date'])
    month = df['snapshot_date'].dt.month
    train = pd.concat([df[month == 3], df[month == 6]], ignore_index=True)
    test = df[month == 9]

    X_train = train.drop(columns='price')
    y_train = train['price']
    X_test = test.drop(columns='price')
    y_test = test['price']

    print(f'Обучение на марте и июне: {len(train)} строк', flush=True)
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    print(f'MAE на сентябре: {mean_absolute_error(y_test, predictions):.2f}', flush=True)

    model_path = Path(os.environ.get('MODEL_PATH', 'artifacts/model.pkl'))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open('wb') as file:
        pickle.dump(pipeline, file)
    print(f'Модель сохранена в {model_path}', flush=True)


if __name__ == '__main__':
    main()
