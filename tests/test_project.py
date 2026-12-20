import pandas as pd
import pytest
import train
import pickle
import numpy as np
from fastapi.testclient import TestClient
from fastapi_app import app



def test_read_local_csv(tmp_path, monkeypatch):
    csv_path = tmp_path / 'listings.csv'
    csv_path.write_text(
        'listing_id,price\n'
        '10,100.0\n'
        '11,170.0\n',
        encoding='utf-8',
    )

    expected = pd.DataFrame({
        'listing_id': [10, 11],
        'price': [100.0, 170.0],
    })

    def s3_not_found(bucket, key):
        raise OSError('Сбой S3')

    monkeypatch.setattr(train, 'read_s3_csv', s3_not_found)

    actual = train.read_data('test-bucket', 'test.csv', local_path=csv_path)

    pd.testing.assert_frame_equal(actual, expected)

@pytest.fixture
def listings():
    return pd.DataFrame({
        'listing_id': [10, 11, 12, 13],
        'latitude': [51.50, 51.51, 51.52, 51.53],
        'longitude': [-0.12, -0.13, -0.14, -0.15],
        'accommodates': [2, 4, 3, 5],
        'bathrooms': [1.0, 1.5, 1.0, 2.0],
        'bedrooms': [1, 2, 2, 3],
        'beds': [1, 2, 3, 3],
        'minimum_nights': [1, 2, 2, 3],
        'neighbourhood_cleansed': ['Camden', 'Camden', 'Hackney', 'Hackney'],
        'property_type': ['Flat', 'Flat', 'House', 'House'],
        'room_type': ['Private room', 'Entire home/apt', 'Private room', 'Entire home/apt'],
        'price': [90.0, 170.0, 130.0, 210.0],
    })


@pytest.fixture
def test_pipeline(listings):
    pipeline = train.build_pipeline()
    pipeline.set_params(
        regressor__regressor__depth=2,
        regressor__regressor__iterations=3,
        regressor__regressor__thread_count=1,
    )

    X = listings.drop(columns='price')
    y = listings['price']
    return pipeline.fit(X, y)


def test_pipeline_features_and_predicts(listings, test_pipeline):
    inputs = listings.drop(columns='price').head(2)
    selected = test_pipeline.named_steps['select_features'].transform(inputs)
    predictions = test_pipeline.predict(inputs)

    assert selected.shape == (2, 10)
    assert 'listing_id' not in selected.columns
    assert predictions.shape == (2,)


@pytest.fixture
def model_path(tmp_path, test_pipeline):
    path = tmp_path / 'model.pkl'
    with path.open('wb') as file:
        pickle.dump(test_pipeline, file)

    return path


def test_save_pipeline(listings, test_pipeline, model_path):
    inputs = listings.drop(columns='price').head(2)
    expected = test_pipeline.predict(inputs)

    with model_path.open('rb') as file:
        restored_pipeline = pickle.load(file)

    actual = restored_pipeline.predict(inputs)
    np.testing.assert_allclose(actual, expected)


def test_post_predict(listings, test_pipeline, model_path, monkeypatch):
    monkeypatch.setenv('MODEL_PATH', str(model_path))
    payload = listings.drop(columns=['listing_id', 'price']).iloc[0].to_dict()
    expected = float(test_pipeline.predict(pd.DataFrame([payload]))[0])

    with TestClient(app) as client:
        response = client.post('/predict', json=payload)
    assert response.status_code == 200
    assert response.json()['prediction'] == pytest.approx(expected)