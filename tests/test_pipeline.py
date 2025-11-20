from app.modules.feature_engineering import build_feature_vector, MODEL_FEATURES
from app.modules.data_input import ExampleRequest
from app.modules.preprocessing import preprocess_input


def test_feature_vector_keys():
    features = build_feature_vector(ExampleRequest)
    for key in MODEL_FEATURES:
        assert key in features


def test_preprocess_dataframe_shape():
    df = preprocess_input(ExampleRequest)
    assert df.shape[0] == 1
    assert list(df.columns) == MODEL_FEATURES
