import os
def test_artifacts_exist():
    assert os.path.exists("model/vectorizer.pkl")
    assert os.path.exists("model/model.pkl")