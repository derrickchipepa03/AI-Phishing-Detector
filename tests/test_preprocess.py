from features.preprocess import preprocess_text
def test_preprocess_basic():
    t = preprocess_text("<b>Hello</b> visit https://example.com")
    assert "hello" in t and "url" in t