import jacquard._C


def test_runtime_import():
    assert jacquard._C.__name__ == "jacquard._C"
