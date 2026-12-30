import pytest
from jacquard import DType, Encoding


def test_fp8_requires_scale():
    with pytest.raises(ValueError, match="scale"):
        Encoding(DType.e4m3)
