import lob_forecasting


def test_native_extension_is_importable() -> None:
    assert lob_forecasting.rust_version().count(".") == 2
