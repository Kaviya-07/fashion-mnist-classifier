import pytest

from streamlit.testing.v1 import AppTest

from src.config import BASE_DIR


APP_PATH = BASE_DIR / "app.py"


@pytest.fixture
def app():

    return AppTest.from_file(
        str(APP_PATH),
        default_timeout=60
    ).run()


def test_application_starts(app):

    assert len(app.exception) == 0


def test_sidebar_navigation(app):

    expected = [
        "Image Classification",
        "Model Performance",
        "Model Comparison",
        "About Project"
    ]

    assert app.sidebar.radio[0].options == expected


def test_classification_page(app):

    app.sidebar.radio[0].set_value(
        "Image Classification"
    ).run()

    assert len(app.exception) == 0

    assert any(
        item.value == "Input Image"
        for item in app.subheader
    )


def test_model_performance_page(app):

    app.sidebar.radio[0].set_value(
        "Model Performance"
    ).run()

    assert len(app.exception) == 0


def test_model_comparison_page(app):

    app.sidebar.radio[0].set_value(
        "Model Comparison"
    ).run()

    assert len(app.exception) == 0


def test_about_page(app):

    app.sidebar.radio[0].set_value(
        "About Project"
    ).run()

    assert len(app.exception) == 0

    assert any(
        item.value == "Project Overview"
        for item in app.subheader
    )


def test_classify_without_image(app):

    buttons = [
        button
        for button in app.button
        if button.label == "Classify Image"
    ]

    assert len(buttons) == 1

    assert buttons[0].disabled is True


def test_sample_image_classification(app):

    source_radio = next(
        radio
        for radio in app.radio
        if radio.label == "Select image source"
    )

    source_radio.set_value(
        "Sample Image"
    ).run()

    assert len(app.exception) == 0

    classify_button = next(
        button
        for button in app.button
        if button.label == "Classify Image"
    )

    assert classify_button.disabled is False

    classify_button.click().run(
        timeout=60
    )

    assert len(app.exception) == 0

    assert app.session_state[
        "prediction_result"
    ] is not None

    assert any(
        item.value == "Classification completed successfully!"
        for item in app.success
    )