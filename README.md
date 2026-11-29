# Fashion AI — Fashion-MNIST Clothing Classifier

A deep learning-based clothing classification application developed using PyTorch, Convolutional Neural Networks and Streamlit.

## Features

- Classification of ten fashion categories
- Baseline and improved CNN architectures
- Batch normalization, dropout and data augmentation
- Image upload and sample image prediction
- Image preprocessing visualization
- Confidence scores and class probability analysis
- Model performance and comparison dashboards
- Downloadable prediction reports
- Automated testing using Pytest

## Dataset

Fashion-MNIST contains 70,000 grayscale clothing images with dimensions of 28 × 28 pixels.

| Dataset | Images |
|---|---:|
| Training | 54,000 |
| Validation | 6,000 |
| Testing | 10,000 |

## Technology Stack

Python, PyTorch, Torchvision, Streamlit, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Pillow and Pytest.

## Run Locally

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Limitations

The model is trained on Fashion-MNIST images. Predictions on real-world clothing photographs may be less accurate due to differences in image quality, lighting and background.