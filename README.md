# Applied Machine Learning Lab

A curated collection of hands-on machine learning pipelines covering **Computer Vision**, **Tabular Gradient Boosting**, and **Classical NLP**, built in Python with TensorFlow/Keras, XGBoost, and Scikit-Learn.

## Modules

| Module | Domain | Modeling Approach | Key Highlights |
| --- | --- | --- | --- |
| [`digit-recognizer-cnn/`](./digit-recognizer-cnn) | Computer Vision | 5-Fold Stratified Keras CNN Ensemble | Dual Conv2D + BatchNorm + Dropout blocks, `ImageDataGenerator` augmentation, `ReduceLROnPlateau`, ensembled inference. |
| [`heart-disease-xgboost/`](./heart-disease-xgboost) | Tabular Classification | 5-Fold Stratified XGBoost Ensemble | Custom feature engineering, categorical label encoding, mean imputation, **88.80% K-Fold CV accuracy**. |
| [`spam-detector-nlp/`](./spam-detector-nlp) | Text Classification | Scikit-Learn `Pipeline` (`TF-IDF` + `MultinomialNB`) | Packaged modular architecture (`pyproject.toml`) with `pytest` unit tests for data loading and text preprocessing. |

## Repository Structure

```text
applied-ml-lab/
├── digit-recognizer-cnn/
│   ├── src/
│   │   ├── step1_eda.py
│   │   ├── step2_train.py
│   │   └── step3_predict.py
│   └── requirements.txt
├── heart-disease-xgboost/
│   ├── src/
│   │   ├── feature_engineering.py
│   │   ├── step1_eda.py
│   │   ├── step2_train.py
│   │   └── step3_predict.py
│   └── requirements.txt
└── spam-detector-nlp/
    ├── src/spam_detector/
    │   ├── data_loader.py
    │   ├── preprocess.py
    │   ├── model.py
    │   └── train.py
    ├── tests/
    │   ├── test_data_loader.py
    │   └── test_preprocess.py
    ├── data/dummy_data.tsv
    ├── pyproject.toml
    └── pytest.ini
```

## Quick Start

Large Kaggle CSV datasets and trained model weights (`.keras`, `.pkl`) are excluded via `.gitignore`. Place the corresponding competition datasets in each module's `data/` folder before running training scripts, or run the NLP unit tests directly:

```bash
cd spam-detector-nlp
pip install -e . pytest
pytest
```
