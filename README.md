# Breast cancer classification

**A machine learning pipeline that compares four models on the Wisconsin Diagnostic dataset and serves the best one through a web app and API.**

A learning project by [Aziz Messaoud](https://github.com/azizmessaoud). It is not a medical tool.

## Results

The test set has 171 of the 569 samples: 107 benign and 64 malignant.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | Cancers missed |
|---|---:|---:|---:|---:|---:|---:|
| **Neural network (MLP)** | **0.977** | **1.000** | **0.938** | **0.968** | 0.988 | **4 of 64** |
| SVM | 0.971 | 1.000 | 0.922 | 0.959 | 0.995 | 5 of 64 |
| Gradient boosting | 0.965 | 1.000 | 0.906 | 0.951 | **0.997** | 6 of 64 |
| Random forest | 0.953 | 0.967 | 0.906 | 0.935 | 0.994 | 6 of 64 |

Recall matters most here, because a missed cancer is worse than a false alarm. The neural network missed the fewest and raised no false alarms on this test set. The models are only one or two missed cases apart, so the ranking could change with another split.

![ROC curve of the neural network](models/neural_network_roc_curve.png)

## How it works

```mermaid
flowchart LR
    A["569 samples<br/>30 features"] --> B["Clean and split<br/>70 / 30, stratified"]
    B --> C["Standardise"]
    C --> D["PCA<br/>30 to 15 components"]
    D --> E["Train 4 models<br/>5-fold grid search"]
    E --> F["Flask app<br/>and API"]
```

The scaler and PCA are fitted on the training data only, so nothing from the test set leaks into training.

## Run it

```bash
git clone https://github.com/azizmessaoud/breast-cancer-ml.git
cd breast-cancer-ml
pip install -r requirements.txt

python main.py --step 1   # load and explore
python main.py --step 2   # clean, split, standardise
python main.py --step 3   # PCA
python main.py --step 4   # train and evaluate
python app.py             # open http://localhost:5000
```

`GET /features` lists the 30 inputs in order. `POST /predict` takes `{"values": [30 numbers]}` and returns:

```json
{"confidence": 0.9999995898892599, "diagnosis": "Malignant", "label": 1, "model": "neural_network"}
```

Run the checks with `python test_modules.py`.

## Limits

- The dataset is small and well studied, so high scores are expected.
- The best model was chosen on the same test set reported above, which makes its score slightly optimistic. Cross-validating the final choice is the next step.
- No model was tested on data from another hospital.

## Where to look

| Path | Content |
|---|---|
| [`src/`](src) | Data loading, preprocessing, PCA, training and evaluation |
| [`main.py`](main.py) | Runs the pipeline step by step |
| [`app.py`](app.py) | Web app and API |
| [`models/metrics.json`](models/metrics.json) | Saved results and settings |
| [`SETUP_GUIDE.md`](SETUP_GUIDE.md) | Detailed setup |

**Tools:** Python, scikit-learn, Pandas, Flask, Matplotlib.
