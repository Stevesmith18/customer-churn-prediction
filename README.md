# Customer Churn Prediction

Predicts whether a telecom customer is likely to leave, based on their services, contract and charges. The project has a notebook that trains the model and a Streamlit app where you can enter a customer's details and get a prediction.

Built with Python, pandas, scikit-learn, XGBoost, imbalanced-learn, Streamlit and Plotly.

## Results

The data was split 80/20. These figures are for the 1,409 customers the model did not see during training:

| Measure | Result |
| --- | --- |
| Accuracy | 76.8% |
| Customers who left that the model found (recall) | 62.8% |
| "Will churn" predictions that were correct (precision) | 55.6% |
| ROC AUC | 0.83 |

Accuracy alone can be misleading here. About 73.5% of customers stayed, so always answering "will stay" would score 73.5% while finding nobody who left. This model finds 235 of the 374 customers who left, and wrongly flags 188 who stayed.

Contract type is by far the most important feature in the model.

## How it works

1. **Data:** the Telco Customer Churn dataset, with 7,043 customers and 19 features.
2. **Cleaning:** the customer ID is removed and blank total charges are set to 0.
3. **Encoding:** text values are converted to numbers.
4. **Balancing:** customers who stayed outnumber those who left by 2.77 to 1, so SMOTE adds synthetic examples of leavers. It is applied to the training data only, which keeps the test fair.
5. **Training:** an XGBoost classifier with 100 trees and a maximum depth of 5.
6. **App:** the saved model is loaded by Streamlit, which shows the prediction, its probability and a low, medium or high risk level.

## Run the app

You need Python 3. The trained model is included, so you do not have to run the notebook first.

```
pip install -r requirements.txt "pandas<3"
streamlit run churn_app.py
```

The app opens at http://localhost:8501.

You may see warnings that the model was saved with older versions of XGBoost and scikit-learn. The app still runs with them.

## Retrain the model

```
pip install notebook
jupyter notebook customer_churn.ipynb
```

Run all the cells. This replaces the two `.pkl` files, and results can differ slightly with other library versions.

The notebook needs pandas 2, which is why the install command includes `"pandas<3"`. With pandas 3 it stops with `KeyError: 0` in the class imbalance cell.

## Limitations

- The model misses more than a third of the customers who leave, so it is a learning project and not a ready-made business tool.
- It was trained on one public dataset and may not suit other companies.
- One set of model settings was used. There was no tuning, cross-validation or comparison with other models.
- The advice shown after a prediction is fixed text. It is not based on the individual customer.

## Project files

| File | Purpose |
| --- | --- |
| `customer_churn.ipynb` | Data exploration, training and evaluation |
| `churn_app.py` | The Streamlit app |
| `customer_churn_model.pkl` | The trained model |
| `churn_encoders.pkl` | Encoders that turn text values into numbers |
| `Telco-Customer-Churn.csv` | The dataset |
| `requirements.txt` | Python packages |
