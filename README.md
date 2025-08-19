# Iris Classification API (FastAPI Assignment)

## 📌 Problem Description
This project implements a FastAPI application that serves a trained machine learning model for **Iris flower classification**.  
The model predicts the species of iris flower (Setosa, Versicolor, Virginica) based on four input features:
- Sepal length
- Sepal width
- Petal length
- Petal width

## 📌 Model Choice
- **Model Used:** Logistic Regression (`sklearn`)  
- Reason: Simple, efficient, and accurate for small classification datasets.  
- Accuracy: ~100% on test split.

## 📌 API Endpoints
- **GET /** → Health check  
- **POST /predict** → Predict iris species  
- **GET /model-info** → Model metadata  

## 📌 Example Requests

**Example 1: Predict Setosa**
```json
POST http://127.0.0.1:8000/predict
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}