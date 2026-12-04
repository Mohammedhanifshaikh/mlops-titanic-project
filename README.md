# mlops-titanic-project
# Titanic Survival Prediction – MLOps Project

## Project Overview

This project uses Machine Learning to predict whether a Titanic passenger survived based on passenger information.

The project demonstrates a basic end-to-end ML workflow using Python and Scikit-learn.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Git & GitHub

## Dataset

Source: [Kaggle Titanic Competition](https://www.kaggle.com/competitions/titanic/data)

The dataset contains passenger information such as age, gender, passenger class, fare and survival status.

## Data Processing

- Loaded Titanic CSV dataset using Pandas.
- Handled missing numerical values using median imputation.
- Handled missing categorical values using mode imputation.
- Encoded categorical variables using OneHotEncoder.
- Split data into training and testing sets.

## Machine Learning Models

1. Logistic Regression
2. Random Forest Classifier

## Model Evaluation

Models are evaluated using:

- Accuracy
- Precision
- Recall
- Classification Report

The best model is selected based on test accuracy.

## Model Saving

The selected model is saved using Joblib:

`models/best_titanic_model.joblib`

Evaluation metrics are saved in:

`models/model_metrics.csv`

## How to Run

Clone the repository:

```bash
git clone https://github.com/Mohammedhanifshaikh/mlops-titanic-project.git
cd mlops-titanic-project
```

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

Run the training pipeline:

```bash
python3 train.py
```

Test the saved model:

```bash
python3 test_model.py
```

## Project Status

Completed: Data exploration, preprocessing, model training, evaluation and model serialization.

Next: Model deployment and ML pipeline automation.

## Author

Hanif Shaikh

GitHub: [Mohammedhanifshaikh](https://github.com/Mohammedhanifshaikh)


## Run with Docker

### Pull the image

```bash
docker pull YOUR_DOCKERHUB_USERNAME/titanic-api:v2
```

### Run the container

```bash
docker run -d \
  --name titanic-container \
  -p 8000:8000 \
  YOUR_DOCKERHUB_USERNAME/titanic-api:v2
```

### Test the API

Health check:

```bash
curl http://localhost:8000/health
```

API home:

```bash
curl http://localhost:8000/
```

### API documentation

Open in your browser:

http://localhost:8000/docs

### Stop the container

```bash
docker stop titanic-container
docker rm titanic-container
```
