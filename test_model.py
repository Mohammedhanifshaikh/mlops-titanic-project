
import joblib
import pandas as pd

# Load saved model
model = joblib.load("models/best_titanic_model.joblib")

# Example passenger
passenger = pd.DataFrame([{
    "Pclass": 3,
    "Sex": "male",
    "Age": 22,
    "SibSp": 1,
    "Parch": 0,
    "Fare": 7.25,
    "Embarked": "S"
}])

# Make prediction
prediction = model.predict(passenger)

print("Survival prediction:")

if prediction[0] == 1:
    print("Passenger is predicted to survive.")
else:
    print("Passenger is predicted not to survive.")
