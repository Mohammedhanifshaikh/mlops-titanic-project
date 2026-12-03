# Machine Learning Concepts – Titanic Project

## 1. Train/Test Split

Train/test split means dividing a dataset into two parts.

- Training data: Used to teach the machine learning model.
- Testing data: Used to check how well the model performs on unseen data.

**Example:** If we have 1000 passenger records, we might use 800 for training and 200 for testing.

**Why is it important?**

It helps us understand whether our model can make predictions on new data instead of just memorizing existing data.

## 2. Overfitting

Overfitting happens when a machine learning model learns the training data too closely, including noise and unnecessary details.

The model performs very well on training data but poorly on new data.

**Example:** A student memorizes every answer in a practice paper but cannot answer different questions in the actual exam.

**How to prevent it?**

- Use more training data.
- Simplify the model.
- Apply regularization.
- Use cross-validation.

## 3. Confusion Matrix

A confusion matrix is a table used to understand how accurately a classification model makes predictions.

It contains four outcomes:

- True Positive (TP): Model predicts positive, and the actual result is positive.
- True Negative (TN): Model predicts negative, and the actual result is negative.
- False Positive (FP): Model predicts positive, but the actual result is negative.
- False Negative (FN): Model predicts negative, but the actual result is positive.

**Titanic example:**

- Positive = Passenger survived.
- Negative = Passenger did not survive.

The confusion matrix helps us understand what types of prediction mistakes our model makes.

## 4. Precision

Precision tells us how many passengers predicted as survivors actually survived.

**Formula:**

Precision = TP / (TP + FP)

**Example:**

If our model predicts that 100 passengers survived, but only 80 actually survived:

Precision = 80 / 100 = 0.80 (80%)

**Meaning:** 80% of the passengers predicted as survivors were actually survivors.

## 5. Recall

Recall tells us how many of the actual survivors our model successfully identified.

**Formula:**

Recall = TP / (TP + FN)

**Example:**

If 100 passengers actually survived and our model correctly identifies 90:

Recall = 90 / 100 = 0.90 (90%)

**Meaning:** Our model identified 90% of all actual survivors.

---

## My Learning Summary

Train/test split helps evaluate a model on unseen data.

Overfitting means the model memorizes training data instead of learning patterns that generalize.

A confusion matrix shows correct and incorrect classification predictions.

Precision measures how reliable positive predictions are.

Recall measures how many actual positive cases the model finds.