
from tensorflow.keras.models.import load_model
from preprocess import load_and_preprocess
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

X_train, X_test, y_train, y_test = load_and_preprocess("../data/creditcard.csv")

model = load_model("../models/fraud_model.h5")

predictions = model.predict(X_test)
predictions = (predictions > 0.5).astype(int)  # convert probabilities to 0 or 1

print("Classification Report:")
print(classification_report(y_test, predictions))

cm = confusion_matrix(y_test, predictions)
print("Confusion Matrix:")
print(cm)