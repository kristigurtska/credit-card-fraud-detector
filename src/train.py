from preprocess import load_and_preprocess
from model import build_model

X_train, X_test, y_train, y_test = load_and_preprocess(
    "../data/creditcard.csv"
)

model = build_model(X_train.shape[1])

model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2,
    class_weight={0:1, 1:10}
)

model.save("../models/fraud_model.h5")