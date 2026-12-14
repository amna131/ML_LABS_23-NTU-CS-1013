# Name: Amna
# Reg no: 23-NTU-CS-1013
# Lab no: 9
# Activity 3: Hyperband and Full Evaluation
# Tune a network with Hyperband on the Heart Disease dataset after removing duplicates
# Evaluate it with accuracy, precision, recall, F1, ROC-AUC and a confusion matrix,
# then compare it with Random Forest
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
import keras_tuner as kt
import seaborn as sns
import matplotlib.pyplot as plt
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
# 1. Loading heart.csv and removing the duplicate rows
df = pd.read_csv("heart.csv")
print("Shape:", df.shape)
print("Duplicates:", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print("Shape after removing duplicates:", df.shape)

# 2. Splitting 80/20 with stratify and scaling the features
X = df.drop("target", axis=1)
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# 3. Searching neurons, activation and optimizer with Hyperband (max_epochs=30)
def build_model(hp):
    model = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(hp.Int("neurons", 8, 64, step=8),
                     activation=hp.Choice("activation", ["relu", "tanh"])),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer=hp.Choice("optimizer", ["adam", "sgd"]),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model
tuner = kt.Hyperband(build_model, objective="val_accuracy", max_epochs=30,
                     directory="hb_heart", project_name="heart", overwrite=True)
tuner.search(X_train, y_train, validation_split=0.2, verbose=0)
best_hp = tuner.get_best_hyperparameters(1)[0]
print("Best settings:", {k: best_hp.get(k) for k in ["neurons", "activation", "optimizer"]})
# 4. Retraining a fresh model with the best settings
tf.keras.utils.set_random_seed(42)
model = build_model(best_hp)
model.fit(X_train, y_train, epochs=30, verbose=0)
# 5. Reporting accuracy, precision, recall, F1 and ROC-AUC with a confusion matrix
def evaluate(y_true, y_pred, y_prob):
    return {"Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred),
            "Recall": recall_score(y_true, y_pred),
            "F1": f1_score(y_true, y_pred),
            "ROC-AUC": roc_auc_score(y_true, y_prob)}
nn_prob = model.predict(X_test, verbose=0).ravel()
nn_pred = (nn_prob >= 0.5).astype(int)
nn_scores = evaluate(y_test, nn_pred, nn_prob)
print("Neural network:", {k: round(v, 4) for k, v in nn_scores.items()})
sns.heatmap(confusion_matrix(y_test, nn_pred), annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix (Hyperband neural network)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
# 6. Comparing with Random Forest on the same split
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
rf_prob = rf.predict_proba(X_test)[:, 1]
rf_pred = rf.predict(X_test)
rf_scores = evaluate(y_test, rf_pred, rf_prob)
comparison = pd.DataFrame({"Neural Network (Hyperband)": nn_scores, "Random Forest": rf_scores}).round(4)
print(comparison)

# Why removing duplicates matters:
# 723 of the 1025 rows were copies. Copies in both train and test sets
# leak data, so the scores look better than they really are.
# Conclusion:
# The Hyperband neural network did slightly better than Random Forest
# on every metric (accuracy 0.7705 vs 0.7541, recall 0.8182 vs 0.7879, ROC-AUC 0.8831 vs 0.8588).
# It also missed fewer sick patients (6 vs 7 false negatives),
# which matters most in a medical task, but the test set has only 61 patients,
# so the gap is small.