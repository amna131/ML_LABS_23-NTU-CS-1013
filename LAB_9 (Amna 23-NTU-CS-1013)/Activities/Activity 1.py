# Name: Amna
# Reg no: 23-NTU-CS-1013
# Lab no: 9
# Activity 1: Compare Activation Functions
# Compare activation functions (relu, tanh, sigmoid, leaky_relu) on the Pima diabetes dataset
# replace missing zeros, scale the data
# average 3 seeds per activation and plot the average accuracy
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
import matplotlib.pyplot as plt
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
# 1. Loading the dataset and checking its shape and class counts
df = pd.read_csv("diabetes.csv")
print("Shape:", df.shape)
print(df["Outcome"].value_counts())
# 2. Replacing the zeros (missing values) with the column median
cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df[cols] = df[cols].replace(0, np.nan)
df[cols] = df[cols].fillna(df[cols].median())
print(df[cols].isna().sum())
# 3. Splitting 80/20 with stratify and scaling using the training data only
X = df.drop("Outcome", axis=1)
y = df["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# 4. Defining the network: Dense(16) hidden layer and 1 sigmoid output neuron
def build_model(activation):
    model = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(16, activation=activation),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model
# 5. Testing each activation 3 times with different seeds and averaging
activations = ["relu", "tanh", "sigmoid", "leaky_relu"]
seeds = [1, 2, 3]
avg_acc = {}
for act in activations:
    scores = []
    for seed in seeds:
        tf.keras.utils.set_random_seed(seed)
        model = build_model(act)
        model.fit(X_train, y_train, epochs=50, verbose=0)
        scores.append(model.evaluate(X_test, y_test, verbose=0)[1])
    avg_acc[act] = np.mean(scores)
    print(f"{act:<12} -> {avg_acc[act]:.4f}  (runs: {np.round(scores, 4)})")
# 6. Drawing a bar chart of the average accuracy
plt.bar(avg_acc.keys(), avg_acc.values())
plt.ylim(0.6, 0.9)
plt.title("Average test accuracy by activation function")
plt.ylabel("Average accuracy (3 runs)")
plt.show()
# Conclusion:
# 1. ReLU gave the highest average accuracy (0.7294), followed by tanh (0.7229).
# 2. The differences between activations are small (the test set has 154 patients,
# so one patient is about 0.65%).
# 3. ReLU worked best because it trains fast and does not squash its output,
# so gradients stay strong, while sigmoid learns slowly because its gradients become very small.