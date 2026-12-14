# Name: Amna
# Reg no: 23-NTU-CS-1013
# Lab no: 9
# Activity 2: Grid vs Random Search
# Compare grid search and random search on the Mobile Price dataset
# compare best accuracy and time, then plot the confusion matrix of the best model
import time
import itertools
import random
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
import seaborn as sns
import matplotlib.pyplot as plt
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
# 1. Loading train.csv, splitting features and target, splitting 80/20 with stratify and scaling
df = pd.read_csv("train.csv")
X = df.drop("price_range", axis=1)
y = df["price_range"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# 2. Defining a function that trains a network with 4 softmax outputs from a dictionary of settings
def train_model(settings):
    tf.keras.utils.set_random_seed(42)
    model = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(settings["neurons"], activation=settings["activation"]),
        layers.Dense(4, activation="softmax")
    ])
    model.compile(optimizer=settings["optimizer"],
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    history = model.fit(X_train, y_train, epochs=settings["epochs"],
                        validation_split=0.2, verbose=0)
    return model, history.history["val_accuracy"][-1]
# 3. Defining the search space (2 x 2 x 2 x 2 = 16 combinations)
param_space = {
    "optimizer":  ["adam", "sgd"],
    "activation": ["relu", "tanh"],
    "neurons":    [16, 64],
    "epochs":     [10, 30]
}
all_settings = [dict(zip(param_space.keys(), values))
                for values in itertools.product(*param_space.values())]
print("Total combinations:", len(all_settings))
# 4. Running grid search on all 16 combinations and random search on 5
def run_search(settings_list):
    best_acc, best_settings = 0, None
    for s in settings_list:
        _, acc = train_model(s)
        if acc > best_acc:
            best_acc, best_settings = acc, s
    return best_acc, best_settings
t0 = time.time()
grid_acc, grid_best = run_search(all_settings)
t_grid = time.time() - t0
random.seed(42)
random_list = random.sample(all_settings, 5)
t0 = time.time()
random_acc, random_best = run_search(random_list)
t_random = time.time() - t0
# 5. Showing the best settings in a table and checking if random search found the same ones
results = pd.DataFrame([
    {"Method": "Grid Search", "Combinations": 16, "Best Val Accuracy": round(grid_acc, 4),
     "Time (s)": round(t_grid, 1), **grid_best},
    {"Method": "Random Search", "Combinations": 5, "Best Val Accuracy": round(random_acc, 4),
     "Time (s)": round(t_random, 1), **random_best}
])
print(results.to_string(index=False))
print("Same best settings:", grid_best == random_best)
# 6. Retraining the best model and drawing its confusion matrix
best_model, _ = train_model(grid_best)
y_pred = np.argmax(best_model.predict(X_test, verbose=0), axis=1)
print("Test Accuracy:", round(np.mean(y_pred == y_test), 4))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix (best grid search model)")
plt.xlabel("Predicted price range")
plt.ylabel("Actual price range")
plt.show()

# Conclusion:
# Random search did not find the same best settings (grid: adam, tanh, 64 neurons, 30 epochs; random: adam, relu, 64 neurons, 30 epochs).
# It tried only 5 of the 16 combinations, but it was about 3 times faster (50.2 s vs 144.9 s) and its accuracy was close (0.9156 vs 0.9438).