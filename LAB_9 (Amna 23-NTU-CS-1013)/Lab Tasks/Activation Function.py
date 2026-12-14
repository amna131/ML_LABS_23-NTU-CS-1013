# Name: Amna
# Reg no: 23-NTU-CS-1013
# Lab no: 9
# Lab Task: Activation Function
# Compare activation functions (tanh, sigmoid, relu, leaky_relu, linear) on the Iris dataset
import tensorflow as tf
import keras
import matplotlib.pyplot as plt
from keras import layers
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
# 1. Loading the Iris dataset, splitting it and scaling the features
tf.keras.utils.set_random_seed(42)
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# 2. Defining a function that trains and tests a network with a given activation
def test_activation(activation):
    model = keras.Sequential([
        layers.Input(shape=(4,)),
        layers.Dense(64, activation=activation),
        layers.Dense(3, activation="softmax"),
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.fit(X_train, y_train, epochs=50, verbose=0)
    return model.evaluate(X_test, y_test, verbose=0)[1]
# 3. Comparing the accuracy of all activation functions
activations = ["tanh", "sigmoid", "relu", "leaky_relu", "linear"]
print("=== Iris: accuracy for each hidden-layer activation ===")
accs = []
for name in activations:
    tf.keras.utils.set_random_seed(42)
    acc = test_activation(name)
    accs.append(acc)
    print(f"{name:<12} -> {acc:.4f}")
plt.bar(activations, accs)
plt.ylim(0.85, 1.0)
plt.title("Test accuracy by activation function")
plt.ylabel("Test accuracy")
plt.show()