import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()


X = digits.data
y = digits.target

print("Input shape:", X.shape)
print("Output shape", y.shape)

X=X/16.0

X_train, X_test, y_train, y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state=42,
    stratify=y

)
print("Training samples:",X_train.shape)
print("Testing samples:", X_test.shape)

input_size = 64
hidden_size= 128
output_size = 10

W1 = np.random.randn(input_size,hidden_size)*0.01
b1 = np.zeros((1,hidden_size))
W2 = np.random.randn(hidden_size,output_size)*0.01
b2 = np.zeros((1,output_size))
print("W1:", W1.shape)
print("b1:", b1.shape)
print("W2:", W2.shape)
print("b2:", b2.shape)
def relu(x):
    return np.maximum(0,x)
def relu_derivate(x):
    return (x>0).astype(float)
def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x,axis =1, keepdims=True)
def forward(X):
    Z1 = np.dot(X,W1)+b1
    A1 = relu(Z1)
    Z2 = np.dot(A1,W2)+b2
    A2 = softmax(Z2)
    return Z1, A1, Z2, A2
Z1, A1, Z2, A2 = forward(X_train)
print("Hidden layer:", A1.shape)
print("Output layer:", A2.shape)
prediction = np.argmax(A2, axis=1)
print("First 10 prediction:", prediction[:10])
print("Actual answers:", y_train[:10])


def calculate_loss(predictions, targets):
    samples = len(targets)
    correct_predictions = predictions[
        np.arange(samples),targets
    ]
    loss  = -np.mean(np.log(correct_predictions +1e-9))
    return loss
initial_loss = calculate_loss(A2, y_train)
print("Initial loss", initial_loss)

def backward(X, y, Z1, A1, A2):
    m = X.shape[0]
    Y = np.zeros((m, output_size))
    Y[np.arange(m), y] = 1

    dZ2 = (A2 - Y) / m
    dW2 = np.dot(A1.T, dZ2)
    db2 = np.sum(dZ2, axis=0, keepdims=True)
    dA1 = np.dot(dZ2, W2.T)
    dZ1 = dA1 * relu_derivate(Z1)
    dW1 = np.dot(X.T, dZ1)
    db1 = np.sum(dZ1, axis=0, keepdims=True)
    return dW1, db1, dW2, db2

def update_parameters(dW1, db1, dW2, db2, learning_rate):
    global W1, b1, W2, b2
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate *db2


learning_rate = 0.1
epochs = 10000
for epoch in range(epochs):
    Z1, A1, Z2, A2 = forward(X_train)
    loss = calculate_loss(A2, y_train)
    dW1, db1, dW2, db2 = backward(
        X_train, y_train, Z1, A1, A2
    )
    update_parameters(
        dW1, db1, dW2, db2, learning_rate
    )

    if epoch % 100 == 0:
        print(f"Epoch: {epoch}, Loss: {loss:.4f}")

_, _, _, test_predictions = forward(X_test)
predicted_classes = np.argmax(test_predictions, axis=1)
accuracy = np.mean(predicted_classes == y_test)
print("Test Accuracy:", accuracy*100, "%")



