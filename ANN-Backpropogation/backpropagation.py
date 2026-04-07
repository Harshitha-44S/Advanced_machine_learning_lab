import numpy as np
import pandas as pd

# Load data
data = pd.read_csv('dataset.csv')
X, y = data[['x1','x2']].values, data['y'].values.reshape(-1,1)

class NeuralNetwork:
    def __init__(self):
        np.random.seed(42)
        self.W1, self.b1 = np.random.randn(2,8)*0.5, np.zeros((1,8))
        self.W2, self.b2 = np.random.randn(8,1)*0.5, np.zeros((1,1))
        self.lr = 0.5
    
    def relu(self, x): return np.maximum(0,x)
    def sigmoid(self, x): return 1/(1+np.exp(-np.clip(x,-500,500)))
    
    def forward(self, X):
        self.a1 = self.relu(X@self.W1 + self.b1)
        self.a2 = self.sigmoid(self.a1@self.W2 + self.b2)
        return self.a2
    
    def backward(self, X, y):
        out = self.forward(X)
        dz2, dW2, db2 = out - y, self.a1.T@(out-y), (out-y).sum(0,keepdims=True)
        dz1 = (dz2@self.W2.T) * (self.a1>0).astype(float)
        dW1, db1 = X.T@dz1, dz1.sum(0,keepdims=True)
        self.W2, self.b2 = self.W2 - self.lr*dW2, self.b2 - self.lr*db2
        self.W1, self.b1 = self.W1 - self.lr*dW1, self.b1 - self.lr*db1
    
    def train(self, X, y, epochs=5000):
        for e in range(epochs):
            [self.backward(X[i:i+1], y[i:i+1]) for i in range(len(X))]
            if (e+1)%1000==0:
                out = self.forward(X)
                loss = -np.mean(y*np.log(out+1e-8)+(1-y)*np.log(1-out+1e-8))
                print(f"Epoch {e+1}: Loss={loss:.4f}, Acc={np.mean((out>=0.5)==y):.2%}")
    
    def predict(self, X): return (self.forward(X)>=0.5).astype(int)

# Train & Test
nn = NeuralNetwork()
print("Training with ReLU (8 hidden neurons)...")
nn.train(X, y)

print("\n" + "="*40)
print("XOR Results:")
for x in [[0,0],[0,1],[1,0],[1,1]]:
    p = nn.predict(np.array([x]))[0][0]
    e = 1 if x[0]!=x[1] else 0
    print(f"{x[0]} XOR {x[1]} = {e} | Network: {p} {'✓' if p==e else '✗'}")