"""
从零实现线性回归 - 手写梯度下降
作者：
起始日期：2026年1月24日
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
import time

class LinearRegressionTrainer:
    """完整的线性回归模型"""
    
    def __init__(self, learning_rate=0.03, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.w = None
        self.b = None
        self.loss_history = []

    def fit(self, X, y, verbose=True):
        """训练模型"""
        n = len(X)
        self.w = np.random.randn(1)
        self.b = 0

        for i in range(self.n_iterations):
            y_pred = self.w * X + self.b
            loss = np.mean((y_pred - y) **2)
            self.loss_history.append(loss)

            # 反向传播
            dw = (2/n) * np.dot(X.T, (y_pred - y))[0]
            db = (2/n) * np.sum(y_pred - y)

            # 更新参数
            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db

            if verbose and i % 100 == 0:
                print(f"Iteration {i}: loss = {loss:.4f}")

    
    def predict(self, X):
        """预测"""
        return self.w * X + self.b
    
    
                     