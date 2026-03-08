import numpy as np

class LogisticRegression:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.loss_history = []

    def _sigmoid(self, z):
        """
        Sigmoid激活函数
        将任意实数映射到(0,1)区间
        公式: σ(z) = 1 / (1 + e^{-z})
        """
        # 防止数值溢出
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def _initialize_parameters(self, n_features):
        """
        n_features：特征数量（每个样本的特征个数）
        """  
        self.weights = np.random.randn(n_features) * 0.01
        self.bias = 0.0

    def _compute_loss(self, y_true, y_pred):
        """
        y_true：真实标签（0或1），形状=(n_samples,)
        y_pred：预测概率（0~1），形状=(n_samples,)
        """
        # 防止log(0)出现无穷大错误，给y_pred加一个极小值
        epsilon = 1e-15
        # 限制y_pred在[epsilon, 1-epsilon]之间
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        # 交叉熵损失公式：-均值(y*log(y_pred) + (1-y)*log(1-y_pred))
        loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        return loss
    
    def fit(self, X, y, verbose=True):
        n_samples, n_features = X.shape
        self._initialize_parameters(n_features)
        for i in range(self.n_iterations):
            linear_output = np.dot(X, self.weights) + self.bias
            y_pred = self._sigmoid(linear_output)
            loss = self._compute_loss(y, y_pred)
            self.loss_history(loss)
            errors = y_pred - y
            dw = (1 / n_samples) * np.dot(X.T, errors) # 权重梯度   
            db = (1 / n_samples) * np.sum(errors) 
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            if verbose and i % 100 == 0:
                print(f"迭代 {i:4d}/{self.n_iterations}, 损失: {loss:.6f}")

    def predict_proba(self, X):
        linear_output = np.dot(X, self.weights) + self.bias
        return self._sigmoid(linear_output)
    
    def predict(self, X, threshold=0.5):
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)
    
    def score(self, X, y):
        y_pred = self.predict(X)
        return np.mean(y_pred == y)
    
    def get_params(self):
        return {
            'weights': self.weights,
            'bias': self.bias,
            'learning_rate': self.learning_rate,
            'n_iterations': self.n_iterations
        }





if __name__ == "_main_":
    np.random.seed(42)
    X = np.random.randn(1000, 2)
    y = (np.dot(X, [1, 0.5]) + 0.2 + np.random.randn(1000)*0.1 > 0).astype(int)
    model = LogisticRegression(learning_rate=0.1, n_iterations=1000)
    model.fit(X, y)

    accuracy = model.score(X, y)
    print(f"\n模型准确率：{accuracy:.4f}")

    sample = np.array([[0.5, -0.3]]) # 单个样本，2个特征
    prob = model.predict_proba(sample)[0]
    pred = model.predict(sample)[0]
    print(f"\n单个样本预测概率：{prob:.4f}，预测类别：{pred}") 
    # 5. 查看模型参数
    params = model.get_params()
    print(f"\n训练后的权重：{params['weights']}")
    print(f"训练后的偏置：{params['bias']}")

    import matplotlib.pyplot as plt

    # 训练完模型后，绘制损失曲线
    plt.plot(range(model.n_iterations), model.loss_history)
    plt.xlabel("迭代次数")
    plt.ylabel("交叉熵损失")
    plt.title("训练过程中损失值的变化")
    plt.show()

    # 取前5个样本，对比真实标签、预测概率、预测类别
    probs = model.predict_proba(X[:5])  # 预测概率（0~1）
    preds = model.predict(X[:5])        # 预测类别（0/1）
    true_labels = y[:5]                 # 真实标签

    print("样本序号 | 真实标签 | 预测概率 | 预测类别")
    for i in range(5):
        print(f"{i+1:6d} | {true_labels[i]:8d} | {probs[i]:.4f} | {preds[i]:8d}")