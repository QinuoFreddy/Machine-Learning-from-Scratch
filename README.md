# 用 NumPy 实现三种机器学习算法

如何检查自己写的模型算得对不对？先用能手算的例子核对结果，再用有限差分检查梯度，最后与 scikit-learn 对照。

[模型实现](models.py)　[单元测试](test_models.py)　[对照脚本](compare.py)　[结果表](metrics.csv)

## 快速试用

建议使用 Python 3.11 至 3.13。模型本身只导入 NumPy。对照实验需要 scikit-learn 和 Matplotlib。

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python compare.py
```

```python
from models import LinearRegression

model = LinearRegression(lr=0.1, steps=300)
model.fit([[-1], [0], [1]], [-3, -1, 1])
print(model.predict([[4]]))  # 约为 7
```

## 从距离到梯度

**K 近邻分类**　对每个输入，计算它到训练集各行的欧氏距离平方，取最近的 k 个样本投票。平方根不改变排序。距离相同按训练顺序，票数相同取排序靠前的类别。

**线性回归**　令 $z=Xw+b$，最小化半均方误差。每个样本的残差为 $r=z-y$。

**二分类逻辑回归**　把同一个线性得分送入 sigmoid 得到概率 $p$，最小化二元交叉熵。此时残差为 $r=p-y$。用 `np.logaddexp` 处理极端得分，避免直接对大正数求指数。

两种回归的全批量梯度更新可以共用同一段代码。设样本数为 $n$，学习率为 $η$。

```python
weights -= lr * (X.T @ residual) / len(X)
bias -= lr * residual.mean()
```

其中 n 对应 `len(X)`，η 对应 `lr`。测试用中心差分对权重和偏置分别进行数值检查。

## 对照实验

随机种子为 408。生成 500 行三维特征，用前 400 行训练，后 100 行比较。回归目标含高斯噪声，分类标签按概率随机生成。KNN 使用 5 个邻居，逻辑回归参考模型使用很弱的正则化。

| 模型 | 指标 | NumPy | scikit-learn |
| --- | --- | ---: | ---: |
| KNN | 准确率 | 65% | 65% |
| 线性回归 | 平均绝对误差 | 0.194618 | 0.194618 |
| 逻辑回归 | 准确率 | 71% | 71% |

![线性回归与逻辑回归前 200 步的训练损失，纵轴范围不同](loss.png)

线性回归运行 200 步，逻辑回归运行 1,800 步。图中只展示各自的前 200 步，两边损失函数和纵轴范围不同。指标相同只说明本次样本的结果吻合，不能保证所有输入下行为一致。

## 下一步

给同一列特征乘以 100，对比标准化前后的收敛曲线。标准化参数应只从训练集估计。初版代码、测试和说明由 AI 辅助编写。
