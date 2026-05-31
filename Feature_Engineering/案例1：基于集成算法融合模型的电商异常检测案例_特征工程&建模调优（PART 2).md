# 菜菜与菊安酱的sklearn实战案例课

# 03 基于集成算法融合模型的电商异常检测案例
## PART2 特征工程与模型建立

本案例是针对中国某500强企业在2013年的部分电商交易数据进行的异常预测。该案例数据来源于某500强企业流出的非脱敏数据，最初在2018年时首次在Gitee被公开，是**货真价实来自企业、带有企业业务信息的现实数据**。这份数据披露了某500强企业在电商领域的战略部署、业务逻辑以及2013年全年完成的成绩，从中我们可以稍微复原电商战争兴起之时电商领域的竞争概况。对任意线上购物平台而言，平台的关键职责之一就是准确判断每笔订单背后的购买意图、并以此为依据保护买家权益，这有助于维护平台环境，有利于给买家、卖家带来更好的交易体验。因此，在交易完成之后迅速对交易进行异常检测（风险评估）是很重要的一环。在这个案例里，**我们将利用该电商平台在2013年内进行的部分交易数据进行建模，并实现对异常订单的识别检测**。

- 数据来源：中国某500强企业实际交易数据，数年后在Gitee上放出，用于学习交流用
- 数据量级：十万级
- 预测类型：分类型
- 涉及算法：GBDT，XGBoost

## 案例目录

**一、电商的核心价值：更高的交易效率**<br><br>
**二、辨析电商交易模式：开放平台vs价值链整合**<br><br>
**三、淘宝vs京东：迥然不同的盈利逻辑**<br><br>
**四、订单异常检测：商家的帮手，平台的抓手**<br><br>
**五、数据探索：电商数据的基本预处理**<br>
- 1. 判断数据来源、理解电商数据特征与标签<br>
- 2. 缺失值处理：信息缺失与异常有关吗？<br>
- 3. 重复值处理：订单重复背后隐藏的问题<br>
- 4. 异常值：特征异常与交易异常有关吗？<br>

=====以上部分见案例业务部分IPY=====<br><br>

**六：建模准备：复杂数据的特征工程与数据预处理**<br>
- 1. 粗略编码数据集，建立benchmark<br>
- 2. 交易数据的训练集测试集分割<br>
- 3. 异常交易vs普通订单：下单时间有区别吗？<br>
- 4. 支付方式：支付渠道的异常风险评估<br>
- 5. 城市：收货地点的风险评估<br>
- 6. 常规的离散型变量：商品类别&订单渠道&商品渠道<br>
- 7. 复杂的离散型变量：用户ID/商品ID/商品品牌<br>
- 8. 连续型变量：订单金额与销售数量分箱处理<br>

**七、模型构筑：从0实现电商订单异常检测**<br>
- 1. 导库、整合数据<br>
- 2. 特征工程在森林、GBDT与XGBoost上的效果<br>
- 3. 在森林、GBDT与XGBoost上的调参<br>
- 4. 使用Voting法则进行模型融合<br>

————————

## 深度挖掘：基于业务的特征工程与编码


```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline
plt.rcParams['font.sans-serif']=['Simhei'] #让jupyter中的图画上的中文都显示出来
plt.rcParams['axes.unicode_minus']=False
```


```python
data = pd.read_csv(r'data\abnormal_order2.csv',index_col=0)
```


```python
data.columns
```




    Index(['订单ID', '下单时间', '商品一级类别', '商品所属渠道', '商品ID', '品牌', '订单金额', '商品销售数量',
           '订单渠道', '支付方式', '下单用户ID', '城市', '异常'],
          dtype='object')



在进行实际的数据预处理之前，我们希望能够对特征进行详细的探索，以找到从业务上增加特征维度的契机。对于现在的数据集而言，我们建模的关键是希望能够辨别异常交易与普通交易，因此**我们希望找出能够帮我们增加异常交易与普通交易样本之间的区别的特征，或者一定程度上能够衡量样本的异常风险的特征**。在这一部分，我们将探索以下特征是否在异常交易上表现出特定的性质，并基于这些性质衍生新特征。

- 下单时间
- 支付方式
- 城市
- 商品类别&商品ID&商品品牌
- 用户ID
- 订单金额&销售数量
- 订单渠道&商品渠道

同时，我们还需要解决另一个问题：特征编码。离散型变量往往被认为是容易编码的部分（我们总是使用sklearn中的ordinal、one-hot编码），但在实际工作中这些方法却不能适用于所有的场景。在我们完成特征工程时，我们也需要对所有特征进行相应的编码。

#### 1. **粗略编码数据集，建立benchmark**

建模的第一步是建立benchmark。我们的数据集包含大量带有中文的离散型特征，我们必须对数据集进行编码后才能放入算法进行建模。**规范的操作是，我们先分割训练集测试集，对训练集进行学习，然后用训练集上产出的中间变量去编码/预处理测试集**。但对于我们的数据集来说，精细的操作需要大量的代码，在建立benchmark的时候，我们可以简单粗暴地先使用OrdinalEncoder进行编码。

这样做简单快速，可以让我们快速掌握数据的基本情况，但存在几个缺陷：
> 1. 数据泄露。在预处理时使用测试集的数据，会让模型提前知道一部分测试集相关的信息和答案，因此得出的结果是虚高的，模型的泛化能力将大打折扣
> 2. 模型不具备编码新数据的能力，因此不能用于新数据，只能限制于当前数据

因此简单编码后跑benchmark是可以的，但在正式训练时我们不能这么做。


```python
data.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>订单ID</th>
      <th>下单时间</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>下单用户ID</th>
      <th>城市</th>
      <th>异常</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>4283851335</td>
      <td>14:09:49</td>
      <td>手机摄影数码</td>
      <td>POP</td>
      <td>8002042497</td>
      <td>三星</td>
      <td>766000.0</td>
      <td>200</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>dakehu_zy</td>
      <td>上海市</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>4276537082</td>
      <td>14:16:47</td>
      <td>电视冰箱洗衣机空调</td>
      <td>POP</td>
      <td>8001992420</td>
      <td>樱花</td>
      <td>19900.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>qq-3be293b</td>
      <td>泉州市</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>4281111595</td>
      <td>10:44:46</td>
      <td>家具建材</td>
      <td>POP</td>
      <td>8002199518</td>
      <td>纬度空间</td>
      <td>100.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>nonscorpio</td>
      <td>广州市</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3</th>
      <td>3977175284</td>
      <td>23:26:19</td>
      <td>手机摄影数码</td>
      <td>POP</td>
      <td>8002237611</td>
      <td>伊斯贝</td>
      <td>990.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>swt6263122</td>
      <td>宁德市</td>
      <td>0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>4106833871</td>
      <td>16:47:34</td>
      <td>家居日用</td>
      <td>POP</td>
      <td>8002212182</td>
      <td>品道天元</td>
      <td>8800.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>qq-edf69d7</td>
      <td>深圳市</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>




```python
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestClassifier as RFC
```


```python
oe = OrdinalEncoder()
```


```python
X = data.iloc[:,1:-1]
y = data.iloc[:,-1]
```


```python
X["下单时间"] = X["下单时间"].apply(lambda x:x[:2])
```


```python
X.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>下单时间</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>下单用户ID</th>
      <th>城市</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>14</td>
      <td>手机摄影数码</td>
      <td>POP</td>
      <td>8002042497</td>
      <td>三星</td>
      <td>766000.0</td>
      <td>200</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>dakehu_zy</td>
      <td>上海市</td>
    </tr>
    <tr>
      <th>1</th>
      <td>14</td>
      <td>电视冰箱洗衣机空调</td>
      <td>POP</td>
      <td>8001992420</td>
      <td>樱花</td>
      <td>19900.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>qq-3be293b</td>
      <td>泉州市</td>
    </tr>
    <tr>
      <th>2</th>
      <td>10</td>
      <td>家具建材</td>
      <td>POP</td>
      <td>8002199518</td>
      <td>纬度空间</td>
      <td>100.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>nonscorpio</td>
      <td>广州市</td>
    </tr>
    <tr>
      <th>3</th>
      <td>23</td>
      <td>手机摄影数码</td>
      <td>POP</td>
      <td>8002237611</td>
      <td>伊斯贝</td>
      <td>990.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>swt6263122</td>
      <td>宁德市</td>
    </tr>
    <tr>
      <th>4</th>
      <td>16</td>
      <td>家居日用</td>
      <td>POP</td>
      <td>8002212182</td>
      <td>品道天元</td>
      <td>8800.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>qq-edf69d7</td>
      <td>深圳市</td>
    </tr>
  </tbody>
</table>
</div>




```python
X = pd.DataFrame(oe.fit_transform(X))
```


```python
X.columns = data.iloc[:,1:-1].columns
```


```python
X.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>下单时间</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>下单用户ID</th>
      <th>城市</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>14.0</td>
      <td>5.0</td>
      <td>1.0</td>
      <td>15907.0</td>
      <td>227.0</td>
      <td>3009.0</td>
      <td>41.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>24870.0</td>
      <td>5.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>14.0</td>
      <td>11.0</td>
      <td>1.0</td>
      <td>15431.0</td>
      <td>1551.0</td>
      <td>2970.0</td>
      <td>40.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>50713.0</td>
      <td>207.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>10.0</td>
      <td>2.0</td>
      <td>1.0</td>
      <td>18402.0</td>
      <td>2049.0</td>
      <td>621.0</td>
      <td>40.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>46259.0</td>
      <td>133.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>23.0</td>
      <td>5.0</td>
      <td>1.0</td>
      <td>19080.0</td>
      <td>377.0</td>
      <td>1499.0</td>
      <td>40.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>62154.0</td>
      <td>101.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>16.0</td>
      <td>3.0</td>
      <td>1.0</td>
      <td>18580.0</td>
      <td>748.0</td>
      <td>2799.0</td>
      <td>40.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>56469.0</td>
      <td>223.0</td>
    </tr>
  </tbody>
</table>
</div>




```python
Xtrain,Xtest,Ytrain,Ytest = train_test_split(X,y,test_size=0.3,random_state=1412)
```


```python
#我们使用最普通的K折交叉验证来建立benchmark
```


```python
cv = KFold(n_splits=5,shuffle=True,random_state=1412)
```


```python
#准确率
```


```python
clf = RFC(n_estimators=200,random_state=1412)
```


```python
acc = cross_val_score(clf,Xtrain,Ytrain,cv=cv)
```


```python
acc
```




    array([0.8164309 , 0.81343852, 0.8179988 , 0.81223135, 0.81549595])




```python
acc.mean()
```




    0.8151191047453802




```python
acc.var()
```




    4.263794606012168e-06




```python
#AUC
```


```python
auc = cross_val_score(clf,Xtrain,Ytrain,cv=cv,scoring="roc_auc")
```


```python
auc
```




    array([0.82654306, 0.83346791, 0.83091787, 0.82549833, 0.83015337])




```python
auc.mean()
```




    0.8293161073986793




```python
auc.var()
```




    8.553862268798834e-06



**模型的交叉验证平均准确率81.51%，方差7.58\*10^6，交叉验证平均AUC0.829，方差8.94\*10^6**，这就是我们的benchmark。由于我们在预处理时直接对全数据做了预处理，也没有做任何避免数据泄露的特征工程，因此模型的效果是会虚高的，真实的状况应该比这个分数要低。

   

#### 2. **分割训练集与测试集**

在开始进行特征工程之前，我们需要对训练集和测试集进行分割。对普通的数据来说训练集和测试集分割是一个很简单的步骤，但对于当前的数据来说却不是如此。在我们的数据集中，每个样本是针对单一商品的一笔交易，多笔交易构成了一个订单，且一个订单下所有样本的标签是一致的。在这种情况下，使用一个订单中的部分交易去预测相同订单中的其他交易是否异常没有意义，我们已经很清楚，**一笔交易异常，整个订单都异常**。

事实上，我们要做的是**使用历史订单，预测未来的订单是否会异常**，因此在分割训练集和测试集时，我们必须保证同一订单下的样本不会被同时分到训练集与测试集中，测试集中的订单ID一定是训练集中没有出现过的订单ID。

为实现这个目的，我们需要对订单ID，而非全部样本进行分割，然后再根据分割出的训练ID和测试ID构建训练集和测试集。幸运的是，每个订单ID下平均只有1.15个样本，这说明，如果训练ID与测试ID是7:3的比例，那构建出的训练集和测试集的样本比例应该也接近7:3。


```python
data.groupby("订单ID").count().mean()[0]
```




    1.1495092244783596



首先，分割训练ID和测试集ID。


```python
orderid = data["订单ID"].unique()
```


```python
len(orderid) #一共有11.4w个订单
```




    114207




```python
###====【TIME WARNING：2mins】===###
import random
random.seed(1412)
test_id=random.sample(orderid.tolist(),int(len(orderid)*0.3))

train_id = orderid.copy().tolist()
for i in test_id:
    train_id.remove(i)
```


```python
len(test_id)
```




    34262




```python
len(train_id)
```




    79945



然后，根据分割出的订单ID，将数据中的样本标记出来


```python
data["分割"] = "train"
```


```python
###====【TIME WARNING：2mins】===###
for i in test_id:
    data.loc[data["订单ID"]==i,"分割"] = "test"
```


```python
train = data.loc[data["分割"] == "train",:]
test = data.loc[data["分割"] == "test",:]
```


```python
train.shape
```




    (91868, 14)




```python
test.shape
```




    (39414, 14)



计算实际样本比例，确定样本分割比例与ID分割比例高度相似。


```python
#实际比例
39414/(91868+39414) #几乎就是30%
```




    0.30022394539997865




```python
#恢复索引并删除分割
for i in [train,test]:
    i.index = range(i.shape[0])
    i.drop(columns="分割",inplace=True)
```

    C:\Python\lib\site-packages\pandas\core\frame.py:4312: SettingWithCopyWarning: 
    A value is trying to be set on a copy of a slice from a DataFrame
    
    See the caveats in the documentation: https://pandas.pydata.org/pandas-docs/stable/user_guide/indexing.html#returning-a-view-versus-a-copy
      errors=errors,
    


```python
train.shape
```




    (91868, 13)




```python
test.shape
```




    (39414, 13)




```python
train.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>订单ID</th>
      <th>下单时间</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>下单用户ID</th>
      <th>城市</th>
      <th>异常</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>4283851335</td>
      <td>14:09:49</td>
      <td>手机摄影数码</td>
      <td>POP</td>
      <td>8002042497</td>
      <td>三星</td>
      <td>766000.0</td>
      <td>200</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>dakehu_zy</td>
      <td>上海市</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>4281111595</td>
      <td>10:44:46</td>
      <td>家具建材</td>
      <td>POP</td>
      <td>8002199518</td>
      <td>纬度空间</td>
      <td>100.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>nonscorpio</td>
      <td>广州市</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>4106833871</td>
      <td>16:47:34</td>
      <td>家居日用</td>
      <td>POP</td>
      <td>8002212182</td>
      <td>品道天元</td>
      <td>8800.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>qq-edf69d7</td>
      <td>深圳市</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4253622967</td>
      <td>21:15:59</td>
      <td>电脑办公打印文仪</td>
      <td>POP</td>
      <td>8001748897</td>
      <td>清华同方</td>
      <td>880.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>benson2570</td>
      <td>宿迁市</td>
      <td>0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>4276159555</td>
      <td>16:49:49</td>
      <td>家居日用</td>
      <td>GO</td>
      <td>1000341307</td>
      <td>乐扣乐扣</td>
      <td>4900.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>dakehu_zy</td>
      <td>西安市</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>




```python
#为了后续的特征工程和数据预处理，将标签列放到第一列
Xtrain = train.iloc[:,:-1]
Xtest = test.iloc[:,:-1]
Ytrain = train.iloc[:,-1]
Ytest = test.iloc[:,-1]
```


```python
train = pd.concat([Ytrain,Xtrain],axis=1)
test = pd.concat([Ytest,Xtest],axis=1)
```


```python
train.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>下单时间</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>下单用户ID</th>
      <th>城市</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4283851335</td>
      <td>14:09:49</td>
      <td>手机摄影数码</td>
      <td>POP</td>
      <td>8002042497</td>
      <td>三星</td>
      <td>766000.0</td>
      <td>200</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>dakehu_zy</td>
      <td>上海市</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>4281111595</td>
      <td>10:44:46</td>
      <td>家具建材</td>
      <td>POP</td>
      <td>8002199518</td>
      <td>纬度空间</td>
      <td>100.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>nonscorpio</td>
      <td>广州市</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4106833871</td>
      <td>16:47:34</td>
      <td>家居日用</td>
      <td>POP</td>
      <td>8002212182</td>
      <td>品道天元</td>
      <td>8800.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>qq-edf69d7</td>
      <td>深圳市</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4253622967</td>
      <td>21:15:59</td>
      <td>电脑办公打印文仪</td>
      <td>POP</td>
      <td>8001748897</td>
      <td>清华同方</td>
      <td>880.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>benson2570</td>
      <td>宿迁市</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4276159555</td>
      <td>16:49:49</td>
      <td>家居日用</td>
      <td>GO</td>
      <td>1000341307</td>
      <td>乐扣乐扣</td>
      <td>4900.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>dakehu_zy</td>
      <td>西安市</td>
    </tr>
  </tbody>
</table>
</div>




```python
test.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>下单时间</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>下单用户ID</th>
      <th>城市</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4276537082</td>
      <td>14:16:47</td>
      <td>电视冰箱洗衣机空调</td>
      <td>POP</td>
      <td>8001992420</td>
      <td>樱花</td>
      <td>19900.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>qq-3be293b</td>
      <td>泉州市</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0</td>
      <td>3977175284</td>
      <td>23:26:19</td>
      <td>手机摄影数码</td>
      <td>POP</td>
      <td>8002237611</td>
      <td>伊斯贝</td>
      <td>990.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>swt6263122</td>
      <td>宁德市</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4245023523</td>
      <td>10:39:56</td>
      <td>家具建材</td>
      <td>POP</td>
      <td>8002199518</td>
      <td>纬度空间</td>
      <td>100.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>nonscorpio</td>
      <td>广州市</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4284515355</td>
      <td>15:43:05</td>
      <td>生活电器厨卫电器</td>
      <td>POP</td>
      <td>8001873245</td>
      <td>佳星</td>
      <td>21450.0</td>
      <td>50</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>1382227461</td>
      <td>广州市</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4284735147</td>
      <td>17:12:53</td>
      <td>家居日用</td>
      <td>POP</td>
      <td>8002202146</td>
      <td>奕辰</td>
      <td>1950.0</td>
      <td>50</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>sagggff</td>
      <td>天津市</td>
    </tr>
  </tbody>
</table>
</div>




```python
#将训练集与测试集单独保存
train.to_csv(r'data\train_bf.csv')
test.to_csv(r'data\test_bf.csv')
```

现在我们可以开始进行特征工程与建模了。**从这一瞬间开始，我们将不再了解测试集的任何信息**，只针对训练集进行探索，且只使用训练集上提取的信息对测试集进行处理（客观特征，如时间等除外）。

   

#### 3.**异常交易vs普通订单：下单时间有区别吗？**


```python
train = pd.read_csv(r'data\train_bf.csv',index_col=0)
test = pd.read_csv(r'data\test_bf.csv',index_col=0)
```


```python
train.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>下单时间</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>下单用户ID</th>
      <th>城市</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4283851335</td>
      <td>14:09:49</td>
      <td>手机摄影数码</td>
      <td>POP</td>
      <td>8002042497</td>
      <td>三星</td>
      <td>766000.0</td>
      <td>200</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>dakehu_zy</td>
      <td>上海市</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>4281111595</td>
      <td>10:44:46</td>
      <td>家具建材</td>
      <td>POP</td>
      <td>8002199518</td>
      <td>纬度空间</td>
      <td>100.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>nonscorpio</td>
      <td>广州市</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4106833871</td>
      <td>16:47:34</td>
      <td>家居日用</td>
      <td>POP</td>
      <td>8002212182</td>
      <td>品道天元</td>
      <td>8800.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>qq-edf69d7</td>
      <td>深圳市</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4253622967</td>
      <td>21:15:59</td>
      <td>电脑办公打印文仪</td>
      <td>POP</td>
      <td>8001748897</td>
      <td>清华同方</td>
      <td>880.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>benson2570</td>
      <td>宿迁市</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4276159555</td>
      <td>16:49:49</td>
      <td>家居日用</td>
      <td>GO</td>
      <td>1000341307</td>
      <td>乐扣乐扣</td>
      <td>4900.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>dakehu_zy</td>
      <td>西安市</td>
    </tr>
  </tbody>
</table>
</div>



- **关系探索**


```python
import time
import datetime
```


```python
#将时间字符串按小时数提取为单独的Series
```


```python
train["下单时间"][0][:2]
```




    '14'




```python
Hour = train.loc[:,"下单时间"].apply(lambda x: int(x[:2]))
```


```python
#计算每个区间内的交易数量
```


```python
OrderTime_ab = Hour[train["异常"] == 1].value_counts()
```


```python
OrderTime_normal = Hour[train["异常"] == 0].value_counts()
```


```python
import seaborn as sns
```


```python
plt.figure(figsize=(15,9),dpi=100)
sns.set(style="white",font="Simhei", font_scale=1.1)
#绘制三个坐标轴不一样的图像

#上
plt.subplot(211)
plt.bar(OrderTime_normal.index,OrderTime_normal.values,color="#01a2d9",alpha=0.7)
plt.title("普通交易",fontsize=25)
plt.xticks(ticks = range(0,24,2),fontsize=20)


#下
plt.subplot(212)
plt.bar(OrderTime_ab.index,OrderTime_ab.values,color="#dc2624",alpha=0.7)
plt.title("异常交易",fontsize=25)
plt.xticks(ticks = range(0,24,2),fontsize=20)

plt.subplots_adjust(hspace=0.3)
plt.show()
```


    
![png](output_80_0.png)
    


如果两种类型的订单下单时间有区别，那异常交易一般倾向于发生在半夜、凌晨或是其他不常见的时间。但很明显，异常交易与普通订单的下单时间并无显著差异，**下单时间很可能与交易是否异常无关**。

但无论如何，我们保留这个特征，并将其转化为小时和分钟。其中小时按24小时进行编码，分钟按前半小时、后半小时分别编码为0与1。

- **特征编码**


```python
train["下单时间"]
```




    0        14:09:49
    1        10:44:46
    2        16:47:34
    3        21:15:59
    4        16:49:49
               ...   
    91863    23:56:01
    91864    23:57:24
    91865    23:54:34
    91866    23:55:06
    91867    23:58:59
    Name: 下单时间, Length: 91868, dtype: object



- 建立编码函数


```python
def encodeM(column,train,test,newcolumn="下单分钟"):
    "本函数用于转化分钟"
    
    dic = {}
    feature = train.loc[:,column].apply(lambda x: (int(x[3:5]) > 30))
    unique_ = np.sort(feature.unique())
    for code, category in enumerate(unique_):
        dic[category] = code
        
    #如果需要，重建用于覆盖的特征
    train[newcolumn] = feature
    train[newcolumn] = train[newcolumn].map(dic)
    
    #使用训练集上生成的字典转化测试集
    test[newcolumn] = test.loc[:,column].apply(lambda x: (int(x[3:5]) > 30))
    test[newcolumn] = test[newcolumn].map(dic)
    
    return train,test
```


```python
def encodeH(column,train,test,newcolumn="下单小时"):
    "本函数用于转化小时"

    dic = {}
    feature = train.loc[:,column].apply(lambda x: x[:2])
    unique_ = np.sort(feature.unique())
    for code, category in enumerate(unique_):
        dic[category] = code
        
    #如果需要，重建用于覆盖的特征
    train[newcolumn] = feature
    train[newcolumn] = train[newcolumn].map(dic)
    
    #使用训练集上生成的字典转化测试集
    test[newcolumn] = test.loc[:,column].apply(lambda x: x[:2])
    test[newcolumn] = test[newcolumn].map(dic)
    
    return train,test
```

- 编码函数拆分详解


```python
#以下单分钟为例进行详细拆解
feature = train.loc[:,"下单时间"].apply(lambda x: (int(x[3:5]) > 30))
```


```python
feature.head()
```




    0    False
    1     True
    2     True
    3    False
    4     True
    Name: 下单时间, dtype: bool




```python
unique_ = np.sort(feature.unique())
```


```python
unique_
```




    array([False,  True])




```python
dic = {} #建立字典
for code, category in enumerate(unique_):
    dic[category] = code
```


```python
dic
```




    {False: 0, True: 1}




```python
feature.map(dic)
```




    0        0
    1        1
    2        1
    3        0
    4        1
            ..
    91863    1
    91864    1
    91865    1
    91866    1
    91867    1
    Name: 下单时间, Length: 91868, dtype: int64



以上过程可以使用sklearn中的OrdinalEncoder来完成，但我们在这里手写了编译函数，是为后续不能够使用sklearn来编码的特征做准备。

- 运行函数，进行编码


```python
train,test = encodeM("下单时间",train,test)
train,test = encodeH("下单时间",train,test)
```


```python
train.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>下单时间</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>下单用户ID</th>
      <th>城市</th>
      <th>下单分钟</th>
      <th>下单小时</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4283851335</td>
      <td>14:09:49</td>
      <td>手机摄影数码</td>
      <td>POP</td>
      <td>8002042497</td>
      <td>三星</td>
      <td>766000.0</td>
      <td>200</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>dakehu_zy</td>
      <td>上海市</td>
      <td>0</td>
      <td>14</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>4281111595</td>
      <td>10:44:46</td>
      <td>家具建材</td>
      <td>POP</td>
      <td>8002199518</td>
      <td>纬度空间</td>
      <td>100.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>nonscorpio</td>
      <td>广州市</td>
      <td>1</td>
      <td>10</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4106833871</td>
      <td>16:47:34</td>
      <td>家居日用</td>
      <td>POP</td>
      <td>8002212182</td>
      <td>品道天元</td>
      <td>8800.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>qq-edf69d7</td>
      <td>深圳市</td>
      <td>1</td>
      <td>16</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4253622967</td>
      <td>21:15:59</td>
      <td>电脑办公打印文仪</td>
      <td>POP</td>
      <td>8001748897</td>
      <td>清华同方</td>
      <td>880.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>benson2570</td>
      <td>宿迁市</td>
      <td>0</td>
      <td>21</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4276159555</td>
      <td>16:49:49</td>
      <td>家居日用</td>
      <td>GO</td>
      <td>1000341307</td>
      <td>乐扣乐扣</td>
      <td>4900.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>dakehu_zy</td>
      <td>西安市</td>
      <td>1</td>
      <td>16</td>
    </tr>
  </tbody>
</table>
</div>



- 删除下单时间


```python
train.drop(columns="下单时间",inplace=True)
test.drop(columns="下单时间",inplace=True)
```

- 将处理后的数据单独保存


```python
train.to_csv(r'data\train.csv')
test.to_csv(r'data\test.csv')
```

   

#### 4.**支付方式：支付渠道的异常风险评估**


```python
#train = pd.read_csv(r'data\train.csv',index_col=0)
#test = pd.read_csv(r'data\test.csv',index_col=0)
```

在数据集中，共有五大类支付方式，而五大类支付方式下的订单异常风险不同。有的支付方式可能有很高的风险，例如合并支付。如果商家进行刷单，或者竞争对手恶意刷单，那他们应该会倾向于使用简单明了的合并支付或在线支付方式。同时，货到付款时一个异常风险很低的方式，因为平台的“货到付款”功能往往只开放给极度受信任、或信用评级很高的用户，因此很少会出现恶意订单。相对的，货到付款的主要异常风险在于物流风险。

- 异常风险的关键评估指标：异常率

**异常率是指异常交易/全部交易的比例，异常率越高则说明异常风险越高**。对于每个特征，我们都可以计算其不同类别下的异常率，以确定特定特征/特定类别与异常风险的关系。


```python
train["支付方式"].value_counts()
```




    合并支付    71893
    货到付款    18321
    当当支付     1226
    在线支付      290
    账户余额      138
    Name: 支付方式, dtype: int64




```python
train.groupby("支付方式")["异常"].mean()
```




    支付方式
    合并支付    0.275173
    在线支付    0.251724
    当当支付    0.044861
    账户余额    0.028986
    货到付款    0.000000
    Name: 异常, dtype: float64




```python
dict(train.groupby("支付方式")["异常"].mean())
```




    {'合并支付': 0.27517282628350465,
     '在线支付': 0.2517241379310345,
     '当当支付': 0.044861337683523655,
     '账户余额': 0.028985507246376812,
     '货到付款': 0.0}



果然，合并支付与在线支付两种方式的异常率很高，占了该支付方式下全部样本的25%以上，剩下的支付方式风险很小。我们可以将该异常率作为**聚合特征**放入特征矩阵。**聚合特征是使用groupby函数对离散型变量进行聚合后获得的新特征，该新特征中每一个类别对应一个值，该值对于该类别具有某种业务意义**。在实际应用中，大量增加聚合特征可以极大诚度地提升树及集成模型的表现。所以理论上来说，只要有业务意义，我们可以按照支付支付方式对任意特征进行聚合。在这里，我们对异常特征聚合求解异常率作为例子。

以下是计算聚合异常率并放入特征矩阵的函数：


```python
def GroupByFeature(column,train,test,newcolumn):
    
    #使用训练集数据创建字典
    dic = dict(train.groupby(column)["异常"].mean())
    
    #建立新特征
    train[newcolumn] = train[column].map(dic)
    test[newcolumn] = test[column].map(dic)
    
    return train, test
```


```python
train,test = GroupByFeature("支付方式",train,test,"支付方式异常率")
```


```python
train.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>下单用户ID</th>
      <th>城市</th>
      <th>下单分钟</th>
      <th>下单小时</th>
      <th>支付方式异常率</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4283851335</td>
      <td>手机摄影数码</td>
      <td>POP</td>
      <td>8002042497</td>
      <td>三星</td>
      <td>766000.0</td>
      <td>200</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>dakehu_zy</td>
      <td>上海市</td>
      <td>0</td>
      <td>14</td>
      <td>0.275173</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>4281111595</td>
      <td>家具建材</td>
      <td>POP</td>
      <td>8002199518</td>
      <td>纬度空间</td>
      <td>100.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>nonscorpio</td>
      <td>广州市</td>
      <td>1</td>
      <td>10</td>
      <td>0.275173</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4106833871</td>
      <td>家居日用</td>
      <td>POP</td>
      <td>8002212182</td>
      <td>品道天元</td>
      <td>8800.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>qq-edf69d7</td>
      <td>深圳市</td>
      <td>1</td>
      <td>16</td>
      <td>0.275173</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4253622967</td>
      <td>电脑办公打印文仪</td>
      <td>POP</td>
      <td>8001748897</td>
      <td>清华同方</td>
      <td>880.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>benson2570</td>
      <td>宿迁市</td>
      <td>0</td>
      <td>21</td>
      <td>0.275173</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4276159555</td>
      <td>家居日用</td>
      <td>GO</td>
      <td>1000341307</td>
      <td>乐扣乐扣</td>
      <td>4900.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>dakehu_zy</td>
      <td>西安市</td>
      <td>1</td>
      <td>16</td>
      <td>0.275173</td>
    </tr>
  </tbody>
</table>
</div>




```python
test.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>下单用户ID</th>
      <th>城市</th>
      <th>下单分钟</th>
      <th>下单小时</th>
      <th>支付方式异常率</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4276537082</td>
      <td>电视冰箱洗衣机空调</td>
      <td>POP</td>
      <td>8001992420</td>
      <td>樱花</td>
      <td>19900.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>qq-3be293b</td>
      <td>泉州市</td>
      <td>0</td>
      <td>14</td>
      <td>0.275173</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0</td>
      <td>3977175284</td>
      <td>手机摄影数码</td>
      <td>POP</td>
      <td>8002237611</td>
      <td>伊斯贝</td>
      <td>990.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>swt6263122</td>
      <td>宁德市</td>
      <td>0</td>
      <td>23</td>
      <td>0.275173</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4245023523</td>
      <td>家具建材</td>
      <td>POP</td>
      <td>8002199518</td>
      <td>纬度空间</td>
      <td>100.0</td>
      <td>100</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>nonscorpio</td>
      <td>广州市</td>
      <td>1</td>
      <td>10</td>
      <td>0.275173</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4284515355</td>
      <td>生活电器厨卫电器</td>
      <td>POP</td>
      <td>8001873245</td>
      <td>佳星</td>
      <td>21450.0</td>
      <td>50</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>1382227461</td>
      <td>广州市</td>
      <td>1</td>
      <td>15</td>
      <td>0.275173</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4284735147</td>
      <td>家居日用</td>
      <td>POP</td>
      <td>8002202146</td>
      <td>奕辰</td>
      <td>1950.0</td>
      <td>50</td>
      <td>主站</td>
      <td>合并支付</td>
      <td>sagggff</td>
      <td>天津市</td>
      <td>0</td>
      <td>17</td>
      <td>0.275173</td>
    </tr>
  </tbody>
</table>
</div>



- **特征编码**


```python
def encodePay(column,train,test):
    "本函数用于转化支付方式"
    
    dic = {}
    feature = train.loc[:,column]
    unique_ = np.sort(feature.unique())
    for code, category in enumerate(unique_):
        dic[category] = code
        
    #如果需要，重建用于覆盖的特征
    train[column] = train[column].map(dic)
    
    #使用训练集上生成的字典转化测试集
    test[column] = test[column].map(dic)
    
    return train,test
```


```python
train,test = encodePay("支付方式",train,test)
```


```python
train["支付方式"].value_counts()
```




    0    71893
    4    18321
    2     1226
    1      290
    3      138
    Name: 支付方式, dtype: int64



- 将处理后的特征单独保存


```python
train.to_csv(r'data\train.csv')
test.to_csv(r'data\test.csv')
```

  

#### 5. **城市：收货地点的风险评估**


```python
#train = pd.read_csv(r'data\train.csv',index_col=0)
#test = pd.read_csv(r'data\test.csv',index_col=0)
```

从理论上来说，收货地点与交易异常应该不存在明显的联系，但我们还是可以使用异常率来进行相关的评估。需要注意的是，城市的类别虽然只有365个，但还是远远超出一般离散型特征的分类个数，如果按照这个数量的类别进行风险评估，很难看出有用的趋势。我们需要降低城市类别数量再进行风险评估。在这里，我们将365个城市按照省进行分类，并按省份进行聚合。

- **按省份进行处理**


```python
ChinaCity = pd.read_excel(r"data\ChinaCity.xls",index_col=1)
```


```python
ChinaCity
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>省份</th>
    </tr>
    <tr>
      <th>市级</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>北京市</th>
      <td>北京市</td>
    </tr>
    <tr>
      <th>天津市</th>
      <td>天津市</td>
    </tr>
    <tr>
      <th>石家庄市</th>
      <td>河北省</td>
    </tr>
    <tr>
      <th>唐山市</th>
      <td>河北省</td>
    </tr>
    <tr>
      <th>秦皇岛市</th>
      <td>河北省</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
    </tr>
    <tr>
      <th>辽宁省其他城市</th>
      <td>辽宁省</td>
    </tr>
    <tr>
      <th>四川省其他城市</th>
      <td>四川省</td>
    </tr>
    <tr>
      <th>广东省其他城市</th>
      <td>广东省</td>
    </tr>
    <tr>
      <th>云南省其他城市</th>
      <td>云南省</td>
    </tr>
    <tr>
      <th>福建省其他城市</th>
      <td>福建省</td>
    </tr>
  </tbody>
</table>
<p>409 rows × 1 columns</p>
</div>




```python
#化为Series，方便字典的建立
ChinaCity["省份"]
```




    市级
    北京市        北京市
    天津市        天津市
    石家庄市       河北省
    唐山市        河北省
    秦皇岛市       河北省
              ... 
    辽宁省其他城市    辽宁省
    四川省其他城市    四川省
    广东省其他城市    广东省
    云南省其他城市    云南省
    福建省其他城市    福建省
    Name: 省份, Length: 409, dtype: object




```python
dict(ChinaCity["省份"])
```




    {'北京市': '北京市',
     '天津市': '天津市',
     '石家庄市': '河北省',
     '唐山市': '河北省',
     '秦皇岛市': '河北省',
     '邯郸市': '河北省',
     '邢台市': '河北省',
     '保定市': '河北省',
     '张家口市': '河北省',
     '承德市': '河北省',
     '沧州市': '河北省',
     '廊坊市': '河北省',
     '衡水市': '河北省',
     '太原市': '山西省',
     '大同市': '山西省',
     '阳泉市': '山西省',
     '长治市': '山西省',
     '晋城市': '山西省',
     '朔州市': '山西省',
     '忻州市': '山西省',
     '吕梁市': '山西省',
     '晋中市': '山西省',
     '临汾市': '山西省',
     '运城市': '山西省',
     '呼和浩特市': '内蒙古自治区',
     '包头市': '内蒙古自治区',
     '乌海市': '内蒙古自治区',
     '赤峰市': '内蒙古自治区',
     '呼伦贝尔市': '内蒙古自治区',
     '兴安盟': '内蒙古自治区',
     '通辽市': '内蒙古自治区',
     '锡林郭勒盟': '内蒙古自治区',
     '乌兰察布市': '内蒙古自治区',
     '鄂尔多斯市': '内蒙古自治区',
     '巴彦淖尔市': '内蒙古自治区',
     '阿拉善盟': '内蒙古自治区',
     '沈阳市': '辽宁省',
     '大连市': '辽宁省',
     '鞍山市': '辽宁省',
     '抚顺市': '辽宁省',
     '本溪市': '辽宁省',
     '丹东市': '辽宁省',
     '锦州市': '辽宁省',
     '营口市': '辽宁省',
     '阜新市': '辽宁省',
     '辽阳市': '辽宁省',
     '盘锦市': '辽宁省',
     '铁岭市': '辽宁省',
     '朝阳市': '辽宁省',
     '葫芦岛市': '辽宁省',
     '长春市': '吉林省',
     '吉林市': '吉林省',
     '四平市': '吉林省',
     '辽源市': '吉林省',
     '通化市': '吉林省',
     '白山市': '吉林省',
     '松原市': '吉林省',
     '白城市': '吉林省',
     '延边州': '吉林省',
     '哈尔滨市': '黑龙江省',
     '齐齐哈尔市': '黑龙江省',
     '鸡西市': '黑龙江省',
     '鹤岗市': '黑龙江省',
     '双鸭山市': '黑龙江省',
     '大庆市': '黑龙江省',
     '伊春市': '黑龙江省',
     '佳木斯市': '黑龙江省',
     '七台河市': '黑龙江省',
     '牡丹江市': '黑龙江省',
     '黑河市': '黑龙江省',
     '绥化市': '黑龙江省',
     '大兴安岭地区': '黑龙江省',
     '上海市': '上海市',
     '南京市': '江苏省',
     '无锡市': '江苏省',
     '徐州市': '江苏省',
     '常州市': '江苏省',
     '苏州市': '江苏省',
     '南通市': '江苏省',
     '连云港市': '江苏省',
     '淮安市': '江苏省',
     '盐城市': '江苏省',
     '扬州市': '江苏省',
     '镇江市': '江苏省',
     '泰州市': '江苏省',
     '宿迁市': '江苏省',
     '杭州市': '浙江省',
     '宁波市': '浙江省',
     '温州市': '浙江省',
     '嘉兴市': '浙江省',
     '湖州市': '浙江省',
     '绍兴市': '浙江省',
     '金华市': '浙江省',
     '衢州市': '浙江省',
     '舟山市': '浙江省',
     '台州市': '浙江省',
     '丽水市': '浙江省',
     '巢湖市': '安徽省',
     '亳州市': '安徽省',
     '合肥市': '安徽省',
     '芜湖市': '安徽省',
     '蚌埠市': '安徽省',
     '淮南市': '安徽省',
     '马鞍山市': '安徽省',
     '淮北市': '安徽省',
     '铜陵市': '安徽省',
     '安庆市': '安徽省',
     '黄山市': '安徽省',
     '滁州市': '安徽省',
     '阜阳市': '安徽省',
     '宿州市': '安徽省',
     '六安市': '安徽省',
     '宣城市': '安徽省',
     '池州市': '安徽省',
     '福州市': '福建省',
     '厦门市': '福建省',
     '宁德市': '福建省',
     '莆田市': '福建省',
     '泉州市': '福建省',
     '漳州市': '福建省',
     '龙岩市': '福建省',
     '三明市': '福建省',
     '南平市': '福建省',
     '南昌市': '江西省',
     '景德镇市': '江西省',
     '萍乡市': '江西省',
     '九江市': '江西省',
     '新余市': '江西省',
     '鹰潭市': '江西省',
     '赣州市': '江西省',
     '宜春市': '江西省',
     '上饶市': '江西省',
     '吉安市': '江西省',
     '抚州市': '江西省',
     '济南市': '山东省',
     '青岛市': '山东省',
     '淄博市': '山东省',
     '枣庄市': '山东省',
     '东营市': '山东省',
     '烟台市': '山东省',
     '潍坊市': '山东省',
     '济宁市': '山东省',
     '泰安市': '山东省',
     '威海市': '山东省',
     '日照市': '山东省',
     '莱芜市': '山东省',
     '临沂市': '山东省',
     '德州市': '山东省',
     '聊城市': '山东省',
     '滨州市': '山东省',
     '荷泽市': '山东省',
     '郑州市': '河南省',
     '开封市': '河南省',
     '洛阳市': '河南省',
     '平顶山市': '河南省',
     '安阳市': '河南省',
     '鹤壁市': '河南省',
     '新乡市': '河南省',
     '焦作市': '河南省',
     '濮阳市': '河南省',
     '许昌市': '河南省',
     '漯河市': '河南省',
     '三门峡市': '河南省',
     '南阳市': '河南省',
     '商丘市': '河南省',
     '信阳市': '河南省',
     '周口市': '河南省',
     '驻马店市': '河南省',
     '济源市': '河南省',
     '武汉市': '湖北省',
     '黄石市': '湖北省',
     '十堰市': '湖北省',
     '宜昌市': '湖北省',
     '襄樊市': '湖北省',
     '襄阳市': '湖北省',
     '鄂州市': '湖北省',
     '荆门市': '湖北省',
     '孝感市': '湖北省',
     '荆州市': '湖北省',
     '黄冈市': '湖北省',
     '咸宁市': '湖北省',
     '恩施州': '湖北省',
     '仙桃市': '湖北省',
     '潜江市': '湖北省',
     '天门市': '湖北省',
     '神农架林区': '湖北省',
     '随州市': '湖北省',
     '长沙市': '湖南省',
     '株洲市': '湖南省',
     '湘潭市': '湖南省',
     '衡阳市': '湖南省',
     '邵阳市': '湖南省',
     '岳阳市': '湖南省',
     '常德市': '湖南省',
     '张家界市': '湖南省',
     '益阳市': '湖南省',
     '郴州市': '湖南省',
     '永州市': '湖南省',
     '怀化市': '湖南省',
     '娄底市': '湖南省',
     '湘西州': '湖南省',
     '广州市': '广东省',
     '韶关市': '广东省',
     '深圳市': '广东省',
     '珠海市': '广东省',
     '汕头市': '广东省',
     '佛山市': '广东省',
     '江门市': '广东省',
     '湛江市': '广东省',
     '茂名市': '广东省',
     '肇庆市': '广东省',
     '惠州市': '广东省',
     '梅州市': '广东省',
     '汕尾市': '广东省',
     '河源市': '广东省',
     '阳江市': '广东省',
     '清远市': '广东省',
     '东莞市': '广东省',
     '中山市': '广东省',
     '潮州市': '广东省',
     '揭阳市': '广东省',
     '云浮市': '广东省',
     '南宁市': '广西壮族自治区',
     '柳州市': '广西壮族自治区',
     '桂林市': '广西壮族自治区',
     '梧州市': '广西壮族自治区',
     '北海市': '广西壮族自治区',
     '防城港市': '广西壮族自治区',
     '钦州市': '广西壮族自治区',
     '贵港市': '广西壮族自治区',
     '玉林市': '广西壮族自治区',
     '崇左市': '广西壮族自治区',
     '来宾市': '广西壮族自治区',
     '贺州市': '广西壮族自治区',
     '百色市': '广西壮族自治区',
     '河池市': '广西壮族自治区',
     '琼海市': '海南省',
     '儋州市': '海南省',
     '五指山市': '海南省',
     '文昌市': '海南省',
     '万宁市': '海南省',
     '东方市': '海南省',
     '定安县': '海南省',
     '屯昌县': '海南省',
     '澄迈县': '海南省',
     '临高县': '海南省',
     '白沙县': '海南省',
     '昌江县': '海南省',
     '乐东县': '海南省',
     '陵水县': '海南省',
     '保亭县': '海南省',
     '琼中州': '海南省',
     '海口市': '海南省',
     '三亚市': '海南省',
     '重庆市': '重庆市',
     '成都市': '四川省',
     '自贡市': '四川省',
     '攀枝花市': '四川省',
     '泸州市': '四川省',
     '德阳市': '四川省',
     '绵阳市': '四川省',
     '广元市': '四川省',
     '遂宁市': '四川省',
     '内江市': '四川省',
     '乐山市': '四川省',
     '南充市': '四川省',
     '宜宾市': '四川省',
     '广安市': '四川省',
     '达州市': '四川省',
     '雅安市': '四川省',
     '阿坝州': '四川省',
     '甘孜州': '四川省',
     '凉山州': '四川省',
     '巴中市': '四川省',
     '眉山市': '四川省',
     '资阳市': '四川省',
     '贵阳市': '贵州省',
     '六盘水市': '贵州省',
     '遵义市': '贵州省',
     '铜仁地区': '贵州省',
     '黔西州': '贵州省',
     '毕节地区': '贵州省',
     '安顺市': '贵州省',
     '黔东州': '贵州省',
     '黔东南州': '贵州省',
     '黔西南州': '贵州省',
     '黔南州': '贵州省',
     '昆明市': '云南省',
     '曲靖市': '云南省',
     '玉溪市': '云南省',
     '昭通市': '云南省',
     '楚雄州': '云南省',
     '红河州': '云南省',
     '文山州': '云南省',
     '普洱市': '云南省',
     '西双版纳州': '云南省',
     '大理州': '云南省',
     '保山市': '云南省',
     '德宏州': '云南省',
     '丽江市': '云南省',
     '怒江州': '云南省',
     '迪庆州': '云南省',
     '临沧市': '云南省',
     '拉萨市': '西藏自治区',
     '昌都地区': '西藏自治区',
     '山南地区': '西藏自治区',
     '日喀则市': '西藏自治区',
     '那曲市': '西藏自治区',
     '阿里地区': '西藏自治区',
     '林芝地区': '西藏自治区',
     '西安市': '陕西省',
     '铜川市': '陕西省',
     '宝鸡市': '陕西省',
     '咸阳市': '陕西省',
     '渭南市': '陕西省',
     '延安市': '陕西省',
     '汉中市': '陕西省',
     '安康市': '陕西省',
     '商洛市': '陕西省',
     '榆林市': '陕西省',
     '兰州市': '甘肃省',
     '嘉峪关市': '甘肃省',
     '金昌市': '甘肃省',
     '白银市': '甘肃省',
     '天水市': '甘肃省',
     '酒泉市': '甘肃省',
     '张掖市': '甘肃省',
     '武威市': '甘肃省',
     '定西市': '甘肃省',
     '陇南市': '甘肃省',
     '平凉市': '甘肃省',
     '庆阳市': '甘肃省',
     '临夏州': '甘肃省',
     '甘南州': '甘肃省',
     '西宁市': '青海省',
     '海东地区': '青海省',
     '海北州': '青海省',
     '黄南州': '青海省',
     '海南州': '青海省',
     '果洛州': '青海省',
     '玉树州': '青海省',
     '海西州': '青海省',
     '银川市': '宁夏回族自治区',
     '石嘴山市': '宁夏回族自治区',
     '吴忠市': '宁夏回族自治区',
     '固原市': '宁夏回族自治区',
     '中卫市': '宁夏回族自治区',
     '乌鲁木齐市': '新疆维吾尔自治区',
     '克拉玛依市': '新疆维吾尔自治区',
     '吐鲁番地区': '新疆维吾尔自治区',
     '哈密地区': '新疆维吾尔自治区',
     '昌吉州': '新疆维吾尔自治区',
     '昌吉回族自治州': '新疆维吾尔自治区',
     '博尔州': '新疆维吾尔自治区',
     '博尔塔拉蒙古自治州': '新疆维吾尔自治区',
     '巴音州': '新疆维吾尔自治区',
     '巴音郭楞蒙古自治州': '新疆维吾尔自治区',
     '阿克苏地区': '新疆维吾尔自治区',
     '克孜州': '新疆维吾尔自治区',
     '克孜勒苏柯尔克孜自治州': '新疆维吾尔自治区',
     '喀什地区': '新疆维吾尔自治区',
     '和田地区': '新疆维吾尔自治区',
     '伊犁州': '新疆维吾尔自治区',
     '伊犁哈萨克自治州': '新疆维吾尔自治区',
     '塔城地区': '新疆维吾尔自治区',
     '阿勒泰地区': '新疆维吾尔自治区',
     '石河子市': '新疆维吾尔自治区',
     '阿拉尔市': '新疆维吾尔自治区',
     '图木舒克市': '新疆维吾尔自治区',
     '五家渠市': '新疆维吾尔自治区',
     '天津市其他地区': '天津市',
     '河北省其他地区': '河北省',
     '山西省其他地区': '山西省',
     '内蒙古自治区其他地区': '内蒙古自治区',
     '辽宁省其他地区': '辽宁省',
     '吉林省其他地区': '吉林省',
     '黑龙江省其他地区': '黑龙江省',
     '上海市其他地区': '上海市',
     '江苏省其他地区': '江苏省',
     '浙江省其他地区': '浙江省',
     '安徽省其他地区': '安徽省',
     '福建省其他地区': '福建省',
     '江西省其他地区': '江西省',
     '山东省其他地区': '山东省',
     '河南省其他地区': '河南省',
     '湖北省其他地区': '湖北省',
     '湖南省其他地区': '湖南省',
     '广东省其他地区': '广东省',
     '广西壮族自治区其他地区': '广西壮族自治区',
     '海南省其他地区': '海南省',
     '重庆市其他地区': '重庆市',
     '四川省其他地区': '四川省',
     '贵州省其他地区': '贵州省',
     '云南省其他地区': '云南省',
     '西藏自治区其他地区': '西藏自治区',
     '陕西省其他地区': '陕西省',
     '甘肃省其他地区': '甘肃省',
     '青海省其他地区': '青海省',
     '宁夏回族自治区其他地区': '宁夏回族自治区',
     '新疆维吾尔自治区其他地区': '新疆维吾尔自治区',
     '河北省其他城市': '河北省',
     '浙江省其他城市': '浙江省',
     '江苏省其他城市': '江苏省',
     '湖南省其他城市': '湖南省',
     '辽宁省其他城市': '辽宁省',
     '四川省其他城市': '四川省',
     '广东省其他城市': '广东省',
     '云南省其他城市': '云南省',
     '福建省其他城市': '福建省'}




```python
train["省份"] = train["城市"].map(dict(ChinaCity["省份"]))
```


```python
#由于匹配数据不是我们自己编写，一定要确认map之后没有缺失值
train["省份"].isnull().sum()
```




    0




```python
train.groupby(["省份"])["异常"].mean().sort_values(ascending=False)
```




    省份
    青海省         0.382979
    内蒙古自治区      0.309628
    西藏自治区       0.272727
    山西省         0.256000
    甘肃省         0.255043
    海南省         0.250318
    江西省         0.245702
    北京市         0.241595
    陕西省         0.236769
    河北省         0.236292
    宁夏回族自治区     0.233161
    重庆市         0.232558
    新疆维吾尔自治区    0.231325
    河南省         0.225344
    吉林省         0.223310
    广东省         0.222260
    浙江省         0.219894
    山东省         0.217832
    湖北省         0.217329
    福建省         0.215807
    天津市         0.215111
    江苏省         0.212617
    辽宁省         0.211465
    云南省         0.207724
    湖南省         0.207155
    上海市         0.206912
    广西壮族自治区     0.201106
    四川省         0.190524
    黑龙江省        0.181818
    安徽省         0.159470
    贵州省         0.072279
    Name: 异常, dtype: float64




```python
df = train.groupby(["省份"])["异常"].mean().sort_values(ascending=False)
```


```python
plt.figure(figsize=(15,6),dpi=80)
sns.set(style="white",font="Simhei", font_scale=1.1)
#绘制三个坐标轴不一样的图像

plt.bar(df.index,0.5,color="orange",alpha=0.6,)
plt.bar(df.index,df.values,color="#e66765",alpha=1)
plt.title("异常交易/全部交易的比例",fontsize=15)
plt.ylim(0, 0.52)
plt.yticks(ticks=np.arange(0,0.5,step=0.1),labels=["0%","10%","20%","30%","40%","50%"],fontsize=20)
plt.xticks(range(len(df)),df.index,fontsize=15,rotation=45,ha='right')
plt.show()
```


    
![png](output_134_0.png)
    


异常率在省份上表现出较大的差异，其中青海、内蒙古自治区、以及西藏自治区的的异常率远高于其他城市，可能是由于物流发展程度较低导致。同时异常订单较多的省市或多或少都有大量少数民族自治区。同时安徽、黑龙江、四川、贵州异常率很低（低于20%），光从省份上来说很难看出实际原因，可能是订单本身较少的缘故。其他大部分城市的异常率都在20~25%之间，说明这个异常率对各个省份来说都是正常的。现在，我们可以将依据省份进行聚合的异常率作为新的特征放入特征矩阵。


```python
train["省份"] = train["城市"].map(dict(ChinaCity["省份"]))
test["省份"] = test["城市"].map(dict(ChinaCity["省份"]))
```


```python
#检查是否需要在特征构建函数上稍作修改
def GroupByFeature(column,train,test,newcolumn):
    
    #使用训练集数据创建字典
    dic = dict(train.groupby(column)["异常"].mean())
    
    #建立新特征
    train[newcolumn] = train[column].map(dic)
    test[newcolumn] = test[column].map(dic)
    
    return train, test
```


```python
train, test = GroupByFeature("省份",train,test,"省份异常率")
```


```python
train.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>下单用户ID</th>
      <th>城市</th>
      <th>下单分钟</th>
      <th>下单小时</th>
      <th>支付方式异常率</th>
      <th>省份</th>
      <th>省份异常率</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4283851335</td>
      <td>手机摄影数码</td>
      <td>POP</td>
      <td>8002042497</td>
      <td>三星</td>
      <td>766000.0</td>
      <td>200</td>
      <td>主站</td>
      <td>0</td>
      <td>dakehu_zy</td>
      <td>上海市</td>
      <td>0</td>
      <td>14</td>
      <td>0.275173</td>
      <td>上海市</td>
      <td>0.206912</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>4281111595</td>
      <td>家具建材</td>
      <td>POP</td>
      <td>8002199518</td>
      <td>纬度空间</td>
      <td>100.0</td>
      <td>100</td>
      <td>主站</td>
      <td>0</td>
      <td>nonscorpio</td>
      <td>广州市</td>
      <td>1</td>
      <td>10</td>
      <td>0.275173</td>
      <td>广东省</td>
      <td>0.222260</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4106833871</td>
      <td>家居日用</td>
      <td>POP</td>
      <td>8002212182</td>
      <td>品道天元</td>
      <td>8800.0</td>
      <td>100</td>
      <td>主站</td>
      <td>0</td>
      <td>qq-edf69d7</td>
      <td>深圳市</td>
      <td>1</td>
      <td>16</td>
      <td>0.275173</td>
      <td>广东省</td>
      <td>0.222260</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4253622967</td>
      <td>电脑办公打印文仪</td>
      <td>POP</td>
      <td>8001748897</td>
      <td>清华同方</td>
      <td>880.0</td>
      <td>100</td>
      <td>主站</td>
      <td>0</td>
      <td>benson2570</td>
      <td>宿迁市</td>
      <td>0</td>
      <td>21</td>
      <td>0.275173</td>
      <td>江苏省</td>
      <td>0.212617</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4276159555</td>
      <td>家居日用</td>
      <td>GO</td>
      <td>1000341307</td>
      <td>乐扣乐扣</td>
      <td>4900.0</td>
      <td>100</td>
      <td>主站</td>
      <td>0</td>
      <td>dakehu_zy</td>
      <td>西安市</td>
      <td>1</td>
      <td>16</td>
      <td>0.275173</td>
      <td>陕西省</td>
      <td>0.236769</td>
    </tr>
  </tbody>
</table>
</div>



再次确认训练集、测试集中没有缺失值。


```python
train.isnull().sum().sum()
```




    0




```python
test.isnull().sum().sum()
```




    6



测试集中出现了缺失值，这说明映射数据的时候，测试集中出现了字典中没有包括的城市。现在我们可以看到缺失值较少，因此我们可以手动进行处理，但之后对于其他也有可能出现相似情况的特征，我们需要在编码函数中进行调整。


```python
test.isnull().sum()
```




    异常         0
    订单ID       0
    商品一级类别     0
    商品所属渠道     0
    商品ID       0
    品牌         0
    订单金额       0
    商品销售数量     0
    订单渠道       0
    支付方式       0
    下单用户ID     0
    城市         0
    下单分钟       0
    下单小时       0
    支付方式异常率    0
    省份         3
    省份异常率      3
    dtype: int64




```python
test[test["省份"].isnull()]
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>下单用户ID</th>
      <th>城市</th>
      <th>下单分钟</th>
      <th>下单小时</th>
      <th>支付方式异常率</th>
      <th>省份</th>
      <th>省份异常率</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>9393</th>
      <td>1</td>
      <td>4282946649</td>
      <td>手机摄影数码</td>
      <td>GO</td>
      <td>1000376628</td>
      <td>斐讯</td>
      <td>399.0</td>
      <td>1</td>
      <td>主站</td>
      <td>0</td>
      <td>aiai131452</td>
      <td>山西省其他城市</td>
      <td>1</td>
      <td>7</td>
      <td>0.275173</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>11613</th>
      <td>0</td>
      <td>3809475249</td>
      <td>母婴用品玩具</td>
      <td>POP</td>
      <td>8001276188</td>
      <td>大贸商</td>
      <td>109.0</td>
      <td>1</td>
      <td>主站</td>
      <td>0</td>
      <td>guoqingas</td>
      <td>山东省其他城市</td>
      <td>1</td>
      <td>10</td>
      <td>0.275173</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>35611</th>
      <td>0</td>
      <td>4283977714</td>
      <td>生活电器厨卫电器</td>
      <td>GO</td>
      <td>1000006426</td>
      <td>飞利浦</td>
      <td>299.0</td>
      <td>1</td>
      <td>主站</td>
      <td>4</td>
      <td>1587002842</td>
      <td>江西省其他城市</td>
      <td>1</td>
      <td>13</td>
      <td>0.000000</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
</div>




```python
test.loc[9393,"省份"] = "山西省"
test.loc[11613,"省份"] = "山东省"
test.loc[35611,"省份"] = "江西省"
```


```python
test.loc[test["省份"]=="山西省","省份异常率"]
```




    140      0.256
    469      0.256
    503      0.256
    560      0.256
    605      0.256
             ...  
    39180    0.256
    39213    0.256
    39312    0.256
    39315    0.256
    39327    0.256
    Name: 省份异常率, Length: 746, dtype: float64




```python
test.loc[test["省份"]=="山东省","省份异常率"]
```




    27       0.217832
    84       0.217832
    94       0.217832
    103      0.217832
    105      0.217832
               ...   
    39270    0.217832
    39286    0.217832
    39287    0.217832
    39288    0.217832
    39358    0.217832
    Name: 省份异常率, Length: 2528, dtype: float64




```python
test.loc[test["省份"]=="江西省","省份异常率"]
```




    62       0.245702
    82       0.245702
    95       0.245702
    149      0.245702
    276      0.245702
               ...   
    39033    0.245702
    39086    0.245702
    39147    0.245702
    39148    0.245702
    39258    0.245702
    Name: 省份异常率, Length: 554, dtype: float64




```python
test.loc[9393,"省份异常率"] = 0.256
test.loc[11613,"省份异常率"] = 0.217832
test.loc[35611,"省份异常率"] = 0.245702
```


```python
test.isnull().sum().sum()
```




    0



- **特征编码**

现在我们有两个特征需要编码，一个是城市，另一个是省份。


```python
def encodeCityProvince(column,train,test):
    "本函数用于编码城市与省份"
    
    dic = {}
    feature = train.loc[:,column]
    unique_ = np.sort(feature.unique())
    for code, category in enumerate(unique_):
        dic[category] = code
        
    #如果需要，重建用于覆盖的特征
    train[column] = train[column].map(dic)
    
    #使用训练集上生成的字典转化测试集
    test[column] = test[column].map(dic)
    
    return train,test
```


```python
for column in ["城市","省份"]:
    train,test = encodeCityProvince(column,train,test)
```


```python
train.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>下单用户ID</th>
      <th>城市</th>
      <th>下单分钟</th>
      <th>下单小时</th>
      <th>支付方式异常率</th>
      <th>省份</th>
      <th>省份异常率</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4283851335</td>
      <td>手机摄影数码</td>
      <td>POP</td>
      <td>8002042497</td>
      <td>三星</td>
      <td>766000.0</td>
      <td>200</td>
      <td>主站</td>
      <td>0</td>
      <td>dakehu_zy</td>
      <td>5</td>
      <td>0</td>
      <td>14</td>
      <td>0.275173</td>
      <td>0</td>
      <td>0.206912</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>4281111595</td>
      <td>家具建材</td>
      <td>POP</td>
      <td>8002199518</td>
      <td>纬度空间</td>
      <td>100.0</td>
      <td>100</td>
      <td>主站</td>
      <td>0</td>
      <td>nonscorpio</td>
      <td>131</td>
      <td>1</td>
      <td>10</td>
      <td>0.275173</td>
      <td>11</td>
      <td>0.222260</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4106833871</td>
      <td>家居日用</td>
      <td>POP</td>
      <td>8002212182</td>
      <td>品道天元</td>
      <td>8800.0</td>
      <td>100</td>
      <td>主站</td>
      <td>0</td>
      <td>qq-edf69d7</td>
      <td>220</td>
      <td>1</td>
      <td>16</td>
      <td>0.275173</td>
      <td>11</td>
      <td>0.222260</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4253622967</td>
      <td>电脑办公打印文仪</td>
      <td>POP</td>
      <td>8001748897</td>
      <td>清华同方</td>
      <td>880.0</td>
      <td>100</td>
      <td>主站</td>
      <td>0</td>
      <td>benson2570</td>
      <td>115</td>
      <td>0</td>
      <td>21</td>
      <td>0.275173</td>
      <td>14</td>
      <td>0.212617</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4276159555</td>
      <td>家居日用</td>
      <td>GO</td>
      <td>1000341307</td>
      <td>乐扣乐扣</td>
      <td>4900.0</td>
      <td>100</td>
      <td>主站</td>
      <td>0</td>
      <td>dakehu_zy</td>
      <td>289</td>
      <td>1</td>
      <td>16</td>
      <td>0.275173</td>
      <td>28</td>
      <td>0.236769</td>
    </tr>
  </tbody>
</table>
</div>




```python
test.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>下单用户ID</th>
      <th>城市</th>
      <th>下单分钟</th>
      <th>下单小时</th>
      <th>支付方式异常率</th>
      <th>省份</th>
      <th>省份异常率</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4276537082</td>
      <td>电视冰箱洗衣机空调</td>
      <td>POP</td>
      <td>8001992420</td>
      <td>樱花</td>
      <td>19900.0</td>
      <td>100</td>
      <td>主站</td>
      <td>0</td>
      <td>qq-3be293b</td>
      <td>204.0</td>
      <td>0</td>
      <td>14</td>
      <td>0.275173</td>
      <td>23</td>
      <td>0.215807</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0</td>
      <td>3977175284</td>
      <td>手机摄影数码</td>
      <td>POP</td>
      <td>8002237611</td>
      <td>伊斯贝</td>
      <td>990.0</td>
      <td>100</td>
      <td>主站</td>
      <td>0</td>
      <td>swt6263122</td>
      <td>101.0</td>
      <td>0</td>
      <td>23</td>
      <td>0.275173</td>
      <td>23</td>
      <td>0.215807</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4245023523</td>
      <td>家具建材</td>
      <td>POP</td>
      <td>8002199518</td>
      <td>纬度空间</td>
      <td>100.0</td>
      <td>100</td>
      <td>主站</td>
      <td>0</td>
      <td>nonscorpio</td>
      <td>131.0</td>
      <td>1</td>
      <td>10</td>
      <td>0.275173</td>
      <td>11</td>
      <td>0.222260</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4284515355</td>
      <td>生活电器厨卫电器</td>
      <td>POP</td>
      <td>8001873245</td>
      <td>佳星</td>
      <td>21450.0</td>
      <td>50</td>
      <td>主站</td>
      <td>0</td>
      <td>1382227461</td>
      <td>131.0</td>
      <td>1</td>
      <td>15</td>
      <td>0.275173</td>
      <td>11</td>
      <td>0.222260</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4284735147</td>
      <td>家居日用</td>
      <td>POP</td>
      <td>8002202146</td>
      <td>奕辰</td>
      <td>1950.0</td>
      <td>50</td>
      <td>主站</td>
      <td>0</td>
      <td>sagggff</td>
      <td>95.0</td>
      <td>0</td>
      <td>17</td>
      <td>0.275173</td>
      <td>6</td>
      <td>0.215111</td>
    </tr>
  </tbody>
</table>
</div>




```python
test.isnull().sum()
```




    异常         0
    订单ID       0
    商品一级类别     0
    商品所属渠道     0
    商品ID       0
    品牌         0
    订单金额       0
    商品销售数量     0
    订单渠道       0
    支付方式       0
    下单用户ID     0
    城市         3
    下单分钟       0
    下单小时       0
    支付方式异常率    0
    省份         0
    省份异常率      0
    dtype: int64



同样出现了缺失值，由于数量较少，因此我们也手动调整。


```python
test["城市"].value_counts()
```




    50.0     4066
    5.0      1996
    131.0    1786
    220.0    1577
    95.0     1005
             ... 
    261.0       1
    41.0        1
    245.0       1
    224.0       1
    28.0        1
    Name: 城市, Length: 349, dtype: int64




```python
test.loc[test["城市"].isnull(),"城市"] = 350
```

   

- 将处理完的特征单独保存


```python
train.to_csv(r'data\train.csv')
test.to_csv(r'data\test.csv')
```

   

#### 6.**商品类别、订单渠道以及商品渠道**


```python
#train = pd.read_csv(r'data\train.csv',index_col=0)
#test = pd.read_csv(r'data\test.csv',index_col=0)
```

**如果某一类/某一件商品具有较高的退货、敲诈、纠纷风险，那这一类/一件商品的订单中、异常订单的比例应该很高**。如果存在这种商品，我们则可以在特征工程中单独标注高风险商品。同理，对于订单渠道和商品渠道，我们也可以按异常率增加特征。

先来看商品类别。通过对比每种商品类别下的异常订单率，我们可以确定是否存在异常情况特别多的商品类别：


```python
train.groupby("商品一级类别")["异常"].mean()
```




    商品一级类别
    健康医疗         0.233255
    图书音像         0.284768
    家具建材         0.262840
    家居日用         0.235079
    家纺寝居         0.173088
    手机摄影数码       0.261565
    服饰鞋帽         0.276811
    母婴用品玩具       0.173181
    汽车用品         0.229976
    生活电器厨卫电器     0.193856
    电脑办公打印文仪     0.215029
    电视冰箱洗衣机空调    0.201848
    箱包奢品         0.349172
    美妆个护         0.148900
    运动户外         0.234420
    钟表首饰         0.343860
    食品酒水         0.199508
    Name: 异常, dtype: float64




```python
df = train.groupby("商品一级类别")["异常"].mean()
```


```python
df = df.sort_values()
```


```python
plt.figure(figsize=(15,9),dpi=100)
sns.set(style="white",font="Simhei", font_scale=1.1)
#绘制三个坐标轴不一样的图像

plt.barh(df.index,0.5,color="orange",alpha=0.6,)
plt.barh(df.index,df.values,color="#e66765",alpha=1)
plt.title("异常交易/全部交易的比例",fontsize=25)
plt.xlim(0, 0.52)
plt.xticks(ticks=np.linspace(0,0.5,num=5),labels=["10%","20%","30%","40%","50%"],fontsize=20)
plt.yticks(range(17),df.index,fontsize=20)
plt.show()
```


    
![png](output_172_0.png)
    


从结果来看，异常交易比例最高的是钟表首饰、箱包奢品、图书音像，最低的是家纺、母婴用品以及美妆产品，但并未出现某一品类的异常比例严重高于其他品类的情况。异常率可以衡量一个品类的商品“可能是异常交易的风险”，因此在特征工程中，我们可以**将品类异常率作为一个聚合特征，放入我们的特征矩阵**。


```python
train.groupby("订单渠道")["异常"].mean().sort_values(ascending=False)
```




    订单渠道
    手机团购          0.501931
    抢购            0.400281
    手机抢购          0.339863
    团购            0.330159
    手机站点          0.287742
    当当            0.209125
    主站            0.167849
    do.site_id    0.097698
    Name: 异常, dtype: float64




```python
df2 = train.groupby("订单渠道")["异常"].mean().sort_values()
```


```python
plt.figure(figsize=(15,4),dpi=100)
sns.set(style="white",font="Simhei", font_scale=1.1)
#绘制三个坐标轴不一样的图像

plt.barh(df2.index,1,color="orange",alpha=0.6,)
plt.barh(df2.index,df2.values,color="#e66765",alpha=1)
plt.title("异常交易/全部交易的比例",fontsize=25)
plt.xlim(0, 0.52)
plt.xticks(ticks=np.linspace(0,0.6,num=7),labels=["10%","20%","30%","40%","50%","60%","70%"],fontsize=20)
plt.yticks(range(len(df2)),df2.index,fontsize=20)
plt.show()
```


    
![png](output_176_0.png)
    


不难发现团购、抢购模式出现异常的可能性很高，同时移动端比PC端出现异常的可能性更高。


```python
train.groupby("商品所属渠道")["异常"].mean().sort_values(ascending=False)
```




    商品所属渠道
    POP    0.294727
    GO     0.178732
    Name: 异常, dtype: float64



商品所属渠道中，POP店铺的异常率更高，而官方自营店铺的异常率较低。

- **加入新特征**


```python
for i in ["商品一级类别","商品所属渠道","订单渠道"]:
    train, test = GroupByFeature(i,train,test,i+"异常率")
```


```python
train.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>下单用户ID</th>
      <th>城市</th>
      <th>下单分钟</th>
      <th>下单小时</th>
      <th>支付方式异常率</th>
      <th>省份</th>
      <th>省份异常率</th>
      <th>商品一级类别异常率</th>
      <th>商品所属渠道异常率</th>
      <th>订单渠道异常率</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4283851335</td>
      <td>手机摄影数码</td>
      <td>POP</td>
      <td>8002042497</td>
      <td>三星</td>
      <td>766000.0</td>
      <td>200</td>
      <td>主站</td>
      <td>0</td>
      <td>dakehu_zy</td>
      <td>5</td>
      <td>0</td>
      <td>14</td>
      <td>0.275173</td>
      <td>0</td>
      <td>0.206912</td>
      <td>0.261565</td>
      <td>0.294727</td>
      <td>0.167849</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>4281111595</td>
      <td>家具建材</td>
      <td>POP</td>
      <td>8002199518</td>
      <td>纬度空间</td>
      <td>100.0</td>
      <td>100</td>
      <td>主站</td>
      <td>0</td>
      <td>nonscorpio</td>
      <td>131</td>
      <td>1</td>
      <td>10</td>
      <td>0.275173</td>
      <td>11</td>
      <td>0.222260</td>
      <td>0.262840</td>
      <td>0.294727</td>
      <td>0.167849</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4106833871</td>
      <td>家居日用</td>
      <td>POP</td>
      <td>8002212182</td>
      <td>品道天元</td>
      <td>8800.0</td>
      <td>100</td>
      <td>主站</td>
      <td>0</td>
      <td>qq-edf69d7</td>
      <td>220</td>
      <td>1</td>
      <td>16</td>
      <td>0.275173</td>
      <td>11</td>
      <td>0.222260</td>
      <td>0.235079</td>
      <td>0.294727</td>
      <td>0.167849</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4253622967</td>
      <td>电脑办公打印文仪</td>
      <td>POP</td>
      <td>8001748897</td>
      <td>清华同方</td>
      <td>880.0</td>
      <td>100</td>
      <td>主站</td>
      <td>0</td>
      <td>benson2570</td>
      <td>115</td>
      <td>0</td>
      <td>21</td>
      <td>0.275173</td>
      <td>14</td>
      <td>0.212617</td>
      <td>0.215029</td>
      <td>0.294727</td>
      <td>0.167849</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4276159555</td>
      <td>家居日用</td>
      <td>GO</td>
      <td>1000341307</td>
      <td>乐扣乐扣</td>
      <td>4900.0</td>
      <td>100</td>
      <td>主站</td>
      <td>0</td>
      <td>dakehu_zy</td>
      <td>289</td>
      <td>1</td>
      <td>16</td>
      <td>0.275173</td>
      <td>28</td>
      <td>0.236769</td>
      <td>0.235079</td>
      <td>0.178732</td>
      <td>0.167849</td>
    </tr>
  </tbody>
</table>
</div>



- **特征编码**


```python
def EasyEncode(column,train,test):
    "本函数用于编码城市与省份"
    
    dic = {}
    feature = train.loc[:,column]
    unique_ = np.sort(feature.unique())
    for code, category in enumerate(unique_):
        dic[category] = code
        
    #如果需要，重建用于覆盖的特征
    train[column] = train[column].map(dic)
    
    #使用训练集上生成的字典转化测试集
    test[column] = test[column].map(dic)
    
    return train,test
```


```python
for i in ["商品一级类别","商品所属渠道","订单渠道"]:
    train,test = EasyEncode(i,train,test)
```


```python
train.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>下单用户ID</th>
      <th>城市</th>
      <th>下单分钟</th>
      <th>下单小时</th>
      <th>支付方式异常率</th>
      <th>省份</th>
      <th>省份异常率</th>
      <th>商品一级类别异常率</th>
      <th>商品所属渠道异常率</th>
      <th>订单渠道异常率</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4283851335</td>
      <td>5</td>
      <td>1</td>
      <td>8002042497</td>
      <td>三星</td>
      <td>766000.0</td>
      <td>200</td>
      <td>1</td>
      <td>0</td>
      <td>dakehu_zy</td>
      <td>5</td>
      <td>0</td>
      <td>14</td>
      <td>0.275173</td>
      <td>0</td>
      <td>0.206912</td>
      <td>0.261565</td>
      <td>0.294727</td>
      <td>0.167849</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>4281111595</td>
      <td>2</td>
      <td>1</td>
      <td>8002199518</td>
      <td>纬度空间</td>
      <td>100.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>nonscorpio</td>
      <td>131</td>
      <td>1</td>
      <td>10</td>
      <td>0.275173</td>
      <td>11</td>
      <td>0.222260</td>
      <td>0.262840</td>
      <td>0.294727</td>
      <td>0.167849</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4106833871</td>
      <td>3</td>
      <td>1</td>
      <td>8002212182</td>
      <td>品道天元</td>
      <td>8800.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>qq-edf69d7</td>
      <td>220</td>
      <td>1</td>
      <td>16</td>
      <td>0.275173</td>
      <td>11</td>
      <td>0.222260</td>
      <td>0.235079</td>
      <td>0.294727</td>
      <td>0.167849</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4253622967</td>
      <td>10</td>
      <td>1</td>
      <td>8001748897</td>
      <td>清华同方</td>
      <td>880.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>benson2570</td>
      <td>115</td>
      <td>0</td>
      <td>21</td>
      <td>0.275173</td>
      <td>14</td>
      <td>0.212617</td>
      <td>0.215029</td>
      <td>0.294727</td>
      <td>0.167849</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4276159555</td>
      <td>3</td>
      <td>0</td>
      <td>1000341307</td>
      <td>乐扣乐扣</td>
      <td>4900.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>dakehu_zy</td>
      <td>289</td>
      <td>1</td>
      <td>16</td>
      <td>0.275173</td>
      <td>28</td>
      <td>0.236769</td>
      <td>0.235079</td>
      <td>0.178732</td>
      <td>0.167849</td>
    </tr>
  </tbody>
</table>
</div>



- 将处理后的数据单独保存


```python
train.to_csv(r'data\train.csv')
test.to_csv(r'data\test.csv')
```

   

#### 7. **多类别字段的预处理：用户ID&商品ID&商品品牌**


```python
#train = pd.read_csv(r'data\train.csv',index_col=0)
#test = pd.read_csv(r'data\test.csv',index_col=0)
```

在我们的数据集中，用户ID、商品ID及商品品牌是非常特殊的三个离散型特征。在一般的数据中，ID这种带有一定唯一性的特征，都可以采取直接删除或无视的处理方法，但在我们现在特殊的预测场景下，订单可能因为涉及到异常用户、异常商品甚至异常品牌因此被判做“异常”，所以我们需要保留用户ID、商品ID、商品品牌这三个特征，还需要对这三个特征进行探索和处理。这三个类别在业务上看似关系不大，但在数据处理上却可以当做一类数据，他们两个共同点：

- **可能出现一个ID/品牌只对应一个样本的情况**<br>
    在一个商品类别/一个收获城市下，最少也有几十上百次交易，因此交易中的异常率可以被认为是大量实验后的可信结果。<br>
    但一个商品或一个品牌可能在全年之中只有寥寥几笔交易（甚至一笔），对于用户来说，全年可能只进行一次交易。<br>
    这种情况下无论交易是异常还是正常，都无法被用来评估该商品/用户的风险。因此我们需要将样本分为两类：<br>
    > (1) 交易过少无法判断的类型<br>
    > (2) 交易量足够、可以衡量风险的类型<br>
    
    对交易过少的类型我们进行特殊标记，对交易足够的类型使用异常率。    

- **对比其他离散型特征如商品以及类别、城市等，这三个特征中的类别数量尤其地多**<br>
    当我们在分割训练集与测试集时，一般默认离散字段中的所有类别都会同时出现在训练集和测试集中。<br>
    例如城市、商品一级类别，train与test中应该都包含了所有的类别，这样我们才能使用相同的字典去对字段进行编码。<br>
    但当一个离散字段中的类别数量非常多时，我们就无法保证所有的类别会同时出现在训练集和测试集中了。<br>
    如此带来的问题是，**测试集中出现了训练集中从未见过的分类或数据，不能再使用同样的字典进行编码**，否则会留下空值。


```python
for i in ["商品一级类别","城市","下单用户ID","商品ID","品牌"]:
    cate = len(train[i].unique())
    print(i,cate)
```

    商品一级类别 17
    城市 362
    下单用户ID 58488
    商品ID 17252
    品牌 2507
    


```python
train.shape[0]
```




    91868




```python
test.shape[0]
```




    39414



从这两个角度来说，这三个特征的处理是比其他特征更难的。**我们先来分析异常率。**

- 用户ID

从业务上来说，用户订单的异常率分布应该不是正太的，而是低异常率的人非常非常多，高异常率的人占少数，异常率在中间的基本没有。在这种分布下，高异常率的用户就是异常用户，只要是异常用户的订单，一律都可以归为异常。


```python
#下单用户有多少人？
len(train["下单用户ID"].unique())
```




    58488




```python
#其中只下了一单的有多少人？
(train.groupby(["下单用户ID"])["异常"].count() == 1).sum()
```




    44137



可见，大部分人都只下了一单，这些只下了一单的人是无法分析异常率的。对这些人，我们给与-1的用户异常率，向算法表明这类人与其他类型不同。


```python
#提取出下单次数超过1次的用户，计算异常率
MultipleBuyRatio = train.groupby(["下单用户ID"])["异常"].mean()[train.groupby(["下单用户ID"])["异常"].count() != 1].sort_values()
```


```python
#查看分布，50%以上的用户从未有过异常订单
```


```python
MultipleBuyRatio.describe([0.6,0.7,0.8,0.9,0.99])
```




    count    14351.000000
    mean         0.258921
    std          0.347363
    min          0.000000
    50%          0.000000
    60%          0.250000
    70%          0.500000
    80%          0.500000
    90%          1.000000
    99%          1.000000
    max          1.000000
    Name: 异常, dtype: float64



- 商品ID

首先观察交易量。一笔交易中可能售出多个相同商品，因此商品的交易量不能但从交易次数来判断。在这里我们依赖于另一个特征：**商品销售数量**来帮助我们。


```python
train.groupby(["商品ID"])["商品销售数量"].sum().describe()
```




    count    17252.000000
    mean         6.321528
    std         37.765090
    min          1.000000
    25%          1.000000
    50%          1.000000
    75%          3.000000
    max       2606.000000
    Name: 商品销售数量, dtype: float64



商品销售量均值才6.32，因此我们可以规定，销售数量小10个的商品，都是交易过少无法判断其异常风险的商品。对交易量大于10的商品，我们计算异常率：


```python
ProductIDRatio = train.groupby(["商品ID"])["异常"].mean()[train.groupby(["商品ID"])["商品销售数量"].sum() >=10]
```


```python
ProductIDRatio.describe() #大部分商品的异常率都低于30%，符合业务逻辑
```




    count    1748.000000
    mean        0.229465
    std         0.208118
    min         0.000000
    25%         0.083333
    50%         0.176471
    75%         0.324169
    max         1.000000
    Name: 异常, dtype: float64



- 品牌

与商品ID一样，我们也依赖于商品销售数量来帮助我们衡量品牌交易量。


```python
train.groupby(["品牌"])["商品销售数量"].sum().describe()
```




    count    2507.000000
    mean       43.501795
    std       197.462143
    min         1.000000
    25%         2.000000
    50%         5.000000
    75%        18.000000
    max      3904.000000
    Name: 商品销售数量, dtype: float64



均值有43，说明大部分品牌在一年当中的销售量还是比较大的。我们可以规定，销售数量小10个的品牌，都是交易过少无法判断其异常风险的商品。对交易量大于10的品牌，我们计算异常率：


```python
BrandIDRatio = train.groupby(["品牌"])["异常"].mean()[train.groupby(["品牌"])["商品销售数量"].sum() >=10]
```


```python
BrandIDRatio.describe() #大部分商品的异常率都低于30%，符合业务逻辑
```




    count    882.000000
    mean       0.246267
    std        0.167831
    min        0.000000
    25%        0.133333
    50%        0.217391
    75%        0.333333
    max        1.000000
    Name: 异常, dtype: float64



我们可以**将用户异常率、商品异常率、品牌异常率作为聚合特征，放入我们的特征矩阵**。对训练集来说很简单，交易量不足的部分标注为-1，交易量足够的部分标注为异常率。对测试集来说，我们则需要检查该测试样本的ID是否出现在训练集中，如果出现，则使用训练集中的标注，如果不出现，则标记为-1。


```python
#首先创造匹配特征类别的字典
```


```python
df = pd.DataFrame(index=train["下单用户ID"].unique())
df["用户异常率"] = -1
```


```python
df.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>用户异常率</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>dakehu_zy</th>
      <td>-1</td>
    </tr>
    <tr>
      <th>nonscorpio</th>
      <td>-1</td>
    </tr>
    <tr>
      <th>qq-edf69d7</th>
      <td>-1</td>
    </tr>
    <tr>
      <th>benson2570</th>
      <td>-1</td>
    </tr>
    <tr>
      <th>qq-3be293b</th>
      <td>-1</td>
    </tr>
  </tbody>
</table>
</div>




```python
df.shape
```




    (58488, 1)




```python
df.loc[MultipleBuyRatio.index,"用户异常率"] = MultipleBuyRatio
```


```python
dict(df["用户异常率"])
```




    {'dakehu_zy': 0.13333333333333333,
     'nonscorpio': 0.3333333333333333,
     'qq-edf69d7': 0.0,
     'benson2570': -1.0,
     'qq-3be293b': -1.0,
     'saabnan': 0.25,
     'tmall-4497': 0.0,
     'gailiju_cx': -1.0,
     'dsjalfdsaj': 0.0,
     '499091968_': 0.0,
     'qq-5dc6b31': 1.0,
     'xdlkliukai': -1.0,
     'fsdaggfdsg': -1.0,
     'cwergdsg': -1.0,
     'twodaya': -1.0,
     'tmall-3604': -1.0,
     'tmall-7432': -1.0,
     '415103410_': -1.0,
     'chwan1': -1.0,
     'yymmxxyy': 1.0,
     'lws0898': -1.0,
     '1533857591': 0.0,
     'you123you1': 0.6666666666666666,
     'lidongli01': 0.6,
     'ernino_dil': 1.0,
     'tmall-1097': -1.0,
     'wjxjx': 0.0,
     '1304654666': 0.0,
     '1354918398': 0.07692307692307693,
     'tengguangy': 1.0,
     'qq-03df0f8': 0.0,
     'sandyliang': 0.5,
     'kongbu01': 1.0,
     'kongbu02': 1.0,
     'kongbu03': 1.0,
     'dogbaby': 1.0,
     'wodeaibaob': 0.5,
     'lhx001': 0.8888888888888888,
     'zybxgzzy': 1.0,
     'regae1': -1.0,
     'dajiaogege': 0.6153846153846154,
     'somnus1991': 1.0,
     'gomecone': 0.5,
     'zzluoxiang': 1.0,
     '1370184871': 0.25,
     'kongbu00': 1.0,
     '1861385258': 0.6666666666666666,
     'rpk1391168': 0.3076923076923077,
     '1576850346': 1.0,
     'gzx122283': 0.0,
     'dadibeige5': 0.0,
     'netease-87': 0.045454545454545456,
     'alipay-208': 0.22398131326239293,
     'icefire198': 0.0,
     'hwzyd': 0.0,
     'lipeipei44': 0.0,
     'orange_xxx': 0.0,
     'wl14416159': 0.6666666666666666,
     '461048713_': 0.5,
     'qq-9a5f50c': -1.0,
     '1895175676': -1.0,
     '1595032827': -1.0,
     'jswinsh': 0.0,
     'fengkuangx': 0.0,
     'meili002': 0.6,
     'liuwenhui9': 0.0,
     '1345867294': -1.0,
     'xihuan1': 0.0,
     '421436536h': 0.0,
     'cccvrvv': 0.0,
     'puchicken': 0.6666666666666666,
     'qq-846f7c9': 0.0,
     'q3331763': 0.0,
     'feng551807': 0.0,
     'qq-31ce314': 0.0,
     '1867718638': 0.0,
     'xyxxy72081': 0.0,
     '328175692_': 0.3333333333333333,
     'newchina@c': 0.0,
     'sina-11309': 0.0,
     'qq-679b885': -1.0,
     'yangqun051': -1.0,
     'viavian952': 0.0,
     'feifoo': 0.0,
     'xrhu07': -1.0,
     'enaheng': -1.0,
     'hhhhxm88': -1.0,
     'qq-dddc17c': -1.0,
     'qq-c9ee9da': 1.0,
     'liujia0716': 0.9090909090909091,
     'qq-6b5e6a9': 0.6,
     'linglong77': -1.0,
     'feitian110': -1.0,
     'qq-b2a8744': 0.5,
     'wen7810': 0.0,
     'zxing1230': -1.0,
     'qhdplink': -1.0,
     't139224758': -1.0,
     'qq-2664eed': -1.0,
     'gm34530541': -1.0,
     'xwhzyj-001': -1.0,
     'xiaoyu1987': 0.0,
     'yueyue_912': 0.0,
     'qq-f13ecaf': 0.0,
     'qq-849dcee': 0.3333333333333333,
     'gm_wyvei': 0.5,
     'j150531445': -1.0,
     'goldeneyes': 0.16666666666666666,
     'fetyse': -1.0,
     'zhangyz197': 0.0,
     'qq-7c11606': 0.0,
     'aplipay-20': 0.2113127001067236,
     'qq-0c6e29a': 0.2,
     'cskkxlj@co': 0.0,
     'qq-55c7129': 0.0,
     'cgzx_cyf': -1.0,
     'lxy1392033': 0.0,
     'zjw366': 0.6666666666666666,
     '1352733218': -1.0,
     'smwei': 0.0,
     'cnzjwszz': 0.0,
     'a70672284': -1.0,
     'qq-bfd01d9': 0.0,
     'qq-aab2a17': 0.0,
     'qq-de8e5e9': 0.0,
     '1530480378': 0.0,
     'qq-456f9b3': -1.0,
     'sdliyang19': 1.0,
     'qq-d026eac': 0.75,
     'qq-3ad0586': 0.5,
     'djx8866': 0.3333333333333333,
     'lwd-49': 0.0,
     'angel77088': 0.0,
     'wang_leee': 0.0,
     'tmall-1668': 0.0,
     '1356168922': -1.0,
     '1390223480': -1.0,
     'yunlong082': 0.0,
     'ciyaxxx': -1.0,
     'zhangy1121': -1.0,
     'qq-411e17e': -1.0,
     'qq-728c7a3': 0.0,
     'qq-234a72a': 0.0,
     '1557108366': -1.0,
     'qq-c718374': 0.5,
     'fyg198463': -1.0,
     'zhangdongj': 0.0,
     'qq-45a73db': -1.0,
     'liumingchu': 0.0,
     'jinguan200': 0.0,
     'qq-d655560': 0.0,
     'jiaoyou11': 0.0,
     'znlihuiyin': -1.0,
     'gome_dzywb': 0.0,
     'cscty001': 0.6666666666666666,
     'jjzxlinfen': 0.0,
     '1391033212': 0.0,
     'qq-a909658': -1.0,
     'weij1206': 0.0,
     '1898845979': 0.5,
     'qq-ce5e382': 0.5,
     'qq-e458f19': 0.2,
     '1052579057': -1.0,
     'zperfectj': 0.5,
     'sun3f000': -1.0,
     'dhjt0000': 0.2,
     'justy4u': 0.6666666666666666,
     'reaem_753': 0.6666666666666666,
     '1822328265': 0.16666666666666666,
     'qq-e950ed4': -1.0,
     'didi168168': -1.0,
     'ccstar001': 1.0,
     'lazy11': 1.0,
     'xzrxlz123': -1.0,
     'shuijing20': 0.7647058823529411,
     's0603341': 0.5,
     'loveee003': 0.6,
     'qq-77cf110': 0.3333333333333333,
     'wlm1314521': -1.0,
     'yzbkkk': 0.5,
     'itolkhtdmm': 0.02702702702702703,
     'xingruidef': 1.0,
     '68879357_n': -1.0,
     '1864595584': -1.0,
     'maojia3520': 0.4,
     'qq-5e2f0a1': -1.0,
     'qihoo-3059': -1.0,
     'hongkong77': -1.0,
     'rklhp_184': -1.0,
     'zhuwenying': -1.0,
     'huawert': -1.0,
     'eli1111': 0.0,
     '001187yyy': -1.0,
     'lly971045': -1.0,
     '1330513246': 0.0,
     'wjssg123': 0.0,
     'ggdggdgg': -1.0,
     'ericbryan': 0.5714285714285714,
     'qq-8f83e3c': -1.0,
     'mfdhc': 0.0,
     '954173655_': -1.0,
     'jation33': -1.0,
     'qq-80e594b': -1.0,
     'renren-244': 0.0,
     'du_juan618': -1.0,
     'kevin_jgs': -1.0,
     'gome2101': 0.16666666666666666,
     'zhaojun378': -1.0,
     'songlh': -1.0,
     'lzjosn': 0.25,
     '1815421760': -1.0,
     '8163zhuhui': -1.0,
     '1817085715': 0.0,
     'luchsheng': 0.0,
     'zhangxi668': 0.0,
     'tmall-3587': -1.0,
     'roywhite': 0.0,
     'qq-23a0f0b': -1.0,
     '2897234058': 0.0,
     'yuxiang945': 0.0,
     'wangjuan26': 0.0,
     'yeshujin': 0.25,
     'jing1681_s': -1.0,
     '1198331339': -1.0,
     '1371592485': -1.0,
     '857394579_': 0.5,
     'only_by_se': 0.0,
     'gumingbo3': 0.0,
     'cpa5076_ee': 0.0,
     'zhuangyi00': 1.0,
     'qq-8ec53fa': 1.0,
     'qq-5645bc5': -1.0,
     'ganggege1': 0.75,
     'julietse20': -1.0,
     'qq-aa7667f': 0.0,
     'qiuwz94': -1.0,
     'wangyao197': 0.0,
     'huguan1087': 0.0,
     '1392948899': -1.0,
     'linpanpan2': 0.25,
     'wangchunli': 0.0,
     'qq-b209d3c': 0.0,
     'mingkai071': 0.0,
     'chenlu1992': 1.0,
     'foreverkid': -1.0,
     'zhangyannu': 0.6666666666666666,
     'qq-875beab': 0.5,
     'qq-a4c38db': -1.0,
     'trtits': 0.625,
     'djhzyhdqx': 0.1,
     'shaorenze': 0.5714285714285714,
     'yinziyu198': 0.8888888888888888,
     'likajihua_': 1.0,
     'lvenlee': 0.0,
     'qq-7cfa619': 0.0,
     'lingerone': 0.0,
     'qq-d4e32fa': 0.0,
     'heweijie': 0.0,
     'hjsr1108': 0.0,
     '8218233gm': -1.0,
     'qq-2580755': 0.0,
     'qq-b4f360f': 0.0,
     'afish1984': 0.0,
     'lysqq1220': 0.0,
     'jerve007': 0.0,
     'sarielyui': 0.0,
     'shanghg': 0.0,
     'lvcdhc': 0.0,
     'sampson668': 0.0,
     'fuqin559': 0.0,
     'hjzczy': 0.0,
     'xiaonan012': 0.0,
     'axwx521': -1.0,
     '1782297716': -1.0,
     'theodore16': 0.0,
     'liulaosan8': 0.0,
     'qq-2092728': 0.0,
     'chenjihua@': 0.0,
     'szwgsd': -1.0,
     'mazhaozhao': 0.0,
     '1391175273': 0.0,
     'xiahuilin9': 0.0,
     '1820135400': 0.0,
     'dingliping': 0.0,
     'huohonglia': 0.0,
     'jiangzizho': 0.4,
     'yanmingqi9': 0.0,
     'yangwenge9': 0.0,
     '1368331971': 0.0,
     '1381037128': 0.0,
     '49135_jb': -1.0,
     'bbgouwu1_x': 0.3333333333333333,
     'xingfuaxin': 0.0,
     'mazl_001': -1.0,
     '1150287095': 0.0,
     'srksrk': 0.0,
     'asdqwe1901': 0.0,
     'humaomao10': 0.0,
     'xueyiren98': 0.0,
     'qq-1c3bbe6': -1.0,
     'hedeyun': 0.0,
     'gomegyurta': 0.0,
     '1861155042': 0.16666666666666666,
     'renaihong2': 0.0,
     'renaihong5': 0.3333333333333333,
     'winniepooh': 0.0,
     'renaihong3': 0.25,
     'skylinet': 0.0,
     'qq-0deb524': 0.0,
     'hxl_hm_wnx': 0.0,
     '1861259766': 0.0,
     'waterbeast': 0.0,
     'henrymyf': 0.0,
     'delee1': 0.0,
     'caltex': 0.0,
     'lshx23': 0.0,
     '81531171_e': 0.0,
     'qq-3446a48': 0.0,
     'luminghood': 0.5714285714285714,
     '1339090077': 0.16666666666666666,
     'h186880260': -1.0,
     'yylxy2009': -1.0,
     'yang2311': -1.0,
     'tb0525': -1.0,
     '1357386337': -1.0,
     'qq-b6562c2': 0.0,
     'linhu0308': -1.0,
     '982663802_': -1.0,
     'zhjc503': -1.0,
     'y_haier': -1.0,
     'jiguanlin1': 0.0,
     'qq-e707680': -1.0,
     'qq-7131973': 0.0,
     'hclm12': 0.2,
     'qq-d712994': 0.0,
     'czl022': 0.0,
     '56655556_a': -1.0,
     'qiluolianx': 0.0,
     'zyl9845': -1.0,
     'wangyixuan': 0.0,
     'hfue7r748': 0.0,
     'robertspig': 0.0,
     '724485771_': 0.5,
     '297277817_': 0.0,
     'tmall-4346': 0.0,
     'jd5678': 0.0,
     'hqm-001396': 0.0,
     'yang198209': -1.0,
     'tf_xiaobai': 0.0,
     'yczm111': -1.0,
     'isdnboy': 0.0,
     'qq-eb0f51d': 0.0,
     'qq-431acf1': 0.0,
     'jasonjiang': 0.0,
     'wangkeling': -1.0,
     'yayamama': -1.0,
     '受灾心理': 0.5,
     'yanzfcu': 0.5555555555555556,
     'duoduo_200': 0.3333333333333333,
     'xuedong805': -1.0,
     'qq-01262e5': -1.0,
     'bftet_737': 0.5,
     'fung012549': -1.0,
     'gusulpy': 0.5,
     'qq-fa365fc': 1.0,
     'hefei229': 0.3333333333333333,
     'sgzzdjb': 0.56,
     'fafa966': 0.5,
     'tsj822': 0.5,
     'yangzhaohu': -1.0,
     'hgz12348': 0.5,
     'qq-0f74a80': 1.0,
     'xicimm': 1.0,
     'gm80706995': 0.8,
     'chaolee371': 0.3333333333333333,
     'zhongmin19': 0.5,
     'wqgggxk775': -1.0,
     'pei6025100': -1.0,
     'zhuying999': 0.0,
     'hsyj8138': -1.0,
     'run4101241': 0.0,
     'paopao2013': -1.0,
     'xueqingden': -1.0,
     '001181yyy': -1.0,
     'chongbin78': 0.0,
     'xcct2002': -1.0,
     'zihowe': -1.0,
     'yu13816384': -1.0,
     'ontxj_331': 0.0,
     'adjsywas': -1.0,
     'netease-88': 0.3,
     'xiwoo78': 0.0,
     'fjq5206': 0.0,
     'masfv_234': -1.0,
     'happiercxy': 0.3333333333333333,
     '1518834916': 0.0,
     'nkkfq_722': 0.0,
     '290726516_': 0.0,
     '1881976197': 0.0,
     'blueinspur': 0.0,
     'lxsspc': 0.0,
     'ztz999': 0.0,
     'wangruieps': -1.0,
     'eccygw': 0.0,
     'cglyl135': 0.0,
     'fan_fei205': 0.0,
     'cynicalmk': -1.0,
     'netease-61': 0.2857142857142857,
     '1358053945': -1.0,
     'changh74': 0.0,
     'xuedong_80': -1.0,
     'wafy890320': -1.0,
     'qq-6216112': -1.0,
     'qtjglj1': 0.0,
     '656999zhj': -1.0,
     'kangjianne': 0.0,
     '1359294598': -1.0,
     '宝石草1': -1.0,
     'sysiigc': 0.125,
     '1389831280': 0.0,
     'gdxhemsl': -1.0,
     'qq-fb107d5': 0.0,
     'lzhenye_wd': 0.0,
     'qq-e228e24': -1.0,
     '1381766038': 0.0,
     'yxm1128_hq': -1.0,
     'hgz12347': -1.0,
     '287555117_': 0.0,
     'xdd897_arm': 0.0,
     'weka775': 0.0,
     'daxidi': 0.5,
     'aswxxx': -1.0,
     '1823258098': 0.2222222222222222,
     'y58585888_': -1.0,
     'wul1998': 0.0,
     'liuming112': -1.0,
     '469518322_': 0.3333333333333333,
     'qq-90881ad': 0.0,
     'thedawn': -1.0,
     'leonying1': 0.0,
     '7yangzhou7': -1.0,
     '1863968705': 0.2,
     'heidernljb': 0.0,
     'qq-834f041': 0.0,
     'dengmengxi': 0.0,
     'nierxiang1': 0.0,
     'faleng': 0.3333333333333333,
     '1350209652': -1.0,
     'qq-0827552': 0.0,
     'lcsq666666': 0.0,
     'mnbvc5555': -1.0,
     'gome_mtwfy': 0.0,
     'hermen_d': -1.0,
     '180279999_': -1.0,
     '1305727519': 0.0,
     'lsj2008bj': 0.7777777777777778,
     'asxt22': 1.0,
     'w2210635': -1.0,
     '1382057165': 1.0,
     'maggicesky': 1.0,
     'hawarkju': 1.0,
     'qq-3a603dd': -1.0,
     'qq-df2fc4f': -1.0,
     'qq-600098f': 0.5,
     'fangjn2012': 0.5,
     'javatiger': 0.6,
     'caohanxue': 0.5,
     'hezesong86': -1.0,
     'dmwd2012': -1.0,
     'everwy84': 1.0,
     'qq84650370': -1.0,
     'tyty1023': 1.0,
     'yileijipin': -1.0,
     'miaoshanqu': -1.0,
     'shengheibe': -1.0,
     'tanjijia': -1.0,
     'zangfantan': -1.0,
     'ydh12354': 1.0,
     '1392857212': 1.0,
     'q56307210': -1.0,
     'haiyu85000': 1.0,
     'wdgsbb': -1.0,
     '1504009565': 0.5,
     '1360112148': 0.5555555555555556,
     '1899602567': 1.0,
     '1862259233': 1.0,
     'lizhichen1': -1.0,
     'wzp7153': 0.6428571428571429,
     '020sky': 0.8333333333333334,
     'yyituoship': 1.0,
     'qq-e007d93': 0.7142857142857143,
     'lh13464709': 0.4,
     'ningyang02': 0.3333333333333333,
     'kou_san': 0.5,
     'gome_hmsfn': 0.8333333333333334,
     'johnsher': -1.0,
     'syunsy': 0.0,
     '1390955355': 0.5,
     'zhwbgm-201': 0.0,
     'qq-9d7e205': -1.0,
     'loirre': 0.0,
     'onesir': -1.0,
     'lpfufu': 0.0,
     'laohuanniu': 0.14285714285714285,
     'g159233350': -1.0,
     'yh592800': 0.0,
     'qq-cc77138': -1.0,
     'xujinbang1': -1.0,
     'luoyuanqiu': 0.0,
     'zhaoyp3126': 0.0,
     'saracs': -1.0,
     'jinxi1022': -1.0,
     'siqusihao': -1.0,
     'yuanwenpin': -1.0,
     'yspandysp_': 0.0,
     '1375275610': -1.0,
     '52dsa_tva': -1.0,
     '1373316629': 0.0,
     'liujin999': 0.0,
     'xingru2982': -1.0,
     'shaoguoqia': -1.0,
     'qq-ed0eaf5': -1.0,
     'kenrong@co': -1.0,
     'studoraemo': 0.0,
     'qq-fee466a': -1.0,
     'westsh': 0.0,
     '1801731373': -1.0,
     'tiny777_kb': 0.0,
     '1395070267': 0.5,
     'qq-ef29a1a': 0.0,
     'btrees': 0.0,
     'mcg0705': 0.0,
     'liaokai01@': 0.0,
     'guitarso': -1.0,
     'tmall-9230': 0.0,
     'tmall-1096': -1.0,
     'q152709266': 0.5,
     '001185yyy': -1.0,
     'cjp472': -1.0,
     'zggz11': -1.0,
     '001186yyy': -1.0,
     'hushsky': 0.0,
     'carolmingp': 0.0,
     'qyz001893': -1.0,
     'daiyanqion': -1.0,
     'abc_027': -1.0,
     'mgwhy884': -1.0,
     'gome_nttcb': 0.0,
     'ch1390187': 0.0,
     'xueying950': -1.0,
     'sailto2008': -1.0,
     'pkuchina': 0.0,
     '1385884225': 0.0,
     '1583535849': 0.0,
     'autumns_am': -1.0,
     'qq-bad9b6b': 0.0,
     'heweiruo97': 0.0,
     '1343410805': -1.0,
     '1501339385': -1.0,
     'netease-62': 0.0,
     'suyibei6': 0.0,
     'fiona_fzy1': 0.0,
     '839014_xm': -1.0,
     '578759005_': -1.0,
     '578759007_': 0.0,
     'duhuisi13': -1.0,
     'yaosihui25': 0.0,
     'duxiyi2699': 0.0,
     'xueefu54': 0.0,
     'mabofu0329': 0.0,
     '89595_rra': -1.0,
     'mnlsdwx': 0.0,
     'mahongchun': -1.0,
     'yulibo9517': 0.0,
     'cuiyanyan2': 0.0,
     'daijina1': 0.0,
     'a186407875': -1.0,
     'kenzhong': -1.0,
     '1598907664': -1.0,
     'lijyie': -1.0,
     'yiyun1123': 0.0,
     'rha1230': -1.0,
     'f8528q': 0.0,
     'wyphandy': -1.0,
     'aqnzr_697': -1.0,
     'qq-ed9a9d7': -1.0,
     '1390137878': -1.0,
     'hczsun': 0.0,
     'cccksccc': 0.5,
     'qq-2a7837c': -1.0,
     'qq-ef1b78a': 0.0,
     'qq-b313e62': 0.0,
     'szj1136': -1.0,
     'wangtao884': 0.0,
     'darrenhua': 0.0,
     'qq-a8ad6f3': 0.14285714285714285,
     'kunyedong': 0.0,
     'paoqi1101x': -1.0,
     'wanhede51': -1.0,
     'cifang': -1.0,
     'rangwenkou': 0.0,
     '282529376_': -1.0,
     'twowj_y': -1.0,
     'qwerty9203': -1.0,
     'tmall-1830': -1.0,
     'tmall-1912': -1.0,
     '1389968980': -1.0,
     'yxl1387617': -1.0,
     'qq-a5caa71': -1.0,
     'duxiang962': 0.4444444444444444,
     'wendy200_t': 0.0,
     '1335929252': 0.2857142857142857,
     'raymondjam': -1.0,
     'xbdxs2008': 0.0,
     'wx7049351': 0.1111111111111111,
     'qq-4b5c8b1': -1.0,
     '1073268780': -1.0,
     'qq-1c8e3ce': 0.0,
     '1866499308': -1.0,
     'yst523300': 0.0,
     'chaokeaiqi': 0.0,
     'woshinana_': -1.0,
     'renbai77': 0.6666666666666666,
     '1512285893': 0.0,
     'w738253': 0.0,
     '184293268_': -1.0,
     '746221121_': -1.0,
     'liaosb': 0.0,
     'qq-dc2b78b': 0.0,
     '1341606313': 0.0,
     'ccnulp_gas': 0.0,
     'xiongyujun': 0.5555555555555556,
     'gome7zn1vx': -1.0,
     '1895899166': 0.0,
     'jsm830': 0.14285714285714285,
     'qq-2a927a1': 0.0,
     '1805914108': -1.0,
     'sunjunqian': -1.0,
     'weiwie9910': -1.0,
     'rdfgood': 0.0,
     '1381403358': 0.0,
     'victor_197': 0.0,
     'rdfzhillar': 0.0,
     '陈国珍': -1.0,
     'pp10394470': 0.5,
     'qq-76ee7a5': -1.0,
     'lishicun': -1.0,
     'lglhljl': 1.0,
     'hongting21': 1.0,
     'peaceshare': 1.0,
     'guoxuefu': -1.0,
     'tianxiaya6': -1.0,
     'mossrose': 1.0,
     'hungshuiji': 0.3333333333333333,
     'qq-f1d3081': 0.9230769230769231,
     'wangtrue': 0.6666666666666666,
     '1342297814': 1.0,
     'cbhsij': 1.0,
     'ywk5959815': 0.5,
     'golg898y': -1.0,
     'qq49983621': 0.5,
     'gyouye80': -1.0,
     'lvrunze': -1.0,
     '1527319029': 1.0,
     'yinlinhai1': 0.3333333333333333,
     'D2-4194953': -1.0,
     'D2-2856059': -1.0,
     'D2-1454488': 0.5,
     'D2-1258440': 0.5,
     'wp37104307': 0.6666666666666666,
     '446788795_': 1.0,
     '1866431171': -1.0,
     'wen510': -1.0,
     'zhou_guome': 0.5,
     'qzl188343_': 0.25,
     'zhenhao520': 1.0,
     'qq-ca1e10c': -1.0,
     'aaron74@co': 0.21739130434782608,
     'sushanghon': -1.0,
     'hiahou': -1.0,
     'j023@coo8': 0.0,
     'wanda_v': 0.0,
     'glx0241012': 0.5,
     'lv7894': -1.0,
     'qq-6fb5427': 0.0,
     'pupuluck19': -1.0,
     'kimi35095': -1.0,
     'fleetsky': -1.0,
     'hendrygto': -1.0,
     'kevin12321': 0.0,
     'huanga79': 0.0,
     'jieyin1625': 0.0,
     'xuxiakeyou': 0.0,
     'xbfb0303': 0.0,
     'lr91829': -1.0,
     'masiyu888': 0.0,
     'pxc6': -1.0,
     'hebjingmao': -1.0,
     '1395507513': 0.0,
     'zhsssri': -1.0,
     '顺顺鑫鑫6': -1.0,
     '1552429878': 0.0,
     'sun4905271': -1.0,
     'tj15822729': 0.0,
     'ssfishyu': -1.0,
     'dmm_nb': 0.0,
     'ch8211': -1.0,
     'kevinqin20': 0.0,
     'czw699wh': -1.0,
     'xinhua8812': -1.0,
     'liujingfen': 0.0,
     'mapyaoq': -1.0,
     'lichao7572': -1.0,
     'sj_siwon': 0.0,
     'gqt822': 0.5,
     'qq-33b64c2': 0.0,
     '关山村': -1.0,
     'fsgm2012': 0.0,
     'ln821211': 0.0,
     'maweifeng8': 0.0,
     'yorkchease': -1.0,
     'qq-52aa13e': -1.0,
     'qq-568fb38': -1.0,
     'yany72': -1.0,
     '1357568296': 0.0,
     '1860120438': 0.0,
     '1900825@51': 0.0,
     'xx173xx': 0.3333333333333333,
     '1371181630': 0.0,
     '740319637_': -1.0,
     'lgx360': -1.0,
     'lhj2971682': -1.0,
     '1363250184': 0.0,
     'jjgkdd': 0.0,
     'pupu123@co': 0.0,
     '7925265@51': 0.0,
     'v_vivian@c': 0.5,
     'sweet19889': 0.0,
     '1891858978': -1.0,
     'suesis': -1.0,
     '370149618_': -1.0,
     'su33@coo8': -1.0,
     'ceokrain': -1.0,
     'qq-0ef205f': -1.0,
     'jackja': 0.0,
     'windzpl': -1.0,
     'panfeng082': -1.0,
     'yyy001175': 0.0,
     'a41056349': 0.25,
     'fuxiangfei': 0.0,
     'matt206': -1.0,
     '29875574_r': 0.0,
     'happyhuang': 0.0,
     'yyy001177': 0.0,
     'zym52528': 0.0,
     'qq-e8bb42e': -1.0,
     'jd1974': -1.0,
     'gg0528': 0.0,
     'qq-5b99fd3': 0.3333333333333333,
     'qq-77500d2': 0.0,
     '1353920636': -1.0,
     'wuxikun': 0.0,
     '171996574_': -1.0,
     'exunzz': 0.0,
     'tmall-9099': 0.0,
     'tmall-8038': -1.0,
     'tmall-1807': 0.0,
     'kaxyfgd': 0.0,
     'hemming200': 0.0,
     'znkjgl': 0.0,
     '1865327054': 0.0,
     '1337185858': 0.0,
     'cfyfree': 0.0,
     'fjpt553055': 0.0,
     'flynn8': -1.0,
     'gome_shdpt': 0.0,
     '1313549200': -1.0,
     'luxiaoqing': 0.0,
     'candysheva': 0.0,
     '白云粮油': -1.0,
     '1350137929': -1.0,
     'arena2011': 0.0,
     'wanggang11': 0.0,
     'yao1362512': -1.0,
     'nl270423': 0.0,
     'guoaigu592': -1.0,
     'yuyvbei640': 0.0,
     'susixue378': 0.0,
     'yuyuesi60': 0.0,
     'chengli268': -1.0,
     'sulian517': 0.0,
     'linjiebin2': 0.0,
     'qq13682590': -1.0,
     'baidagua1': 0.5,
     'sunwuye943': 0.0,
     '1334501678': -1.0,
     'shanhuchon': 0.3333333333333333,
     'xiangqing0': 0.0,
     'czap2013': 0.0,
     'jy_6020026': 0.0,
     'smswhy': 0.0,
     'jianglinxi': -1.0,
     'maibote': 0.0,
     'cqwz6zg32b': -1.0,
     'manlianfei': -1.0,
     'ken2003_b': -1.0,
     'minbenzj': 0.0,
     'lhf3512700': 0.0,
     'shangcaihu': -1.0,
     'ceresfirm': -1.0,
     'loseforeve': -1.0,
     'h502965011': 0.0,
     'qq-97f8f26': 0.5,
     'zhywjh': 0.0,
     'kinux2013': 0.0,
     'qq-c1b3c78': -1.0,
     'admiral316': -1.0,
     'xyu701024': 0.0,
     'gome_dyzyu': 0.2,
     'heyiyan2': 0.0,
     'qiuqinan95': -1.0,
     'lailiyi084': 0.0,
     'qq-657fb45': 0.0,
     'lovingbird': 0.0,
     '1335292669': 0.0,
     'hqm-057100': 0.3333333333333333,
     'zam1911797': -1.0,
     'wangchuanj': 0.0,
     'qq-b6579a8': 0.0,
     'qq-8681297': 0.0,
     '1340340645': 0.0,
     'baiweipiji': -1.0,
     '394549011_': -1.0,
     'tmall-6038': 0.0,
     'tmall-6670': -1.0,
     'tmall-6269': -1.0,
     'D2-1282394': -1.0,
     'D2-1567531': -1.0,
     'D2-2897879': -1.0,
     'D2-3131213': -1.0,
     'D2-3485255': -1.0,
     'D2-2321748': -1.0,
     'yongzedich': -1.0,
     '1363869796': 0.0,
     'gaoaoao198': -1.0,
     'D2-1540888': -1.0,
     'D2-2933379': -1.0,
     'D2-8534643': -1.0,
     'D2-1244603': -1.0,
     'D2-3317493': -1.0,
     'qq65298351': -1.0,
     'ztguoqian': -1.0,
     'a134745384': 0.125,
     '353908610_': 0.0,
     'zgq830920': 0.0,
     '1590514388': 0.0,
     'winnerliy': 0.0,
     'lilindi541': 0.0,
     '1869654447': 0.0,
     'panbaoge': 0.0,
     'gomed4ddgk': -1.0,
     'xuyinbing1': 0.0,
     '78290211_c': -1.0,
     'fudanjie': 0.0,
     'zhanghuiqi': -1.0,
     '290578181_': -1.0,
     'aichezu200': 0.0,
     'lynn9999': -1.0,
     'jeanbe': 0.0,
     'qq-ec43bc6': -1.0,
     'gwh1792356': 0.2,
     'hdm1953082': 0.2222222222222222,
     '1350129140': 0.0,
     'sqzyzxh_m': -1.0,
     'chanel-7': 0.4,
     '898058897_': 0.0,
     'ab81149728': 0.0,
     '1163062743': -1.0,
     'cyllgy': 0.0,
     'zhangyanyu': 0.0,
     'wl790517': 0.0,
     'qq-3a908eb': 0.0,
     'lidongs': 0.0,
     'danazhu_ct': 0.0,
     'xiaoxiao81': 0.0,
     'qq-afb3f9d': 0.0,
     '83851909ab': 0.0,
     'guoruig': 0.25,
     'erener6336': 0.0,
     'nicky929': 0.0,
     '1564111060': -1.0,
     'zlvoice@co': 0.7333333333333333,
     'gsls840503': -1.0,
     'qq-f183e7a': -1.0,
     'ruobing888': -1.0,
     'qq-5084139': 0.0,
     '522046712_': 0.0,
     'mllj18_szf': 0.0,
     '45707': 0.1,
     'xiaojiang1': 0.0,
     'baley2005': 0.0,
     'langzillh': 0.0,
     'shanshuo20': 0.2,
     '1375216865': 0.0,
     'eizo033_gn': -1.0,
     'hmily38468': -1.0,
     'zuihou016_': 0.0,
     '1501854780': -1.0,
     'zhjxxs_kmh': -1.0,
     'qq-66b9b50': 0.0,
     'likun7876': 0.8333333333333334,
     'baochen87': 1.0,
     'qq-7cabc15': -1.0,
     'loveyougoo': 1.0,
     'yongnide': 0.5,
     'getao1976': 0.6666666666666666,
     'qq-e11af4b': 0.5,
     'fibown': 0.3333333333333333,
     'longyu51': -1.0,
     'proshan': -1.0,
     'lxjgmg': 1.0,
     'gome_wilmt': -1.0,
     '1865326028': 1.0,
     'hugo8868': 0.3333333333333333,
     'sunh_z': 1.0,
     'sohusina': -1.0,
     '700212cr': 0.5,
     'lin956129': -1.0,
     'chnbbc_zz': 0.5,
     'ztj009': 0.4,
     'a186062688': 0.5,
     'ebuhui': 1.0,
     'jixingxiao': -1.0,
     '478178018_': -1.0,
     'D2-2492230': -1.0,
     'kx402yxm': 1.0,
     'youke_zhao': -1.0,
     'yuzhitang': 1.0,
     'qq-de725ef': 0.5,
     'lyh2970201': -1.0,
     'yaoxiedu': -1.0,
     'yxm1371728': 0.5,
     'lkforppe32': -1.0,
     'chenchendn': 0.5,
     'glyan1984': 1.0,
     'gianniben': 0.5,
     'klyzzhenyu': -1.0,
     'replacerub': 0.4,
     'gomeczfhtc': 0.5,
     'rengreat': 1.0,
     '990239600_': 1.0,
     'zhouxueqin': 0.6666666666666666,
     'wallat': 0.3333333333333333,
     'appa01': 1.0,
     'qq-8a82e94': 0.5,
     'qwdssd': 0.3333333333333333,
     'qq-7c3d5c1': 0.5,
     '1353291552': 1.0,
     '1383132286': 0.6666666666666666,
     'wanghaibin': 0.6153846153846154,
     'dyhqiq': 0.5,
     'qq-62e95e8': 0.5,
     'me8888@coo': -1.0,
     'sincerity': 1.0,
     'sina-27795': 0.7450980392156863,
     'gome_dsvee': 1.0,
     'hsidoid': 0.5,
     'gushsj': 0.3333333333333333,
     'wdwduhu': 0.75,
     'dhuwwds': 0.5,
     'qq-a3e4e96': -1.0,
     'qq-e6e673e': -1.0,
     '280297786_': 0.75,
     'lenka00': 0.5,
     'D2-8170919': -1.0,
     'liaobingyu': 1.0,
     'qq-7044e7e': -1.0,
     '244319298_': 1.0,
     'njdfyh': -1.0,
     'chentest': 1.0,
     'rong3x': 0.6666666666666666,
     'liqili78': 0.3333333333333333,
     'zongyoulin': 0.6,
     '919386986_': 1.0,
     'totl': 1.0,
     'whsy17_d': 0.75,
     'quzhaoz_c': -1.0,
     '997623867_': -1.0,
     '1590250959': -1.0,
     '992842898_': -1.0,
     'lz1993': 0.3333333333333333,
     'wuxiaoqi90': 0.6666666666666666,
     'xiongli817': 0.15789473684210525,
     'qq-704ed9b': 0.5555555555555556,
     'zp20229': 0.6,
     'zhujun953': 0.95,
     'tf_cac_byz': 0.4,
     'qq-ffeb04d': 0.5,
     'shuaiandsh': 0.5,
     '1863061193': 1.0,
     ...}




```python
#将字典映射到新特征上
```


```python
train["用户异常率"] = train["下单用户ID"].map(dict(df["用户异常率"]))
```


```python
train["用户异常率"].head()
```




    0    0.133333
    1    0.333333
    2    0.000000
    3   -1.000000
    4    0.133333
    Name: 用户异常率, dtype: float64




```python
#对测试集，先检查是否有训练集中出现过的用户
```


```python
dic = {}
for i in test["下单用户ID"]:
    if i in MultipleBuyRatio.index:
        dic[i] = MultipleBuyRatio[i]
    else:
        dic[i] = -1
```


```python
test["用户异常率"] = test["下单用户ID"].map(dic)
```


```python
train.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>...</th>
      <th>城市</th>
      <th>下单分钟</th>
      <th>下单小时</th>
      <th>支付方式异常率</th>
      <th>省份</th>
      <th>省份异常率</th>
      <th>商品一级类别异常率</th>
      <th>商品所属渠道异常率</th>
      <th>订单渠道异常率</th>
      <th>用户异常率</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4283851335</td>
      <td>5</td>
      <td>1</td>
      <td>8002042497</td>
      <td>三星</td>
      <td>766000.0</td>
      <td>200</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>5</td>
      <td>0</td>
      <td>14</td>
      <td>0.275173</td>
      <td>0</td>
      <td>0.206912</td>
      <td>0.261565</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.133333</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>4281111595</td>
      <td>2</td>
      <td>1</td>
      <td>8002199518</td>
      <td>纬度空间</td>
      <td>100.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>131</td>
      <td>1</td>
      <td>10</td>
      <td>0.275173</td>
      <td>11</td>
      <td>0.222260</td>
      <td>0.262840</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.333333</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4106833871</td>
      <td>3</td>
      <td>1</td>
      <td>8002212182</td>
      <td>品道天元</td>
      <td>8800.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>220</td>
      <td>1</td>
      <td>16</td>
      <td>0.275173</td>
      <td>11</td>
      <td>0.222260</td>
      <td>0.235079</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4253622967</td>
      <td>10</td>
      <td>1</td>
      <td>8001748897</td>
      <td>清华同方</td>
      <td>880.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>115</td>
      <td>0</td>
      <td>21</td>
      <td>0.275173</td>
      <td>14</td>
      <td>0.212617</td>
      <td>0.215029</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4276159555</td>
      <td>3</td>
      <td>0</td>
      <td>1000341307</td>
      <td>乐扣乐扣</td>
      <td>4900.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>289</td>
      <td>1</td>
      <td>16</td>
      <td>0.275173</td>
      <td>28</td>
      <td>0.236769</td>
      <td>0.235079</td>
      <td>0.178732</td>
      <td>0.167849</td>
      <td>0.133333</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 21 columns</p>
</div>




```python
test.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>...</th>
      <th>城市</th>
      <th>下单分钟</th>
      <th>下单小时</th>
      <th>支付方式异常率</th>
      <th>省份</th>
      <th>省份异常率</th>
      <th>商品一级类别异常率</th>
      <th>商品所属渠道异常率</th>
      <th>订单渠道异常率</th>
      <th>用户异常率</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4276537082</td>
      <td>11</td>
      <td>1</td>
      <td>8001992420</td>
      <td>樱花</td>
      <td>19900.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>204.0</td>
      <td>0</td>
      <td>14</td>
      <td>0.275173</td>
      <td>23</td>
      <td>0.215807</td>
      <td>0.201848</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0</td>
      <td>3977175284</td>
      <td>5</td>
      <td>1</td>
      <td>8002237611</td>
      <td>伊斯贝</td>
      <td>990.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>101.0</td>
      <td>0</td>
      <td>23</td>
      <td>0.275173</td>
      <td>23</td>
      <td>0.215807</td>
      <td>0.261565</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4245023523</td>
      <td>2</td>
      <td>1</td>
      <td>8002199518</td>
      <td>纬度空间</td>
      <td>100.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>131.0</td>
      <td>1</td>
      <td>10</td>
      <td>0.275173</td>
      <td>11</td>
      <td>0.222260</td>
      <td>0.262840</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.333333</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4284515355</td>
      <td>9</td>
      <td>1</td>
      <td>8001873245</td>
      <td>佳星</td>
      <td>21450.0</td>
      <td>50</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>131.0</td>
      <td>1</td>
      <td>15</td>
      <td>0.275173</td>
      <td>11</td>
      <td>0.222260</td>
      <td>0.193856</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4284735147</td>
      <td>3</td>
      <td>1</td>
      <td>8002202146</td>
      <td>奕辰</td>
      <td>1950.0</td>
      <td>50</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>95.0</td>
      <td>0</td>
      <td>17</td>
      <td>0.275173</td>
      <td>6</td>
      <td>0.215111</td>
      <td>0.235079</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 21 columns</p>
</div>



现在，将上述流程打包成函数：


```python
def GroupByFeature2(column,train,test,newcolumn,ratio):
    
    #创造字典
    df = pd.DataFrame(index=train[column].unique())
    df[newcolumn] = -1
    df.loc[ratio.index,newcolumn] = ratio
    
    #映射到训练集
    train[newcolumn] = train[column].map(dict(df[newcolumn]))
    
    #检查测试集中的样本是否出现在训练集中
    dic = {}
    for i in test[column]:
        if i in ratio.index:
            dic[i] = ratio[i]
        else:
            dic[i] = -1
            
    #映射到测试集
    test[newcolumn] = test[column].map(dic)
    
    return train,test
```


```python
train,test = GroupByFeature2("商品ID",train,test,"商品异常率",ProductIDRatio)
train,test = GroupByFeature2("品牌",train,test,"品牌异常率",BrandIDRatio)
```


```python
train.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>...</th>
      <th>下单小时</th>
      <th>支付方式异常率</th>
      <th>省份</th>
      <th>省份异常率</th>
      <th>商品一级类别异常率</th>
      <th>商品所属渠道异常率</th>
      <th>订单渠道异常率</th>
      <th>用户异常率</th>
      <th>商品异常率</th>
      <th>品牌异常率</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4283851335</td>
      <td>5</td>
      <td>1</td>
      <td>8002042497</td>
      <td>三星</td>
      <td>766000.0</td>
      <td>200</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>14</td>
      <td>0.275173</td>
      <td>0</td>
      <td>0.206912</td>
      <td>0.261565</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.133333</td>
      <td>1.000000</td>
      <td>0.340804</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>4281111595</td>
      <td>2</td>
      <td>1</td>
      <td>8002199518</td>
      <td>纬度空间</td>
      <td>100.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>10</td>
      <td>0.275173</td>
      <td>11</td>
      <td>0.222260</td>
      <td>0.262840</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.333333</td>
      <td>0.333333</td>
      <td>0.250000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4106833871</td>
      <td>3</td>
      <td>1</td>
      <td>8002212182</td>
      <td>品道天元</td>
      <td>8800.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>16</td>
      <td>0.275173</td>
      <td>11</td>
      <td>0.222260</td>
      <td>0.235079</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.000000</td>
      <td>0.238462</td>
      <td>0.286842</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4253622967</td>
      <td>10</td>
      <td>1</td>
      <td>8001748897</td>
      <td>清华同方</td>
      <td>880.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>21</td>
      <td>0.275173</td>
      <td>14</td>
      <td>0.212617</td>
      <td>0.215029</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
      <td>0.296296</td>
      <td>0.298387</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4276159555</td>
      <td>3</td>
      <td>0</td>
      <td>1000341307</td>
      <td>乐扣乐扣</td>
      <td>4900.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>16</td>
      <td>0.275173</td>
      <td>28</td>
      <td>0.236769</td>
      <td>0.235079</td>
      <td>0.178732</td>
      <td>0.167849</td>
      <td>0.133333</td>
      <td>0.119565</td>
      <td>0.179739</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 23 columns</p>
</div>



- **特征编码**

依据与创造新特征时一致的思路，在进行特征编码时，我们也需要对测试集和训练集分开处理。我们需要判断测试集中出现的类型是否曾出现在训练集中。如果出现在训练集中，则按训练集中的编号进行编码，如果没有出现在训练集中，则跟随训练集编码后继续编码。这个流程可以用如下代码简单呈现：


```python
#假设现在有两个series，a与b，他们之间的内容有交集，但并不完全相同
train_ = pd.Series(["a","b","d"]).sort_values()
test_ = pd.Series(["a","c","f","d","e"])
```


```python
train_ #训练集中的类别不一定会出现在测试集中
```




    0    a
    1    b
    2    d
    dtype: object




```python
test_ #测试集中的类别也不一定曾出现在训练集中
```




    0    a
    1    c
    2    f
    3    d
    4    e
    dtype: object




```python
test_new = test_.copy() #根据测试集生成新特征
```


```python
dic = {"a":0,"b":1,"d":2} #根据训练集的规则形成字典
```


```python
test_new = test_.map(dic) #用训练集的规则形成的字典去映射新特征
```


```python
test_new #不难发现，训练集中没有出现的类别，映射到测试集上之后呈现出了空值
```




    0    0.0
    1    NaN
    2    NaN
    3    2.0
    4    NaN
    dtype: float64




```python
test_[test_new.isnull()].unique() #使用为空的索引，提取出b中有、但a中没有的类别
```




    array(['c', 'f', 'e'], dtype=object)




```python
#按照新类别，对应老类别序号+1的方式，在原始的字典后新增键值对
for i in test_[test_new.isnull()].unique():
    dic[i] = len(dic)
```


```python
#完成覆盖b中所有类型的字典，现在再用这个字典去映射b的值，就不会有空值了
dic
```




    {'a': 0, 'b': 1, 'd': 2, 'c': 3, 'f': 4, 'e': 5}



将上述过程写成函数：


```python
def ComplexEncode(column,train,test):
    "本函数用于转化分钟"
    
    dic = {}
    feature = train.loc[:,column]
    unique_ = np.sort(feature.unique())
    for code, category in enumerate(unique_):
        dic[category] = code
        
    #如果需要，重建用于覆盖的特征
    train[column] = train[column].map(dic)
    
    #转化测试集
    nullcheck = test[column].map(dic)
    while nullcheck.isnull().sum() > 0:
        print("测试集中出现训练集中未出现的类别")
        newcategory = test.loc[nullcheck.isnull(),column].unique()
        for i in newcategory:
            dic[i] = len(dic)
        nullcheck = test[column].map(dic)
    test[column] = nullcheck
    
    return train,test
```


```python
for column in ["下单用户ID","商品ID","品牌"]:
    train,test = ComplexEncode(column,train,test)
```

    测试集中出现训练集中未出现的类别
    测试集中出现训练集中未出现的类别
    测试集中出现训练集中未出现的类别
    


```python
train.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>...</th>
      <th>下单小时</th>
      <th>支付方式异常率</th>
      <th>省份</th>
      <th>省份异常率</th>
      <th>商品一级类别异常率</th>
      <th>商品所属渠道异常率</th>
      <th>订单渠道异常率</th>
      <th>用户异常率</th>
      <th>商品异常率</th>
      <th>品牌异常率</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4283851335</td>
      <td>5</td>
      <td>1</td>
      <td>13080</td>
      <td>199</td>
      <td>766000.0</td>
      <td>200</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>14</td>
      <td>0.275173</td>
      <td>0</td>
      <td>0.206912</td>
      <td>0.261565</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.133333</td>
      <td>1.000000</td>
      <td>0.340804</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>4281111595</td>
      <td>2</td>
      <td>1</td>
      <td>15075</td>
      <td>1856</td>
      <td>100.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>10</td>
      <td>0.275173</td>
      <td>11</td>
      <td>0.222260</td>
      <td>0.262840</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.333333</td>
      <td>0.333333</td>
      <td>0.250000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4106833871</td>
      <td>3</td>
      <td>1</td>
      <td>15212</td>
      <td>676</td>
      <td>8800.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>16</td>
      <td>0.275173</td>
      <td>11</td>
      <td>0.222260</td>
      <td>0.235079</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.000000</td>
      <td>0.238462</td>
      <td>0.286842</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4253622967</td>
      <td>10</td>
      <td>1</td>
      <td>11454</td>
      <td>1568</td>
      <td>880.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>21</td>
      <td>0.275173</td>
      <td>14</td>
      <td>0.212617</td>
      <td>0.215029</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
      <td>0.296296</td>
      <td>0.298387</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4276159555</td>
      <td>3</td>
      <td>0</td>
      <td>4800</td>
      <td>262</td>
      <td>4900.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>16</td>
      <td>0.275173</td>
      <td>28</td>
      <td>0.236769</td>
      <td>0.235079</td>
      <td>0.178732</td>
      <td>0.167849</td>
      <td>0.133333</td>
      <td>0.119565</td>
      <td>0.179739</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 23 columns</p>
</div>




```python
test.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>...</th>
      <th>下单小时</th>
      <th>支付方式异常率</th>
      <th>省份</th>
      <th>省份异常率</th>
      <th>商品一级类别异常率</th>
      <th>商品所属渠道异常率</th>
      <th>订单渠道异常率</th>
      <th>用户异常率</th>
      <th>商品异常率</th>
      <th>品牌异常率</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4276537082</td>
      <td>11</td>
      <td>1</td>
      <td>12689</td>
      <td>1406</td>
      <td>19900.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>14</td>
      <td>0.275173</td>
      <td>23</td>
      <td>0.215807</td>
      <td>0.201848</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
      <td>0.000000</td>
      <td>0.083333</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0</td>
      <td>3977175284</td>
      <td>5</td>
      <td>1</td>
      <td>15601</td>
      <td>339</td>
      <td>990.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>23</td>
      <td>0.275173</td>
      <td>23</td>
      <td>0.215807</td>
      <td>0.261565</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
      <td>0.153846</td>
      <td>0.372263</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4245023523</td>
      <td>2</td>
      <td>1</td>
      <td>15075</td>
      <td>1856</td>
      <td>100.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>10</td>
      <td>0.275173</td>
      <td>11</td>
      <td>0.222260</td>
      <td>0.262840</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.333333</td>
      <td>0.333333</td>
      <td>0.250000</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4284515355</td>
      <td>9</td>
      <td>1</td>
      <td>17252</td>
      <td>393</td>
      <td>21450.0</td>
      <td>50</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>15</td>
      <td>0.275173</td>
      <td>11</td>
      <td>0.222260</td>
      <td>0.193856</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
      <td>-1.000000</td>
      <td>0.162162</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4284735147</td>
      <td>3</td>
      <td>1</td>
      <td>15111</td>
      <td>797</td>
      <td>1950.0</td>
      <td>50</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>17</td>
      <td>0.275173</td>
      <td>6</td>
      <td>0.215111</td>
      <td>0.235079</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
      <td>0.248485</td>
      <td>0.240741</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 23 columns</p>
</div>



确认测试集中没有空值：


```python
test["下单用户ID"].isnull().sum()
```




    0




```python
test["商品ID"].isnull().sum()
```




    0




```python
test["品牌"].isnull().sum()
```




    0



- 保存训练集与测试集


```python
train.to_csv(r'data\train.csv')
test.to_csv(r'data\test.csv')
```

   

#### 8.**订单金额与销售数量**


```python
#train = pd.read_csv(r'data\train.csv',index_col=0)
#test = pd.read_csv(r'data\test.csv',index_col=0)
```

在B2C/PC2或者C2C电商环境中，大部分交易的对象都是个人用户，因此如果订单的金额过于巨大、或一次性售出的数量过于巨大，那订单存在异常的可能性就很高。在我们的标签中，或许高金额订单、高售卖量订单都也属于异常交易。我们可以比较异常交易与普通交易的订单金额分布，来判断高金额订单是否更容易被认为是异常。


```python
#粗略查看异常交易与正常交易的交易均值，异常订单表现出比正常订单更高的平均金额
train.groupby(["异常"])["订单金额"].mean()
```




    异常
    0    606.823929
    1    902.707100
    Name: 订单金额, dtype: float64




```python
ab = train.loc[train["异常"] ==1,"订单金额"]
normal = train.loc[train["异常"] !=1,"订单金额"]
```


```python
ab.describe()
```




    count     19915.000000
    mean        902.707100
    std        5790.468611
    min           0.500000
    25%          49.000000
    50%         118.000000
    75%         688.000000
    max      766000.000000
    Name: 订单金额, dtype: float64




```python
normal.describe()
```




    count     71953.000000
    mean        606.823929
    std        2160.500859
    min           0.500000
    25%          21.900000
    50%          89.900000
    75%         338.000000
    max      383000.000000
    Name: 订单金额, dtype: float64



异常交易的订单金额均值高、方差也高，从整体来说都表现出比普通交易更昂贵的属性。我们可以绘制分布图来仔细查看一下：


```python
import seaborn as sns
```


```python
plt.figure(figsize=(10, 8), dpi=80)
sns.kdeplot(normal,
            shade=True,
            color="#01a2d9",
            label="普通交易",
            alpha=.5)
sns.kdeplot(ab,
            shade=True,
            color="#dc2624",
            label="异常交易",
            alpha=.9)

#风格与装饰
sns.set(style="whitegrid",font="simhei", font_scale=1.1)
plt.title("异常交易vs普通交易 订单金额分布图",fontsize=18)
#plt.yticks([])
plt.ylim((0,0.0000002))
plt.show()
```


    
![png](output_268_0.png)
    


异常交易在订单金额上的分布有很长的长尾，而普通交易却在38w左右的某个点上形成了小高峰。不难发现**订单金额大于40w的交易全部是异常交易**。在38w之前，异常交易与普通交易的金额看不出显著的区别。我们可以对订单金额进行分箱，并将每个箱内异常交易的比例进行对比。如果各箱之间差异巨大，则我们可以根据分箱后的结果创造新特征。


```python
from sklearn.preprocessing import KBinsDiscretizer as KBD
```


```python
enc = KBD(n_bins=10,encode="ordinal",strategy = 'kmeans')
```


```python
enc = enc.fit(pd.DataFrame(train["订单金额"]))
```

    C:\Python\lib\site-packages\sklearn\cluster\k_means_.py:969: ConvergenceWarning: Number of distinct clusters (9) found smaller than n_clusters (10). Possibly due to duplicate points in X.
      return_n_iter=True)
    C:\Python\lib\site-packages\sklearn\preprocessing\_discretization.py:193: UserWarning: Bins whose width are too small (i.e., <= 1e-8) in feature 0 are removed. Consider decreasing the number of bins.
      'decreasing the number of bins.' % jj)
    


```python
train["金额分箱"] = enc.transform(pd.DataFrame(train["订单金额"]))
```


```python
train.groupby(["金额分箱"])["订单金额"].min()
```




    金额分箱
    0.0         0.5
    1.0       632.0
    2.0      1955.0
    3.0      3761.0
    4.0      8498.0
    5.0     71980.0
    6.0    155999.0
    7.0    383000.0
    8.0    766000.0
    Name: 订单金额, dtype: float64




```python
train.groupby(["金额分箱"])["订单金额"].max()
```




    金额分箱
    0.0       630.0
    1.0      1950.0
    2.0      3748.0
    3.0      8459.0
    4.0     45490.0
    5.0     99840.0
    6.0    155999.0
    7.0    383000.0
    8.0    766000.0
    Name: 订单金额, dtype: float64




```python
df = pd.DataFrame(index=train.groupby(["金额分箱"])["订单金额"].max().index)

df["下界"] = train.groupby(["金额分箱"])["订单金额"].min()
df["上界"] = train.groupby(["金额分箱"])["订单金额"].max()
```


```python
df #从第5个箱子开始，上下界不再是连载一起的了，6、7、8个箱子中都只有唯一的数值
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>下界</th>
      <th>上界</th>
    </tr>
    <tr>
      <th>金额分箱</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0.0</th>
      <td>0.5</td>
      <td>630.0</td>
    </tr>
    <tr>
      <th>1.0</th>
      <td>632.0</td>
      <td>1950.0</td>
    </tr>
    <tr>
      <th>2.0</th>
      <td>1955.0</td>
      <td>3748.0</td>
    </tr>
    <tr>
      <th>3.0</th>
      <td>3761.0</td>
      <td>8459.0</td>
    </tr>
    <tr>
      <th>4.0</th>
      <td>8498.0</td>
      <td>45490.0</td>
    </tr>
    <tr>
      <th>5.0</th>
      <td>71980.0</td>
      <td>99840.0</td>
    </tr>
    <tr>
      <th>6.0</th>
      <td>155999.0</td>
      <td>155999.0</td>
    </tr>
    <tr>
      <th>7.0</th>
      <td>383000.0</td>
      <td>383000.0</td>
    </tr>
    <tr>
      <th>8.0</th>
      <td>766000.0</td>
      <td>766000.0</td>
    </tr>
  </tbody>
</table>
</div>




```python
train.groupby(["金额分箱"])["订单金额"].mean()
```




    金额分箱
    0.0       108.853125
    1.0      1161.080964
    2.0      2758.935962
    3.0      4770.865372
    4.0     12188.401247
    5.0     85476.666667
    6.0    155999.000000
    7.0    383000.000000
    8.0    766000.000000
    Name: 订单金额, dtype: float64



我们可以将该数值对应的分箱结果放置到训练集和测试集中去：


```python
train["金额分箱"] = enc.transform(pd.DataFrame(train["订单金额"]))
test["金额分箱"] = enc.transform(pd.DataFrame(test["订单金额"]))
```

同时，还可以将分箱聚合后的平均金额放到训练集和测试集中去：


```python
dic = dict(train.groupby(["金额分箱"])["订单金额"].mean())

train["分箱均值"] = train["金额分箱"].map(dic)
test["分箱均值"] = test["金额分箱"].map(dic)
```


```python
train.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>...</th>
      <th>省份</th>
      <th>省份异常率</th>
      <th>商品一级类别异常率</th>
      <th>商品所属渠道异常率</th>
      <th>订单渠道异常率</th>
      <th>用户异常率</th>
      <th>商品异常率</th>
      <th>品牌异常率</th>
      <th>金额分箱</th>
      <th>分箱均值</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4283851335</td>
      <td>5</td>
      <td>1</td>
      <td>13080</td>
      <td>199</td>
      <td>766000.0</td>
      <td>200</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>0</td>
      <td>0.206912</td>
      <td>0.261565</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.133333</td>
      <td>1.000000</td>
      <td>0.340804</td>
      <td>8.0</td>
      <td>766000.000000</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>4281111595</td>
      <td>2</td>
      <td>1</td>
      <td>15075</td>
      <td>1856</td>
      <td>100.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>11</td>
      <td>0.222260</td>
      <td>0.262840</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.333333</td>
      <td>0.333333</td>
      <td>0.250000</td>
      <td>0.0</td>
      <td>108.853125</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4106833871</td>
      <td>3</td>
      <td>1</td>
      <td>15212</td>
      <td>676</td>
      <td>8800.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>11</td>
      <td>0.222260</td>
      <td>0.235079</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.000000</td>
      <td>0.238462</td>
      <td>0.286842</td>
      <td>4.0</td>
      <td>12188.401247</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4253622967</td>
      <td>10</td>
      <td>1</td>
      <td>11454</td>
      <td>1568</td>
      <td>880.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>14</td>
      <td>0.212617</td>
      <td>0.215029</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
      <td>0.296296</td>
      <td>0.298387</td>
      <td>1.0</td>
      <td>1161.080964</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4276159555</td>
      <td>3</td>
      <td>0</td>
      <td>4800</td>
      <td>262</td>
      <td>4900.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>28</td>
      <td>0.236769</td>
      <td>0.235079</td>
      <td>0.178732</td>
      <td>0.167849</td>
      <td>0.133333</td>
      <td>0.119565</td>
      <td>0.179739</td>
      <td>3.0</td>
      <td>4770.865372</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 25 columns</p>
</div>




```python
test.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>...</th>
      <th>省份</th>
      <th>省份异常率</th>
      <th>商品一级类别异常率</th>
      <th>商品所属渠道异常率</th>
      <th>订单渠道异常率</th>
      <th>用户异常率</th>
      <th>商品异常率</th>
      <th>品牌异常率</th>
      <th>金额分箱</th>
      <th>分箱均值</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4276537082</td>
      <td>11</td>
      <td>1</td>
      <td>12689</td>
      <td>1406</td>
      <td>19900.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>23</td>
      <td>0.215807</td>
      <td>0.201848</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
      <td>0.000000</td>
      <td>0.083333</td>
      <td>4.0</td>
      <td>12188.401247</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0</td>
      <td>3977175284</td>
      <td>5</td>
      <td>1</td>
      <td>15601</td>
      <td>339</td>
      <td>990.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>23</td>
      <td>0.215807</td>
      <td>0.261565</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
      <td>0.153846</td>
      <td>0.372263</td>
      <td>1.0</td>
      <td>1161.080964</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4245023523</td>
      <td>2</td>
      <td>1</td>
      <td>15075</td>
      <td>1856</td>
      <td>100.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>11</td>
      <td>0.222260</td>
      <td>0.262840</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.333333</td>
      <td>0.333333</td>
      <td>0.250000</td>
      <td>0.0</td>
      <td>108.853125</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4284515355</td>
      <td>9</td>
      <td>1</td>
      <td>17252</td>
      <td>393</td>
      <td>21450.0</td>
      <td>50</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>11</td>
      <td>0.222260</td>
      <td>0.193856</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
      <td>-1.000000</td>
      <td>0.162162</td>
      <td>4.0</td>
      <td>12188.401247</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4284735147</td>
      <td>3</td>
      <td>1</td>
      <td>15111</td>
      <td>797</td>
      <td>1950.0</td>
      <td>50</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>6</td>
      <td>0.215111</td>
      <td>0.235079</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
      <td>0.248485</td>
      <td>0.240741</td>
      <td>1.0</td>
      <td>1161.080964</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 25 columns</p>
</div>



对商品销售数量，我们也可以做同样的操作：


```python
ab = train.loc[train["异常"] ==1,"商品销售数量"]
normal = train.loc[train["异常"] !=1,"商品销售数量"]
```


```python
plt.figure(figsize=(10, 8), dpi=80)
sns.kdeplot(normal,
            shade=True,
            color="#01a2d9",
            label="普通交易",
            alpha=.5)
sns.kdeplot(ab,
            shade=True,
            color="#dc2624",
            label="异常交易",
            alpha=.9)

#风格与装饰
sns.set(style="whitegrid",font="simhei", font_scale=1.1)
plt.title("异常交易vs普通交易 商品销售数量分布图",fontsize=18)
#plt.yticks([])
#plt.ylim((0,0.0000002))
plt.show()
```


    
![png](output_287_0.png)
    


从分布图来看，一笔交易中下单20个以上商品的多是异常交易，但20个商品以下的交易中，普通交易与异常交易的差异并不明显。从describe的结果来看也是如此，普通交易与异常交易中99%都是一次下单5个商品以下的订单。从这个角度来说，很可能“商品销售数量”这个特征对于模型的预测来说并无帮助。因此，我们对这个特征执行简单二值化操作——销售数量大于25的，是高风险交易，标注为1，反之则是低风险交易，标注为0。


```python
train["销量分箱"] = 0
test["销量分箱"] = 0
train.loc[train["商品销售数量"] > 25,"销量分箱"] = 1
test.loc[test["商品销售数量"] > 25,"销量分箱"] = 1
```


```python
train.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>...</th>
      <th>省份异常率</th>
      <th>商品一级类别异常率</th>
      <th>商品所属渠道异常率</th>
      <th>订单渠道异常率</th>
      <th>用户异常率</th>
      <th>商品异常率</th>
      <th>品牌异常率</th>
      <th>金额分箱</th>
      <th>分箱均值</th>
      <th>销量分箱</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4283851335</td>
      <td>5</td>
      <td>1</td>
      <td>13080</td>
      <td>199</td>
      <td>766000.0</td>
      <td>200</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>0.206912</td>
      <td>0.261565</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.133333</td>
      <td>1.000000</td>
      <td>0.340804</td>
      <td>8.0</td>
      <td>766000.000000</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>4281111595</td>
      <td>2</td>
      <td>1</td>
      <td>15075</td>
      <td>1856</td>
      <td>100.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>0.222260</td>
      <td>0.262840</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.333333</td>
      <td>0.333333</td>
      <td>0.250000</td>
      <td>0.0</td>
      <td>108.853125</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4106833871</td>
      <td>3</td>
      <td>1</td>
      <td>15212</td>
      <td>676</td>
      <td>8800.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>0.222260</td>
      <td>0.235079</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.000000</td>
      <td>0.238462</td>
      <td>0.286842</td>
      <td>4.0</td>
      <td>12188.401247</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4253622967</td>
      <td>10</td>
      <td>1</td>
      <td>11454</td>
      <td>1568</td>
      <td>880.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>0.212617</td>
      <td>0.215029</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
      <td>0.296296</td>
      <td>0.298387</td>
      <td>1.0</td>
      <td>1161.080964</td>
      <td>1</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4276159555</td>
      <td>3</td>
      <td>0</td>
      <td>4800</td>
      <td>262</td>
      <td>4900.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>0.236769</td>
      <td>0.235079</td>
      <td>0.178732</td>
      <td>0.167849</td>
      <td>0.133333</td>
      <td>0.119565</td>
      <td>0.179739</td>
      <td>3.0</td>
      <td>4770.865372</td>
      <td>1</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 26 columns</p>
</div>



- 将处理完毕的特征单独保存


```python
train.to_csv(r'data\train.csv')
test.to_csv(r'data\test.csv')
```

到这里，我们所需对数据做的特征工程与预处理就全部完成了。接下来让我们进入建模流程。

   

## 七、模型构筑：使用融合模型进行预测

### 1.导入数据，按特征工程后数据进行基础建模


```python
#!pip install xgboost
```

    Collecting xgboost
      Downloading xgboost-1.5.0-py3-none-win_amd64.whl (106.6 MB)
    Requirement already satisfied: scipy in c:\programdata\anaconda3\lib\site-packages (from xgboost) (1.5.2)
    Requirement already satisfied: numpy in c:\programdata\anaconda3\lib\site-packages (from xgboost) (1.19.2)
    Installing collected packages: xgboost
    Successfully installed xgboost-1.5.0
    


```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.ensemble import VotingClassifier
from sklearn.ensemble import GradientBoostingClassifier as GBC
from sklearn.ensemble import RandomForestClassifier as RFC
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.model_selection import cross_val_score
%matplotlib inline
plt.rcParams['font.sans-serif']=['Simhei']
plt.rcParams['axes.unicode_minus']=False
```


```python
train = pd.read_csv(r'data\train.csv',index_col=0)
test = pd.read_csv(r'data\test.csv',index_col=0)
```


```python
train.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>...</th>
      <th>省份异常率</th>
      <th>商品一级类别异常率</th>
      <th>商品所属渠道异常率</th>
      <th>订单渠道异常率</th>
      <th>用户异常率</th>
      <th>商品异常率</th>
      <th>品牌异常率</th>
      <th>金额分箱</th>
      <th>分箱均值</th>
      <th>销量分箱</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4283851335</td>
      <td>5</td>
      <td>1</td>
      <td>13080</td>
      <td>199</td>
      <td>766000.0</td>
      <td>200</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>0.206912</td>
      <td>0.261565</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.133333</td>
      <td>1.000000</td>
      <td>0.340804</td>
      <td>8.0</td>
      <td>766000.000000</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>4281111595</td>
      <td>2</td>
      <td>1</td>
      <td>15075</td>
      <td>1856</td>
      <td>100.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>0.222260</td>
      <td>0.262840</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.333333</td>
      <td>0.333333</td>
      <td>0.250000</td>
      <td>0.0</td>
      <td>108.853125</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4106833871</td>
      <td>3</td>
      <td>1</td>
      <td>15212</td>
      <td>676</td>
      <td>8800.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>0.222260</td>
      <td>0.235079</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.000000</td>
      <td>0.238462</td>
      <td>0.286842</td>
      <td>4.0</td>
      <td>12188.401247</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4253622967</td>
      <td>10</td>
      <td>1</td>
      <td>11454</td>
      <td>1568</td>
      <td>880.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>0.212617</td>
      <td>0.215029</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
      <td>0.296296</td>
      <td>0.298387</td>
      <td>1.0</td>
      <td>1161.080964</td>
      <td>1</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4276159555</td>
      <td>3</td>
      <td>0</td>
      <td>4800</td>
      <td>262</td>
      <td>4900.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>0.236769</td>
      <td>0.235079</td>
      <td>0.178732</td>
      <td>0.167849</td>
      <td>0.133333</td>
      <td>0.119565</td>
      <td>0.179739</td>
      <td>3.0</td>
      <td>4770.865372</td>
      <td>1</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 26 columns</p>
</div>




```python
test.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>异常</th>
      <th>订单ID</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>...</th>
      <th>省份异常率</th>
      <th>商品一级类别异常率</th>
      <th>商品所属渠道异常率</th>
      <th>订单渠道异常率</th>
      <th>用户异常率</th>
      <th>商品异常率</th>
      <th>品牌异常率</th>
      <th>金额分箱</th>
      <th>分箱均值</th>
      <th>销量分箱</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4276537082</td>
      <td>11</td>
      <td>1</td>
      <td>12689</td>
      <td>1406</td>
      <td>19900.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>0.215807</td>
      <td>0.201848</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
      <td>0.000000</td>
      <td>0.083333</td>
      <td>4.0</td>
      <td>12188.401247</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0</td>
      <td>3977175284</td>
      <td>5</td>
      <td>1</td>
      <td>15601</td>
      <td>339</td>
      <td>990.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>0.215807</td>
      <td>0.261565</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
      <td>0.153846</td>
      <td>0.372263</td>
      <td>1.0</td>
      <td>1161.080964</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>4245023523</td>
      <td>2</td>
      <td>1</td>
      <td>15075</td>
      <td>1856</td>
      <td>100.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>0.222260</td>
      <td>0.262840</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.333333</td>
      <td>0.333333</td>
      <td>0.250000</td>
      <td>0.0</td>
      <td>108.853125</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>4284515355</td>
      <td>9</td>
      <td>1</td>
      <td>17252</td>
      <td>393</td>
      <td>21450.0</td>
      <td>50</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>0.222260</td>
      <td>0.193856</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
      <td>-1.000000</td>
      <td>0.162162</td>
      <td>4.0</td>
      <td>12188.401247</td>
      <td>1</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>4284735147</td>
      <td>3</td>
      <td>1</td>
      <td>15111</td>
      <td>797</td>
      <td>1950.0</td>
      <td>50</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>0.215111</td>
      <td>0.235079</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
      <td>0.248485</td>
      <td>0.240741</td>
      <td>1.0</td>
      <td>1161.080964</td>
      <td>1</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 26 columns</p>
</div>




```python
Xtrain = train.iloc[:,1:]
Xtest = test.iloc[:,1:]
Ytrain = train.iloc[:,0]
Ytest = test.iloc[:,0]
```


```python
Xtrain.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>订单ID</th>
      <th>商品一级类别</th>
      <th>商品所属渠道</th>
      <th>商品ID</th>
      <th>品牌</th>
      <th>订单金额</th>
      <th>商品销售数量</th>
      <th>订单渠道</th>
      <th>支付方式</th>
      <th>下单用户ID</th>
      <th>...</th>
      <th>省份异常率</th>
      <th>商品一级类别异常率</th>
      <th>商品所属渠道异常率</th>
      <th>订单渠道异常率</th>
      <th>用户异常率</th>
      <th>商品异常率</th>
      <th>品牌异常率</th>
      <th>金额分箱</th>
      <th>分箱均值</th>
      <th>销量分箱</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>4283851335</td>
      <td>5</td>
      <td>1</td>
      <td>13080</td>
      <td>199</td>
      <td>766000.0</td>
      <td>200</td>
      <td>1</td>
      <td>0</td>
      <td>18575</td>
      <td>...</td>
      <td>0.206912</td>
      <td>0.261565</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.133333</td>
      <td>1.000000</td>
      <td>0.340804</td>
      <td>8.0</td>
      <td>766000.000000</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>4281111595</td>
      <td>2</td>
      <td>1</td>
      <td>15075</td>
      <td>1856</td>
      <td>100.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>34757</td>
      <td>...</td>
      <td>0.222260</td>
      <td>0.262840</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.333333</td>
      <td>0.333333</td>
      <td>0.250000</td>
      <td>0.0</td>
      <td>108.853125</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>4106833871</td>
      <td>3</td>
      <td>1</td>
      <td>15212</td>
      <td>676</td>
      <td>8800.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>42323</td>
      <td>...</td>
      <td>0.222260</td>
      <td>0.235079</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>0.000000</td>
      <td>0.238462</td>
      <td>0.286842</td>
      <td>4.0</td>
      <td>12188.401247</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4253622967</td>
      <td>10</td>
      <td>1</td>
      <td>11454</td>
      <td>1568</td>
      <td>880.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>15730</td>
      <td>...</td>
      <td>0.212617</td>
      <td>0.215029</td>
      <td>0.294727</td>
      <td>0.167849</td>
      <td>-1.000000</td>
      <td>0.296296</td>
      <td>0.298387</td>
      <td>1.0</td>
      <td>1161.080964</td>
      <td>1</td>
    </tr>
    <tr>
      <th>4</th>
      <td>4276159555</td>
      <td>3</td>
      <td>0</td>
      <td>4800</td>
      <td>262</td>
      <td>4900.0</td>
      <td>100</td>
      <td>1</td>
      <td>0</td>
      <td>18575</td>
      <td>...</td>
      <td>0.236769</td>
      <td>0.235079</td>
      <td>0.178732</td>
      <td>0.167849</td>
      <td>0.133333</td>
      <td>0.119565</td>
      <td>0.179739</td>
      <td>3.0</td>
      <td>4770.865372</td>
      <td>1</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 25 columns</p>
</div>




```python
dtrain = xgb.DMatrix(Xtrain,Ytrain)
dtest = xgb.DMatrix(Xtest,Ytest)
```


```python
#使用随机森林与GBDC分别进行预测观察结果
```


```python
rf = RFC(n_estimators=200,random_state=1412)
gbdc = GBC(n_estimators=200,random_state=1412)
```


```python
#依然使用和建立benchmark时一模一样的最简单的KFold交叉验证，随机数种子也保持一致
cv = KFold(n_splits=5,shuffle=True,random_state=1412)
```


```python
###====【TIME WARNING：2mins】====###
result_gbdc_cv = cross_val_score(gbdc,Xtrain,Ytrain,cv=cv)
```


```python
result_gbdc_cv.mean()
```




    0.8797078376902572




```python
result_gbdc_cv.var()
```




    1.0607271170855335e-06




```python
###====【TIME WARNING：2mins】====###
result_rf_cv = cross_val_score(rf,Xtrain,Ytrain,cv=cv)
```


```python
result_rf_cv.mean()
```




    0.8748857194702634




```python
result_rf_cv.var()
```




    7.327997109795032e-07




```python
#使用XGBoost观察结果
```


```python
param = {"objective":'binary:logistic'
         ,"eval_metric": "error"
         ,"seed":1412}
```


```python
xgbcv = xgb.cv(param, dtrain
                  , num_boost_round=200 #xgboost中的树
                  , nfold=5, seed=1412, shuffle=True)
```


```python
1 - xgbcv.loc[199,"test-error-mean"]
```




    0.8760722



可以看到，比起benchmark的平均准确率81.58.9%，方差7.58\*10^6，现在的模型无论是准确率均值还是方差都得到了极大的提升。现在我们再观察三个模型的AUC分数如何：


```python
#注意，每次训练完毕之后需要重新设置类，否则会在原来的基础上继续训练
rf = RFC(n_estimators=200,random_state=1412)
gbdc = GBC(n_estimators=200,random_state=1412)
cv = KFold(n_splits=5,shuffle=True,random_state=1412)
```


```python
###====【TIME WARNING：2mins】====###
result_gbdc_cv = cross_val_score(gbdc,Xtrain,Ytrain,cv=cv,scoring="roc_auc")
```


```python
result_gbdc_cv.mean()
```




    0.9351906588309248




```python
result_gbdc_cv.var()
```




    4.4084164039283587e-07




```python
###====【TIME WARNING：2mins】====###
result_rf_cv = cross_val_score(rf,Xtrain,Ytrain,cv=cv,scoring="roc_auc")
```


```python
result_rf_cv.mean()
```




    0.9281153764462665




```python
result_rf_cv.var()
```




    1.0437458130831298e-06




```python
param2 = {"objective":'binary:logistic'
         ,"eval_metric": "auc"
         ,"seed":1412}
```


```python
xgbcv = xgb.cv(param2, dtrain
                  , num_boost_round=200 #xgboost中的树
                  , nfold=5, seed=1412, shuffle=True)
```


```python
xgbcv.loc[199,"test-auc-mean"]
```




    0.933489




```python
xgbcv.loc[199,"test-auc-std"]**2
```




    2.722204000000003e-07



同样，benchmark的平均AUC为0.83，方差8.94\*10^6，现在三个模型的AUC分数也得到了大幅提升，方差也变小了8~10倍，可见特征工程是成功的。现在，基于我们目前的水平，我们可以在此基础上继续调参，来观察模型的结果。

   

### 2.依照AUC，使用学习曲线进行调参

- 样本不均衡

|算法|默认参数|特征工程|
|----|--------|-------|
|rf|0.82931|0.92811(<font color=green>**+**</font>)|
|gbc|-|0.93519(<font color=green>**+**</font>)|
|xgb|-|0.93348(<font color=green>**+**</font>)|

当我们使用集成模型进行建模时，我们必须知道调参的空间是比较有限的。**集成模型的默认参数都是基于经验精心设计的，当我们使用默认参数时，模型就已经达到了某种上限，因此调参在集成模型上基本是对结果进行“微调”，集成模型调参之后的表现不会与默认参数的表现差距太大**。因此，为了大幅度提升模型的效果，我们需要先考虑一些激进的方案。

对于一个不均衡的样本来说，处理样本不均衡问题往往能够大幅度提升模型auc和准确率。但现在的状况是，森林、GBDT和XGB的结果看起来高度相似，这暗示样本不均衡的处理可能对模型效果不佳。理由是因为，XGBoost的默认参数中默认会将正负样本比例修正为1:1，而随机森林和GBDT则不会做出这样的修正，在这种情况下，三个模型在AUC上的表现看起来高度相似，就说明样本不均衡对于现在的数据集来说可能不是问题。

然而无论如何，我们愿意去做出尝试。为了业务上能够有所解释，我们尽量避免使用smote方法，但遗憾的是，GBDT没有修复样本不均衡的参数，因此GBDT无法在这个点上进行调整，我们先来看看xgboost和随机森林的效果。


```python
(Ytrain==1).sum()/Ytrain.shape[0] #问题并不严重，但我们可以尝试一下
```




    0.2167784212130448



对随机森林来说，我们可以试着调用参数class_weight。在class_weight中输入{类别1:占比，类别2:占比}就可以设定训练中两个标签类别的比例，或者使用"balance"模式。默认参数中，class_weight是None，也就是完全不理会样本不均衡情况。

在"balanced"模式下，0的比例为样本量/(类别量\*标签中为0的样本量)，1的比例为样本量/(类别量\*标签中为1的样本量)。


```python
Xtrain.shape[0]/(2*np.bincount(Ytrain))
```




    array([0.63838895, 2.30650264])




```python
for weights in [{0:0.5,1:0.5},{0:0.5,1:1},"balanced",{0:0.5,1:2},{0:0.5,1:2.5}]:
    cv = KFold(n_splits=5,shuffle=True,random_state=1412)
    rf = RFC(n_estimators=200,random_state=1412,class_weight=weights)
    rfcv = cross_val_score(rf,Xtrain,Ytrain,cv=cv,scoring="roc_auc")
    
    print(weights)
    print("\t rf_mean:{:.5f}".format(rfcv.mean()))
    print("\t rf_var:{}".format(rfcv.var()))
```

    {0: 0.5, 1: 0.5}
    	 rf_mean:0.92812
    	 rf_var:1.0437458130831298e-06
    {0: 0.5, 1: 1}
    	 rf_mean:0.92872
    	 rf_var:1.4741945299761967e-06
    balanced
    	 rf_mean:0.92900
    	 rf_var:2.498855823693926e-06
    {0: 0.5, 1: 2}
    	 rf_mean:0.92916
    	 rf_var:2.3732478955892048e-06
    {0: 0.5, 1: 2.5}
    	 rf_mean:0.92907
    	 rf_var:1.9726678115192104e-06
    

可以看到，class_weight的调整只是对随机森林的结果造成了微弱的影响。随着少数类比例的增加，AUC分数先有一个上升，后有所下降，这说明auc最高的0.5:2大约就是最好的比例。我们暂定对随机森林的class_weight使用0.5:2，如果我们想，我们还可以针对这个比例进行更细致的调参。

来看XGBoost。对XGBoost来说，我们可以使用参数scale_pos_weight，在这个参数中我们需要输入多数类比少数类的比例（sum(negative instances) / sum(positive instances)）。默认的参数值是1，因此XGBoost默认就对不均衡样本做出了处理。我们可以先尝试0.5,0.3,0.1三种选项。


```python
for weights in [0.5,0.3,0.1]:
    num_round=200
    param = {"objective":'binary:logistic',"eval_metric": "auc","scale_pos_weight": weights}
    xgbcv = xgb.cv(param, dtrain, num_boost_round=num_round, nfold=5, seed=1412, shuffle=True)
    
    print(weights)
    print("\t xgb_mean:{:.5f}".format(xgbcv.loc[num_round-1,"test-auc-mean"]))
    print("\t xgb_std:{}".format((xgbcv.loc[num_round-1,"test-auc-std"])**2)) #同样不规定显示方式，就按科学计数法走
```

    0.5
    	 xgb_mean:0.93345
    	 xgb_std:8.521490400000204e-07
    0.3
    	 xgb_mean:0.93349
    	 xgb_std:8.543345600000227e-07
    0.1
    	 xgb_mean:0.93488
    	 xgb_std:6.968746400000362e-07
    

从结果来看，调整scale_pos_weight参数是有效的，随着正样本比例越来越大、负样本比例越来越小，模型的auc是上升的，我们可以尝试更激进的方案：


```python
for weights in [0.05,0.03,0.01]:
    num_round=200
    param = {"objective":'binary:logistic',"eval_metric": "auc","scale_pos_weight": weights}
    xgbcv = xgb.cv(param, dtrain, num_boost_round=num_round, nfold=5, seed=1412, shuffle=True)
    
    print(weights)
    print("\t xgb_mean:{:.5f}".format(xgbcv.loc[num_round-1,"test-auc-mean"]))
    print("\t xgb_std:{}".format((xgbcv.loc[num_round-1,"test-auc-std"])**2)) #同样不规定显示方式，就按科学计数法走
```

    0.05
    	 xgb_mean:0.93492
    	 xgb_std:4.60868960000022e-07
    0.03
    	 xgb_mean:0.93504
    	 xgb_std:8.760413600000242e-07
    0.01
    	 xgb_mean:0.93484
    	 xgb_std:9.781634399999853e-07
    

可以看到，均值最高的大约是0.03，也就是负样本：正样本比例为3:100时，xgboost的auc是最高的。我们还可以就0.03附近的值进行更精确的调参，但现在我们暂定scale_pos_weight的比例为0.03。现在模型参数如下：


```python
rf = RFC(n_estimators=200,random_state=1412,class_weight={0:0.5,1:2})
gbdc = GBC(n_estimators=200,random_state=1412)

param = {"objective":'binary:logistic',"eval_metric": "auc","scale_pos_weight": 0.03}
#xgbcv = xgb.cv(param, dtrain, num_boost_round=200, nfold=5, seed=1412, shuffle=True)
```

- 树的数量

|算法|benchmark|特征工程|样本均衡|
|----|--------|-------|----------------|
|rf|0.82931|0.92811(<font color=green>**+**</font>)|0.92916(<font color=green>**+**</font>)|
|gbc|-|0.93519(<font color=green>**+**</font>)|-|
|xgb|-|0.93348(<font color=green>**+**</font>)|0.93349(<font color=green>**+**</font>)|

如果class_weight不能够帮助我们大幅度提升模型的效果，那我们接下来能够依赖的就是**树的数量与学习率**了，树的数量往往可以提升模型的上限，而学习率是为数不多的、可能实现模型效果大幅度提升的参数之一。为此，我们可以在三个算法上尝试不同的树的数量，来观察模型的变化。

- 如果树的数量越多，模型效果越好，则说明模型还有提升的空间
- 如果树的数量变多，模型效果却没有明显提升，则说明模型已经达到了上限，我们或许可以以更少的数来达到和现在一样的效果


```python
#===【TIME WARNING：10mins】===#
for num_round in [25,50,100,200]:
    cv = KFold(n_splits=5,shuffle=True,random_state=1412)
    
    rf = RFC(n_estimators=num_round,random_state=1412,class_weight={0:0.5,1:2})
    gbdc = GBC(n_estimators=num_round,random_state=1412)
    param = {"objective":'binary:logistic',"eval_metric": "auc","scale_pos_weight": 0.03}
    
    rfcv = cross_val_score(rf,Xtrain,Ytrain,cv=cv,scoring="roc_auc")
    gbdcv = cross_val_score(gbdc,Xtrain,Ytrain,cv=cv,scoring="roc_auc")
    xgbcv = xgb.cv(param, dtrain, num_boost_round=num_round, nfold=5, seed=1412, shuffle=True)
    
    print(num_round)
    print("\t rf:{:.5f}".format(rfcv.mean()))
    print("\t gbd:{:.5f}".format(gbdcv.mean()))
    print("\t xgb:{:.5f}".format(xgbcv.loc[num_round-1,"test-auc-mean"]))
```

    25
    	 rf:0.92065
    	 gbd:0.92294
    	 xgb:0.93432
    50
    	 rf:0.92539
    	 gbd:0.92930
    	 xgb:0.93617
    100
    	 rf:0.92799
    	 gbd:0.93339
    	 xgb:0.93618
    200
    	 rf:0.92916
    	 gbd:0.93519
    	 xgb:0.93504
    

对xgboost来说，大约100棵树的状态是最理想的，而对随机森林和GBDT来说，随着树的数量增长，交叉验证中的auc分数还在增长。我们可以对xgboost进行50-150之间的精密调参，而对森林与gbdt继续增加树的数量。


```python
#===【TIME WARNING：3mins】===#
for num_round in range(50,150,5):
    param = {"objective":'binary:logistic',"eval_metric": "auc","scale_pos_weight": 0.03}
    xgbcv = xgb.cv(param, dtrain, num_boost_round=num_round, nfold=5, seed=1412, shuffle=True)
    test_auc = xgbcv.loc[num_round-1,"test-auc-mean"]
    print(num_round,"xgb:{:.5f}".format(test_auc))
```

    50 xgb:0.93617
    55 xgb:0.93635
    60 xgb:0.93637
    65 xgb:0.93636
    70 xgb:0.93644
    75 xgb:0.93628
    80 xgb:0.93624
    85 xgb:0.93620
    90 xgb:0.93619
    95 xgb:0.93616
    100 xgb:0.93618
    105 xgb:0.93606
    110 xgb:0.93597
    115 xgb:0.93594
    120 xgb:0.93590
    125 xgb:0.93586
    130 xgb:0.93583
    135 xgb:0.93577
    140 xgb:0.93574
    145 xgb:0.93570
    


```python
plt.figure(figsize=(15, 5), dpi=100)
plt.plot(xgbcv.index,xgbcv["test-auc-mean"],c="#dc2624",label="test")
plt.plot(xgbcv.index,xgbcv["test-auc-mean"]+xgbcv["test-auc-std"]*5,c="pink",linestyle="dotted")
plt.plot(xgbcv.index,xgbcv["test-auc-mean"]-xgbcv["test-auc-std"]*5,c="pink",linestyle="dotted")

#风格与装饰
sns.set(style="whitegrid",font="simhei", font_scale=1.1)
plt.title("异常交易vs普通交易 商品销售数量分布图",fontsize=18)
plt.legend()
plt.ylim((0.935,0.937))
plt.xlim((20,150))
plt.show()
```


    
![png](output_353_0.png)
    


可以发现，最高AUC出现在70棵树时，AUC达到了93.644。**对XGBoost，我们可以确定参数num_boost_round=70**。


```python
#===【TIME WARNING：15mins】===#
for num_round in [300,400,500,1000]:
    cv = KFold(n_splits=5,shuffle=True,random_state=1412)
    
    rf = RFC(n_estimators=num_round,random_state=1412,class_weight={0:0.5,1:2})
    gbdc = GBC(n_estimators=num_round,random_state=1412)
    
    rfcv = cross_val_score(rf,Xtrain,Ytrain,cv=cv,scoring="roc_auc")
    gbdcv = cross_val_score(gbdc,Xtrain,Ytrain,cv=cv,scoring="roc_auc")
    
    print(num_round)
    print("\t rf:{:.5f}".format(rfcv.mean()))
    print("\t gbd:{:.5f}".format(gbdcv.mean()))
```

    300
    	 rf:0.92941
    	 gbd:0.93596
    400
    	 rf:0.92950
    	 gbd:0.93636
    500
    	 rf:0.92956
    	 gbd:0.93651
    1000
    	 rf:0.92976
    	 gbd:0.93664
    

不难发现，森林与GBDT的结果随着树的数量上升、持续增长中，这说明模型还有潜力，如果我们有足够的算力支持足够多的树，那两个算法的AUC还可以上升。但在PC上运行时，1000棵树已经非常非常多了，再增加树的数量会增加太多运算时间和运算成本，因此我们可以考虑换一种思路来让模型更快地提升分数。

- 对于GBDT来说，我们可以调整学习率，让树迭代得更快，以此来尝试减少树的数量
- 对于森林来说，我们可以从对抗过拟合的角度来考虑，降低每棵树的复杂度，虽然树的数量很多，但是尽量加快建树的速度

**基于这样的结论，GBDT的树数量暂时还是定位200，森林的树数量暂定为1000**。

接下来我们来调整学习率。

- 学习率

|算法|benchmark|特征工程|样本均衡|树的数量|
|----|--------|-------|----------------|-------|
|rf|0.82931|0.92811(<font color=green>**+**</font>)|0.92916(<font color=green>**+**</font>)|0.92976(<font color=green>**+**</font>)|
|gbc|-|0.93519(<font color=green>**+**</font>)|-|-|
|xgb|-|0.93348(<font color=green>**+**</font>)|0.93349(<font color=green>**+**</font>)|0.93644(<font color=green>**+**</font>)|

当调整样本均衡问题的class_weight与调整树数量的参数都不管用时，学习率是最后一个有可能大幅度提升模型表现的参数。随机森林没有学习率调整的参数，因此我们只能另想办法，但XGBoost与GBDT的学习率都是可以调整的，其中GBDT的参数是learning_rate（默认0.1），XGBoost的参数是eta（默认0.3）。对这两个算法，我们可以尝试将学习率的取值向两边拓展：


```python
#===【TIME WARNING：5mins】===#
for lr in [0.05,0.1,0.3,0.5]:
    cv = KFold(n_splits=5,shuffle=True,random_state=1412)
    gbdc = GBC(n_estimators=200
               ,learning_rate=lr
               ,random_state=1412)
    param = {"objective":'binary:logistic',"eval_metric": "auc"
             ,"scale_pos_weight": 0.03
             ,"eta":lr}
    
    gbdcv = cross_val_score(gbdc,Xtrain,Ytrain,cv=cv,scoring="roc_auc")
    xgbcv = xgb.cv(param, dtrain, num_boost_round=70, nfold=5, seed=1412, shuffle=True)
    test_auc = xgbcv.loc[69,"test-auc-mean"]
    
    print(lr)
    print("\t gbd:{:.5f}".format(gbdcv.mean()))
    print("\t xgb:{:.5f}".format(test_auc))
```

    0.05
    	 gbd:0.93338
    	 xgb:0.92417
    0.1
    	 gbd:0.93519
    	 xgb:0.93437
    0.3
    	 gbd:0.93568
    	 xgb:0.93644
    0.5
    	 gbd:0.93464
    	 xgb:0.93491
    

对GBDT来说，将学习率从0.1增加到0.3，能够一定程度上提升模型的效果，但对XGB来说，似乎没有比0.3更适合的数字了。因此我们可以尝试在0.3周围小范围进行调整：


```python
#===【TIME WARNING：30mins】===#
gbdc_result = []
xgb_result = []
for lr in np.linspace(0.25,0.35,10):
    cv = KFold(n_splits=5,shuffle=True,random_state=1412)
    gbdc = GBC(n_estimators=200
               ,learning_rate=lr
               ,random_state=1412)
    param = {"objective":'binary:logistic',"eval_metric": "auc"
             ,"scale_pos_weight": 0.03
             ,"eta":lr}
    
    gbdcv = cross_val_score(gbdc,Xtrain,Ytrain,cv=cv,scoring="roc_auc")
    xgbcv = xgb.cv(param, dtrain, num_boost_round=70, nfold=5, seed=1412, shuffle=True)
    test_auc = xgbcv.loc[69,"test-auc-mean"]
    
    gbdc_result.append(gbdcv.mean())
    xgb_result.append(test_auc)
```


```python
lr_range = np.linspace(0.25,0.35,10)
plt.figure(figsize=(15, 5), dpi=100)
plt.plot(lr_range,gbdc_result,c="#01a2d9",label="gbdc")
plt.plot(lr_range,xgb_result,c="#dc2624",label="xgboost")
print("GBDC最高分是{:.5f}，最高分对应的学习率是{}".format(max(gbdc_result),lr_range[gbdc_result.index(max(gbdc_result))]))
print("XGB最高分是{:.5f}，最高分对应的学习率是{}".format(max(xgb_result),lr_range[xgb_result.index(max(xgb_result))]))

#风格与装饰
sns.set(style="whitegrid",font="simhei", font_scale=1.1)
plt.title("GBC vs XGB 学习率学习曲线",fontsize=18)
plt.legend()
plt.xticks(lr_range)
plt.ylim((0.935,0.9375))
plt.show()
```

    GBDC最高分是0.93629，最高分对应的学习率是0.2611111111111111
    XGB最高分是0.93661，最高分对应的学习率是0.25
    


    
![png](output_364_1.png)
    



```python
#===【TIME WARNING：30mins】===#
gbdc_result2 = []
xgb_result2 = []
for lr in np.linspace(0.235,0.265,10):
    cv = KFold(n_splits=5,shuffle=True,random_state=1412)
    gbdc = GBC(n_estimators=200
               ,learning_rate=lr
               ,random_state=1412)
    param = {"objective":'binary:logistic',"eval_metric": "auc"
             ,"scale_pos_weight": 0.03
             ,"eta":lr}
    
    gbdcv = cross_val_score(gbdc,Xtrain,Ytrain,cv=cv,scoring="roc_auc")
    xgbcv = xgb.cv(param, dtrain, num_boost_round=70, nfold=5, seed=1412, shuffle=True)
    test_auc = xgbcv.loc[69,"test-auc-mean"]
    
    gbdc_result2.append(gbdcv.mean())
    xgb_result2.append(test_auc)
```


```python
lr_range = np.linspace(0.235,0.265,10)
plt.figure(figsize=(15, 5), dpi=100)
plt.plot(lr_range,gbdc_result2,c="#01a2d9",label="gbdc")
plt.plot(lr_range,xgb_result2,c="#dc2624",label="xgboost")
print("GBDC最高分是{:.5f}，最高分对应的学习率是{}".format(max(gbdc_result2),lr_range[gbdc_result2.index(max(gbdc_result2))]))
print("XGB最高分是{:.5f}，最高分对应的学习率是{}".format(max(xgb_result2),lr_range[xgb_result2.index(max(xgb_result2))]))

#风格与装饰
sns.set(style="whitegrid",font="simhei", font_scale=1.1)
plt.title("GBC vs XGB 学习率学习曲线",fontsize=18)
plt.legend()
plt.xticks(lr_range)
plt.ylim((0.935,0.9375))
plt.show()
```

    GBDC最高分是0.93638，最高分对应的学习率是0.26166666666666666
    XGB最高分是0.93661，最高分对应的学习率是0.24166666666666667
    


    
![png](output_366_1.png)
    


**在这里，可以确认下GBDC的学习率是0.26166，XGB的学习率是0.24166**。考虑到现在有了新的学习率，我们可以基于学习率的结果，再次尝试调整GBDC的树的数量，看看是否能够保证较高的AUC。


```python
#===【TIME WARNING：20mins】===#
gbdc_result = []
for num_round in [25,50,100,150,200,250]:
    cv = KFold(n_splits=5,shuffle=True,random_state=1412)
    gbdc = GBC(n_estimators=num_round,learning_rate=0.26166,random_state=1412)
    gbdcv = cross_val_score(gbdc,Xtrain,Ytrain,cv=cv,scoring="roc_auc")
    gbdc_result.append(gbdcv.mean())
```


```python
num_round = [25,50,100,150,200,250]
plt.figure(figsize=(15, 5), dpi=100)
plt.plot(num_round,gbdc_result,c="#01a2d9",label="gbdc")
print("GBDC最高分是{:.5f}，最高分对应的树数量是{}".format(max(gbdc_result),num_round[gbdc_result.index(max(gbdc_result))]))

#风格与装饰
sns.set(style="whitegrid",font="simhei", font_scale=1.1)
plt.title("GBC树数量学习曲线",fontsize=18)
plt.legend()
plt.xticks(num_round)
plt.show()
```

    GBDC最高分是0.93639，最高分对应的树数量是200
    


    
![png](output_369_1.png)
    


从结果来看，一旦减少树的数量，GBDT的结果就会下降，但增加树的数量又会增加计算量，因此我们就将GBDT的树数量保留为200，不再变化。

- 对抗过拟合

|算法|benchmark|特征工程|样本均衡|树的数量|学习率|
|----|--------|-------|----------------|-------|-------|
|rf|0.82931|0.92811(<font color=green>**+**</font>)|0.92916(<font color=green>**+**</font>)|0.92976(<font color=green>**+**</font>)|-|
|gbc|-|0.93519(<font color=green>**+**</font>)|-|-|0.93639(<font color=green>**+**</font>)|
|xgb|-|0.93348(<font color=green>**+**</font>)|0.93349(<font color=green>**+**</font>)|0.93644(<font color=green>**+**</font>)|0.93661(<font color=green>**+**</font>)|


```python
rf = RFC(n_estimators=1000
         ,random_state=1412
         ,class_weight={0:0.5,1:2})
gbdc = GBC(n_estimators=200
           ,learning_rate=0.26166
           ,random_state=1412)

param = {"objective":'binary:logistic'
         ,"eval_metric": "auc"
         ,"eta":0.24166
         ,"scale_pos_weight": 0.03}
xgbcv = xgb.cv(param, dtrain, num_boost_round=70, nfold=5, seed=1412, shuffle=True)
```

在调整了数个参数之后，我们开始研究树模型的过拟合问题。xgboost的交叉验证功能支持我们提取出训练集与测试集的差异，进行绘图。


```python
plt.figure(figsize=(15, 5), dpi=100)
plt.plot(xgbcv.index,xgbcv["train-auc-mean"],c="#01a2d9",label="train")
plt.plot(xgbcv.index,xgbcv["train-auc-mean"]+xgbcv["train-auc-std"]*5,c="lightblue",linestyle="dotted")
plt.plot(xgbcv.index,xgbcv["train-auc-mean"]-xgbcv["train-auc-std"]*5,c="lightblue",linestyle="dotted")
plt.plot(xgbcv.index,xgbcv["test-auc-mean"],c="#dc2624",label="test")
plt.plot(xgbcv.index,xgbcv["test-auc-mean"]+xgbcv["test-auc-std"]*5,c="pink",linestyle="dotted")
plt.plot(xgbcv.index,xgbcv["test-auc-mean"]-xgbcv["test-auc-std"]*5,c="pink",linestyle="dotted")

#风格与装饰
sns.set(style="whitegrid",font="simhei", font_scale=1.1)
plt.title("XGBoost过拟合状况",fontsize=18)
plt.legend()
plt.xlim(10,70)
plt.ylim((0.9,0.97))
plt.show()
```


    
![png](output_375_0.png)
    


从结果来看，xgboost上的过拟合不是特别严重，这与我们将xgboost的树数量调整为70有很大的关系，同时xgboost的默认参数也是偏向于天生控制过拟合耳朵（例如，max_depth=6），因此xgboost在抑制过拟合后得到好结果的可能性就非常小了。

sklearn中的交叉验证并不能调出训练集的结果，因此我们无法判断随机森林与GBDT是否处于过拟合的状态，但从树的数量来看，应该是比xgboost有更大的空间的。我们可以尝试控制过拟合来提升模型的泛化能力。

在树模型的参数中，大量的参数都是用来对抗过拟合的，这与树模型天生学习能力较强、很容易的过拟合的性质有关。在对抗过拟合的参数中，最有效的是max_depth，如果max_depth展现出一定的效果，我们可以继续调节其他控制过拟合的参数，如果max_depth完全无效、甚至让模型效果变弱，那说明现在调整过拟合可能不是一个很好的选择。

在GBDT的默认参数中，max_depth=3，因此GBDT本身应该就带有一些抗过拟合的性质。随机森林的max_depth默认值为None，因此理论上来说森林的树应该比GBDT的树要深很多。我们可以尝试调小max_depth，来观察模型的效果：


```python
#===【TIME WARNING：40mins】===#
for max_depth in [5,10,15,20,25,30]:
    cv = KFold(n_splits=5,shuffle=True,random_state=1412)
    
    rf = RFC(n_estimators=1000,max_depth=max_depth,random_state=1412,class_weight={0:0.5,1:2})
    gbdc = GBC(n_estimators=200,max_depth=max_depth,learning_rate=0.26166,random_state=1412)
    param = {"objective":'binary:logistic',"eval_metric": "auc","max_depth" : max_depth
             ,"eta":0.24166,"scale_pos_weight": 0.03}
    
    rfcv = cross_val_score(rf,Xtrain,Ytrain,cv=cv,scoring="roc_auc")
    gbdcv = cross_val_score(gbdc,Xtrain,Ytrain,cv=cv,scoring="roc_auc")
    xgbcv = xgb.cv(param, dtrain, num_boost_round=70, nfold=5, seed=1412, shuffle=True)
    test_auc = xgbcv.loc[69,"test-auc-mean"]
    
    print(max_depth)
    print("\t rf:{:.5f}".format(rfcv.mean()))
    print("\t gbd:{:.5f}".format(gbdcv.mean()))
    print("\t xgb:{:.5f}".format(test_auc))
```

    5
    	 rf:0.90879
    	 gbd:0.93513
    	 xgb:0.93588
    10
    	 rf:0.93096
    	 gbd:0.92806
    	 xgb:0.93658
    15
    	 rf:0.93278
    	 gbd:0.92643
    	 xgb:0.93570
    20
    	 rf:0.93083
    	 gbd:0.92603
    	 xgb:0.93556
    25
    	 rf:0.93025
    	 gbd:0.92617
    	 xgb:0.93514
    30
    	 rf:0.92987
    	 gbd:0.92007
    	 xgb:0.93496
    

不难发现，在max_depth非常小的时候，随机森林的低于了90%，但是当max_depth达到10的时候，森林的AUC首次冲上了93的高峰，这说明森林的确存在过拟合的情况，并且使用max_depth可以很好地控制过拟合、提升模型效果。

相对的，GBDT与XGBoost在改变max_depth之后都没有取得比之前更高的结果。当然，对GBDT我们可以在默认值3的周围进行精密的调参，对XGBoost我们可以在6的周围进行精细的调参，但在这两个算法的效果都高于森林的情况下，我们可以以提升森林的效果为主，这样之后在进行模型融合时才能够提升融合模型的综合水平。

现在我们对随机森林的max_depth进行更加精细的调整，看看能否得到更好的结果。


```python
#===【TIME WARNING：1hour10mins】===#
result = []
for max_depth in range(10,21):
    cv = KFold(n_splits=5,shuffle=True,random_state=1412)
    rf = RFC(n_estimators=1000,max_depth=max_depth,random_state=1412,class_weight={0:0.5,1:2})    
    rfcv = cross_val_score(rf,Xtrain,Ytrain,cv=cv,scoring="roc_auc")
    result.append(rfcv.mean())
```


```python
max_depth = range(10,21)
plt.figure(figsize=(15, 5), dpi=100)
plt.plot(max_depth,result,c="#01a2d9",label="rf")
print("RF最高分是{:.5f}，最高分对应的max_depth是{}".format(max(result),max_depth[result.index(max(result))]))

#风格与装饰
sns.set(style="whitegrid",font="simhei", font_scale=1.1)
plt.title("RF最大深度学习曲线",fontsize=18)
plt.legend()
plt.xticks(max_depth)
plt.show()
```

    RF最高分是0.93341，最高分对应的max_depth是13
    


    
![png](output_381_1.png)
    


可见，最大深度为13时模型的效果最好，并且达到了0.93341。在全新的抑制过拟合参数状况下，我们再尝试能否让随机森林的树的数量降低：


```python
#===【TIME WARNING：10mins】===#
rf_result = []
for num_round in [100,200,300,400,500]:
    cv = KFold(n_splits=5,shuffle=True,random_state=1412)
    rf = RFC(n_estimators=num_round,max_depth=13,random_state=1412,class_weight={0:0.5,1:2})
    rfcv = cross_val_score(rf,Xtrain,Ytrain,cv=cv,scoring="roc_auc")
    rf_result.append(rfcv.mean())
```


```python
num_round = [100,200,300,400,500]
plt.figure(figsize=(15, 5), dpi=100)
plt.plot(num_round,rf_result,c="#01a2d9",label="gbdc")
print("随机森林最高分是{:.5f}，最高分对应的树数量是{}".format(max(rf_result),num_round[rf_result.index(max(rf_result))]))

#风格与装饰
sns.set(style="whitegrid",font="simhei", font_scale=1.1)
plt.title("随机森林树数量学习曲线",fontsize=18)
plt.legend()
plt.xticks(num_round)
plt.show()
```

    随机森林最高分是0.93337，最高分对应的树数量是500
    


    
![png](output_384_1.png)
    


可见，虽然我们限制了过拟合，但并没有改变随机森林的结果随着树的数量增多持续上升的情况，不过500棵树时的93.337这个auc分数已经很高，即便我们将树的数量增加到1000，也只能在auc上提升0.004。从计算效率和模型效果综合角度来考虑，我们可以选择更少的树的数量。**最终决定将随机森林的树数量降低至500棵树**。

对随机森林而言，我们可以持续调整更多关于控制过拟合的参数，例如max_features、min_samples_split，但考虑到我们之后需要对模型进行融合，我们不再进行更精密的调参，但我们必须知道，模型还有更多的可能性。最终我们调参后得到的结果如下：

|算法|benchmark|特征工程|样本均衡|树的数量|学习率|抑制过拟合|
|----|--------|-------|---------|-------|-------|-------|
|rf|0.82931|0.92811(<font color=green>**+**</font>)|0.92916(<font color=green>**+**</font>)|0.92976(<font color=green>**+**</font>)|-|0.93341(<font color=green>**+**</font>)|
|gbc|-|0.93519(<font color=green>**+**</font>)|-|-|0.93639(<font color=green>**+**</font>)|-|
|xgb|-|0.93348(<font color=green>**+**</font>)|0.93349(<font color=green>**+**</font>)|0.93644(<font color=green>**+**</font>)|0.93661(<font color=green>**+**</font>)|-|

### 3.使用Voting法则进行模型融合


```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.ensemble import GradientBoostingClassifier as GBC
from sklearn.ensemble import RandomForestClassifier as RFC
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score, accuracy_score
%matplotlib inline
plt.rcParams['font.sans-serif']=['Simhei']
plt.rcParams['axes.unicode_minus']=False
```


```python
train = pd.read_csv(r'data\train.csv',index_col=0)
test = pd.read_csv(r'data\test.csv',index_col=0)
```


```python
Xtrain = train.iloc[:,1:]
Xtest = test.iloc[:,1:]
Ytrain = train.iloc[:,0]
Ytest = test.iloc[:,0]

dtrain = xgb.DMatrix(Xtrain,Ytrain)
dtest = xgb.DMatrix(Xtest,Ytest)
```

根据之前的调参结果，我们已经得到了理论上泛化能力较强的三个模型，现在我们需要对三个模型进行融合。对于sklearn中的模型来说，我们可以直接使用VotingClassifier进行融合，但涉及到不在sklearn中的xgboost模型，我们就无法直接使用VotingClassifier进行训练了。

在过去，sklearn当中有xgboost接口，但随着越来越多的人直接调用xgboost自身的代码，sklearn中的xgboost年久失修，效果已经大大不如xgboost自身的代码，因此我们也使用xgboost自身的代码。在模型融合时，我们就需要手动进行投票了。如果我们希望使用交叉验证，我们依然需要手写交叉验证函数，在这里我们就简化流程，只使用训练与预测了。

- 软投票与硬投票

在使用投票法融合模型的过程中，有两种投票方法可以选择，一种是按预测标签少数服从多数的硬投票，另一种是加和预测概率、再对比概率值得出预测标签的软投票。我们来看看这两种投票的区别。

假设现在对任意一个样本，我们有：


```python
hard = pd.DataFrame([["RF",1],["GBDT",1],["XGB",0]],columns=["算法","预测标签"])
```


```python
soft = pd.DataFrame([["RF",0.34,1-0.34],["GBDT",0.6,0.4],["XGB",0.2,0.8]]
                   ,columns=["算法",0,1])
```


```python
hard
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>算法</th>
      <th>预测标签</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>RF</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>GBDT</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>XGB</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>




```python
soft
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>算法</th>
      <th>0</th>
      <th>1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>RF</td>
      <td>0.34</td>
      <td>0.66</td>
    </tr>
    <tr>
      <th>1</th>
      <td>GBDT</td>
      <td>0.60</td>
      <td>0.40</td>
    </tr>
    <tr>
      <th>2</th>
      <td>XGB</td>
      <td>0.20</td>
      <td>0.80</td>
    </tr>
  </tbody>
</table>
</div>



在硬投票规则下，我们按预测标签少数服从多数，得出标签1：


```python
hard["预测标签"].value_counts().index[0]
```




    1



在软投票规则下，我们将各标签类别下的概率进行加和，再让概率和更大的类别作为预测类别：


```python
soft.loc[:,[0,1]].max(axis=0)
```




    0    0.6
    1    0.8
    dtype: float64




```python
soft.loc[:,[0,1]].max(axis=0).values.tolist()
```




    [0.6, 0.8]




```python
np.argmax(soft.loc[:,[0,1]].max(axis=0).values.tolist())
```




    1



软投票适用于精调过的模型，而硬投票适用于使用默认参数的模型。现在对于我们的三个模型，**我们将使用软投票规则**。首先我们在每个模型上对训练集进行训练，并且让模型输出训练集和测试集上的预测概率。


```python
#调参后的模型
rf = RFC(n_estimators=500,max_depth=13,class_weight={0:0.5,1:2},random_state=1412)
gbdc = GBC(n_estimators=200,learning_rate=0.26166,random_state=1412)
param = {"objective":'binary:logistic'
         ,"eval_metric": "auc"
         ,"eta":0.24166
         ,"scale_pos_weight": 0.03
         ,"seed":1412}
```


```python
#在测试集上进行训练
rf = rf.fit(Xtrain,Ytrain)
gbdc = gbdc.fit(Xtrain,Ytrain)
xgbc = xgb.train(param,dtrain,num_boost_round=70)
```


```python
#在训练集上输出训练概率
rf_prob_train = rf.predict_proba(Xtrain)
gbdc_prob_train = gbdc.predict_proba(Xtrain)
xgb_prob_train = xgbc.predict(dtrain)
```


```python
xgb_prob_train #只输出一列，为1类的概率
```




    array([0.15607497, 0.02054807, 0.00065064, ..., 0.01214046, 0.00030072,
           0.00317153], dtype=float32)




```python
rf_prob_train #第一列是0类，第二列是1类概率
```




    array([[0.34847749, 0.65152251],
           [0.39952709, 0.60047291],
           [0.85738148, 0.14261852],
           ...,
           [0.68958059, 0.31041941],
           [0.86237843, 0.13762157],
           [0.74810047, 0.25189953]])




```python
gbdc_prob_train #与随机森林一致
```




    array([[0.06816401, 0.93183599],
           [0.65478628, 0.34521372],
           [0.98850586, 0.01149414],
           ...,
           [0.84953882, 0.15046118],
           [0.9988116 , 0.0011884 ],
           [0.98519233, 0.01480767]])




```python
#查看三个模型的ROC，以确定权重
#从结果来看，rf的分数最高，gbdc的分数居中，xgb的分数最低
#由此，我们可以给rf更多的权重
```


```python
roc_auc_score(Ytrain,rf_prob_train[:,1])
```




    0.9637690229477532




```python
roc_auc_score(Ytrain,gbdc_prob_train[:,1])
```




    0.9448387039020321




```python
roc_auc_score(Ytrain,xgb_prob_train)
```




    0.94439436169311




```python
#训练集的软投票
prob_train = pd.concat([pd.DataFrame(rf_prob_train,columns=["rf0","rf1"])
                        ,pd.DataFrame(gbdc_prob_train,columns=["gbc0","gbc1"])
                        ,pd.DataFrame(xgb_prob_train,columns=["xgb1"])]
                                      ,axis=1)
```


```python
prob_train.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>rf0</th>
      <th>rf1</th>
      <th>gbc0</th>
      <th>gbc1</th>
      <th>xgb1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.348477</td>
      <td>0.651523</td>
      <td>0.068164</td>
      <td>0.931836</td>
      <td>0.156075</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.399527</td>
      <td>0.600473</td>
      <td>0.654786</td>
      <td>0.345214</td>
      <td>0.020548</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.857381</td>
      <td>0.142619</td>
      <td>0.988506</td>
      <td>0.011494</td>
      <td>0.000651</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.563799</td>
      <td>0.436201</td>
      <td>0.793901</td>
      <td>0.206099</td>
      <td>0.012506</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.770706</td>
      <td>0.229294</td>
      <td>0.733850</td>
      <td>0.266150</td>
      <td>0.012019</td>
    </tr>
  </tbody>
</table>
</div>




```python
#计算xgb输出的0的概率
prob_train["xgb0"] = 1 - prob_train["xgb1"]
```


```python
prob_train.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>rf0</th>
      <th>rf1</th>
      <th>gbc0</th>
      <th>gbc1</th>
      <th>xgb1</th>
      <th>xgb0</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.348477</td>
      <td>0.651523</td>
      <td>0.068164</td>
      <td>0.931836</td>
      <td>0.156075</td>
      <td>0.843925</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.399527</td>
      <td>0.600473</td>
      <td>0.654786</td>
      <td>0.345214</td>
      <td>0.020548</td>
      <td>0.979452</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.857381</td>
      <td>0.142619</td>
      <td>0.988506</td>
      <td>0.011494</td>
      <td>0.000651</td>
      <td>0.999349</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.563799</td>
      <td>0.436201</td>
      <td>0.793901</td>
      <td>0.206099</td>
      <td>0.012506</td>
      <td>0.987494</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.770706</td>
      <td>0.229294</td>
      <td>0.733850</td>
      <td>0.266150</td>
      <td>0.012019</td>
      <td>0.987981</td>
    </tr>
  </tbody>
</table>
</div>




```python
#将所有样本为0的概率按权重加和
prob_train.loc[:,"0"] = 4*prob_train.loc[:,"rf0"] + 0.8*prob_train.loc[:,"gbc0"] + 0.2*prob_train.loc[:,"xgb0"]
```


```python
#将所有样本为1的概率按权重加和
prob_train.loc[:,"1"] = 4*prob_train.loc[:,"rf1"] + 0.8*prob_train.loc[:,"gbc1"] + 0.2*prob_train.loc[:,"xgb1"]
```


```python
prob_train.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>rf0</th>
      <th>rf1</th>
      <th>gbc0</th>
      <th>gbc1</th>
      <th>xgb1</th>
      <th>xgb0</th>
      <th>0</th>
      <th>1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.348477</td>
      <td>0.651523</td>
      <td>0.068164</td>
      <td>0.931836</td>
      <td>0.156075</td>
      <td>0.843925</td>
      <td>1.617226</td>
      <td>3.382774</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.399527</td>
      <td>0.600473</td>
      <td>0.654786</td>
      <td>0.345214</td>
      <td>0.020548</td>
      <td>0.979452</td>
      <td>2.317828</td>
      <td>2.682172</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.857381</td>
      <td>0.142619</td>
      <td>0.988506</td>
      <td>0.011494</td>
      <td>0.000651</td>
      <td>0.999349</td>
      <td>4.420200</td>
      <td>0.579800</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.563799</td>
      <td>0.436201</td>
      <td>0.793901</td>
      <td>0.206099</td>
      <td>0.012506</td>
      <td>0.987494</td>
      <td>3.087816</td>
      <td>1.912184</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.770706</td>
      <td>0.229294</td>
      <td>0.733850</td>
      <td>0.266150</td>
      <td>0.012019</td>
      <td>0.987981</td>
      <td>3.867500</td>
      <td>1.132501</td>
    </tr>
  </tbody>
</table>
</div>




```python
#将为1的概率压缩到[0,1]之间，当做最终的概率来输入auc计算函数
prob_train["adjusted1"] = prob_train["1"]/(prob_train["0"] + prob_train["1"])
```


```python
prob_train.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>rf0</th>
      <th>rf1</th>
      <th>gbc0</th>
      <th>gbc1</th>
      <th>xgb1</th>
      <th>xgb0</th>
      <th>0</th>
      <th>1</th>
      <th>adjusted1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.348477</td>
      <td>0.651523</td>
      <td>0.068164</td>
      <td>0.931836</td>
      <td>0.156075</td>
      <td>0.843925</td>
      <td>1.617226</td>
      <td>3.382774</td>
      <td>0.676555</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.399527</td>
      <td>0.600473</td>
      <td>0.654786</td>
      <td>0.345214</td>
      <td>0.020548</td>
      <td>0.979452</td>
      <td>2.317828</td>
      <td>2.682172</td>
      <td>0.536434</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.857381</td>
      <td>0.142619</td>
      <td>0.988506</td>
      <td>0.011494</td>
      <td>0.000651</td>
      <td>0.999349</td>
      <td>4.420200</td>
      <td>0.579800</td>
      <td>0.115960</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.563799</td>
      <td>0.436201</td>
      <td>0.793901</td>
      <td>0.206099</td>
      <td>0.012506</td>
      <td>0.987494</td>
      <td>3.087816</td>
      <td>1.912184</td>
      <td>0.382437</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.770706</td>
      <td>0.229294</td>
      <td>0.733850</td>
      <td>0.266150</td>
      <td>0.012019</td>
      <td>0.987981</td>
      <td>3.867500</td>
      <td>1.132501</td>
      <td>0.226500</td>
    </tr>
  </tbody>
</table>
</div>




```python
#计算AUC
roc_auc_score(Ytrain,prob_train["adjusted1"]) #这是我们目前为止看过见过最高的结果
```




    0.961488275401859




```python
#计算准确率
Ytrain_pred = ((prob_train["adjusted1"]) > 0.5).astype("int")
```


```python
accuracy_score(Ytrain,Ytrain_pred)
```




    0.8897439804937519




```python
#调节模型阈值来找到最佳准确率
Ytrain_pred = ((prob_train["adjusted1"]) > 0.7).astype("int")
```


```python
accuracy_score(Ytrain,Ytrain_pred)
```




    0.9039817999738755



|算法|benchmark|特征工程|样本均衡|树的数量|学习率|抑制过拟合|软投票|
|----|--------|-------|---------|-------|-------|-------|--------|
|rf|0.82931|0.92811(<font color=green>**+**</font>)|0.92916(<font color=green>**+**</font>)|0.92976(<font color=green>**+**</font>)|-|0.93341(<font color=green>**+**</font>)||
|gbc|-|0.93519(<font color=green>**+**</font>)|-|-|0.93639(<font color=green>**+**</font>)|-||
|xgb|-|0.93348(<font color=green>**+**</font>)|0.93349(<font color=green>**+**</font>)|0.93644(<font color=green>**+**</font>)|0.93661(<font color=green>**+**</font>)|-||
|融合模型|-|-|-|-|-|-|**0.9614**(<font color=green>**+**</font>)|

这说明模型的泛化能力通过融合方法已经有了显著的提升。


```python
#在测试集上输出测试概率
rf_prob_test = rf.predict_proba(Xtest)
gbdc_prob_test = gbdc.predict_proba(Xtest)
xgb_prob_test = xgbc.predict(dtest)
```


```python
#测试的软投票
prob_test = pd.concat([pd.DataFrame(rf_prob_test,columns=["rf0","rf1"])
                        ,pd.DataFrame(gbdc_prob_test,columns=["gbc0","gbc1"])
                        ,pd.DataFrame(xgb_prob_test,columns=["xgb1"])]
                                      ,axis=1)
```


```python
prob_test["xgb0"] = 1 - prob_test["xgb1"]
```


```python
prob_test.loc[:,"0"] = 4*prob_test.loc[:,"rf0"] + 0.8*prob_test.loc[:,"gbc0"] + 0.2*prob_test.loc[:,"xgb0"]
```


```python
prob_test.loc[:,"1"] = 4*prob_test.loc[:,"rf1"] + 0.8*prob_test.loc[:,"gbc1"] + 0.2*prob_test.loc[:,"xgb1"]
```


```python
prob_test["adjusted1"] = prob_test["1"]/(prob_test["0"] + prob_test["1"])
```


```python
roc_auc_score(Ytest,prob_test["adjusted1"])
```




    0.8169210948664919




```python
Ytest_pred = ((prob_test["adjusted1"]) > 0.7).astype("int")
```


```python
accuracy_score(Ytest,Ytest_pred)
```




    0.8164104125437662



从结果来看，模型在测试集上的表现还算不错，虽然远远低于训练集，整个模型还是处于过拟合状态，但是这个分数在业务上已经可以起到“预警”作用了。

在训练集的交叉验证中，我们的模型已经展现出了很好的泛化能力，但鉴于数据本身的属性，测试集与训练集的数据属性/分布可能差异太大（例如，新订单与过去的订单没有丝毫的联系，或新订单包含了太多过去的订单没有的信息），导致测试集上的结果不是那么尽如人意。对训练集相似的数据，模型可以给出很好的泛化结果。到了这一步，我们还可以做以下的操作来调整模型：

- 使用业务中获得的标签相关的规则，例如，相同订单号的交易必然有相同的标签，来修正最终的预测结果
- 继续进行更精细的调参，提升模型的泛化能力
- 利用特征合成方法，形成更多聚合特征，来提升数据的质量
- 建立更多的集成模型，增加融合模型中的模型数量

你可以根据现在的结果，继续进行模型的调整，进一步提升模型的效果。
