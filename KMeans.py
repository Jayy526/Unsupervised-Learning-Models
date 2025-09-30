import pandas as pd
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import seaborn as sb

df = pd.read_csv('iris.csv')
df2 = df[['petal_length','petal_width','species']]
X=df2.iloc[:,0:2]
y=df2.iloc[:,2]
Xtrain,Xtest,ytrain,ytest = train_test_split(X,y,test_size=0.2,random_state=20)
scaler = StandardScaler()
Xtrain_scaled = scaler.fit_transform(Xtrain)
model = DBSCAN(eps= 0.5,min_samples=5)
cluster = model.fit_predict(Xtrain_scaled)
Xtrain_df = Xtrain.copy()
Xtrain_df['cluster'] = cluster
noise_points = Xtrain_df[Xtrain_df['cluster'] == -1]
print(noise_points)
plt.scatter(Xtrain_scaled[:, 0], Xtrain_scaled[:, 1], c=cluster, cmap='viridis')
plt.xlabel('Petal Length (scaled)')
plt.ylabel('Petal Width (scaled)')
plt.title('DBSCAN Clustering on Iris Data')
plt.show()



