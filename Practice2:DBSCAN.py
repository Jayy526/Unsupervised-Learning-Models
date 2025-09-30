from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import  pandas as pd
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split

X, y = make_moons()
df = pd.DataFrame(X, columns=["x1", "x2"])
scaler = StandardScaler()
Xtrain,Xtest,ytrain,ytest = train_test_split(X,y,test_size=0.2,random_state=10)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model1 = KMeans(n_clusters=2)
model2 = DBSCAN(eps= 0.5,min_samples=5)
model1.fit(X_scaled)
model2.fit(X_scaled)
df['kmeans'] = model1.labels_
df['dbscan'] = model2.labels_
plt.figure()
plt.subplot(1, 2, 1)
plt.title("KMeans Clusters")
plt.scatter(df['x1'], df['x2'], c=df['kmeans'], cmap='viridis')
plt.subplot(1, 2, 2)
plt.title("DBSCAN Clusters")
plt.scatter(df['x1'], df['x2'], c=df['dbscan'], cmap='viridis')
plt.tight_layout()
plt.show()


