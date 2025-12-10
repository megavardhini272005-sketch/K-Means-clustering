import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

 #Create manuall datas
data={'Annual Income':[27,56,76,98,34,76],'Spending Score':[88,54,76,43,98,56]}

 # Convert into dataframe
df=pd.DataFrame(data)

 # Select columns
X=df[['Annual Income','Spending Score']]

 # Scale the data
scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)

 # Apply K-Means
kmeans=KMeans(n_clusters=3,random_state=42)
kmeans.fit(X_scaled)

 #Addcluster column with column name
df['cluster']=kmeans.labels_

 # Print clusters
cluster1=df[df['cluster']==0]
print(df)
print(cluster1)
print("Cluster 1 Data:")
cluster2=df[df['cluster']==1]
print(df)
print(cluster1)
print("Cluster 1 Data:")
cluster3=df [df ['cluster']==2]
print(df)