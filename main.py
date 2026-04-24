# import matplotlib.pyplot as plt

# fil, ax = plt. subplots()
# ax.plot([1,2,3,4], [1,4,2,3])
# plt.ylabel('some numbers')
# plt.savefig('1.png')

# from sklearn.datasets import make_blobs
# import pandas as pd
# dataset, classes = make_blobs(n_samples=200, n_features=2, centers=4, cluster_std=0.5, random_state=0 )
# df = pd.DataFrame(dataset, columns=['var1', 'var2'])
# print(df.head(2))
# plt.clf()

# from sklearn.cluster import KMeans

# inertias = []
# k_range = range(1, 11)
# for k in k_range:
#   model = KMeans( n_clusters=k, random_state=0, n_init='auto')
#   model.fit(df)
#   inertias.append(model.inertia_)

# fig, ax = plt. subplots()
# ax.plot(list(k_range), inertias, marker='o')
# ax.set_xlabel('Number of clusters (k) ')
# ax.set_ylabel('Inertia')
# ax.set_title('Elbow Method')
# plt.savefig('2.png' )
# plt.clf()

# kmeams = KMeans(n_clusters=4, init='k-means++', random_state=0).fit(df)

# print(kmeams.labels_)
# print(kmeams.cluster_centers_)
# print(kmeams.inertia_)
# print(kmeams.n_iter_)

# from collections import Counter
# Counter(kmeams.labels_)
# print(Counter(kmeams.labels_))

# import seaborn as sns
# import matplotlib. pyplot as plt
# sns.scatterplot(data=df, x='var1', y='var2', hue=kmeams.labels_)
# plt.savefig('3.png')
# plt.clf()

# sns.scatterplot(data=df, x='var1', y='var2', hue=kmeams.labels_)
# plt.scatter(kmeams.cluster_centers_[:, 0], kmeams.cluster_centers_[:, 1], marker='X', c='r', s=80, label='centroids')
# plt.legend()
# plt.savefig('4.png')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

dataset, _ = make_blobs(n_samples=200, n_features=3, centers=4, cluster_std=0.5, random_state=0)

df = pd.DataFrame(dataset, columns=['var1', 'var2', 'var3'])

df['var1'] = np.interp(df['var1'], (df['var1'].min(), df['var1'].max()), (0.1, 5))
df['var2'] = np.interp(df['var2'], (df['var2'].min(), df['var2'].max()), (0.1, 3))
df['var3'] = np.random.choice([10, 20, 80, 90], 200)

inertias = []
k_range = range(1, 11)

for k in k_range:
    model = KMeans(n_clusters=k, n_init='auto', random_state=0)
    model.fit(df)
    inertias.append(model.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(list(k_range), inertias, marker='o', color='royalblue')
plt.xlabel('Количество кластеров (k)')
plt.ylabel('Inertia (Инерция)')
plt.title('Elbow Method')
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('6.png')
plt.close()


final_model = KMeans(n_clusters=4, n_init='auto', random_state=0)
df['cluster'] = final_model.fit_predict(df)

plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='var1', y='var2', hue='cluster', palette='viridis')

plt.scatter(final_model.cluster_centers_[:, 0], final_model.cluster_centers_[:, 1], 
            marker='X', c='red', s=80, label='Centroids')

plt.legend()
plt.savefig('7.png')
print("Готово! Вариант №1. Проверьте файлы 6.png и 7.png")