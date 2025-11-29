# PCA Short Program

from sklearn import datasets
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import seaborn as sns
import matplotlib.pyplot as plt

# Load data
iris = datasets.load_iris()
df = pd.DataFrame(iris.data)

# Scale data
scaled = StandardScaler().fit_transform(df)
scaled = pd.DataFrame(scaled)

# Correlation before PCA
sns.heatmap(scaled.corr())
plt.show()

# Apply PCA (3 components)
pca = PCA(n_components=3)
pca_df = pd.DataFrame(pca.fit_transform(scaled))

# Correlation after PCA
sns.heatmap(pca_df.corr())
plt.show()