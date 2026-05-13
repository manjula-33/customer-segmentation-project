import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load customer data
data = pd.read_csv("customers.csv")

# Select features
X = data[['AnnualIncome', 'SpendingScore']]

# Apply clustering
kmeans = KMeans(n_clusters=3, random_state=0)

# Create cluster column
data['Cluster'] = kmeans.fit_predict(X)

# Print result
print(data)

# Save segmented customers
data.to_csv("segmented_customers.csv", index=False)

# Visualization
plt.scatter(data['AnnualIncome'], data['SpendingScore'], c=data['Cluster'])

plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('Customer Segmentation')

plt.show()