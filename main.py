import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
# --- 1. Synthetic Data Generation ---
np.random.seed(42)  # for reproducibility
# Simulate customer data
num_customers = 200
data = {
    'CustomerID': range(1, num_customers + 1),
    'SubscriptionLength': np.random.randint(1, 13, size=num_customers),  # Months
    'AvgMonthlySpend': np.random.uniform(10, 100, size=num_customers),
    'FrequencyOfLogins': np.random.randint(1, 30, size=num_customers),
    'Churned': np.random.choice([0, 1], size=num_customers, p=[0.8, 0.2]) # 20% churn rate
}
df = pd.DataFrame(data)
# --- 2. Data Analysis and Feature Engineering ---
# Feature Engineering:  Interaction term
df['SpendPerLogin'] = df['AvgMonthlySpend'] / df['FrequencyOfLogins']
# --- 3. Customer Segmentation using Hierarchical Clustering ---
# Normalize data for clustering
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
features_to_scale = ['SubscriptionLength', 'AvgMonthlySpend', 'FrequencyOfLogins', 'SpendPerLogin']
df[features_to_scale] = scaler.fit_transform(df[features_to_scale])
# Perform hierarchical clustering
linked = linkage(df[features_to_scale], 'ward')
# Plot dendrogram
plt.figure(figsize=(12, 7))
dendrogram(linked, orientation='top', distance_sort='descending', show_leaf_counts=True)
plt.title('Hierarchical Clustering Dendrogram')
plt.xlabel('Customer ID')
plt.ylabel('Distance')
plt.tight_layout()
# Save dendrogram plot
dendrogram_filename = 'customer_segmentation_dendrogram.png'
plt.savefig(dendrogram_filename)
print(f"Plot saved to {dendrogram_filename}")
# --- 4. Churn Analysis by Segment (Illustrative - requires choosing clusters from dendrogram)---
#  This section is illustrative.  In a real analysis, you'd determine optimal number of clusters 
#  from the dendrogram (e.g., using a cut-off threshold) and assign customers to segments.
# Example:  Assume 3 clusters (adjust as needed based on your dendrogram)
df['Segment'] = pd.cut(linked[:,2], bins=3, labels=[1,2,3])
churn_by_segment = df.groupby('Segment')['Churned'].mean()
print("\nChurn Rate by Segment:")
print(churn_by_segment)
# --- 5. Visualization of Churn by Segment ---
plt.figure(figsize=(8,6))
sns.barplot(x=churn_by_segment.index, y=churn_by_segment.values)
plt.title('Churn Rate by Customer Segment')
plt.xlabel('Customer Segment')
plt.ylabel('Churn Rate')
plt.tight_layout()
#Save churn rate plot
churn_plot_filename = 'churn_rate_by_segment.png'
plt.savefig(churn_plot_filename)
print(f"Plot saved to {churn_plot_filename}")
#Note:  Further analysis (e.g., sequential pattern mining) would require more sophisticated techniques 
#and potentially additional libraries (like `mlxtend`).  This example focuses on the core data analysis and 
#visualization aspects requested.