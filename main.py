import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from dbscan_from_scratch import dbscan
from sklearn.metrics import adjusted_rand_score

# -------------------------------------------------------
#                 Generate and Scale Data
# -------------------------------------------------------

# Generate moon-shaped dataset
X, y_true = make_moons(n_samples=300, noise=0.1, random_state=42)

# Standardize input features
X_scaled = StandardScaler().fit_transform(X)

# DBSCAN parameters
eps = 0.3
min_samples = 5

# -------------------------------------------------------
#             Built-in sklearn DBSCAN
# -------------------------------------------------------

sk_dbscan = DBSCAN(eps=eps, min_samples=min_samples)
sk_labels = sk_dbscan.fit_predict(X_scaled)

sk_n_clusters = len(set(sk_labels)) - (1 if -1 in sk_labels else 0)
sk_n_noise = np.sum(sk_labels == -1)

# compute ARI of sklearn vs true labels
ari_sk = adjusted_rand_score(y_true, sk_labels)

# -------------------------------------------------------
#             Own DBSCAN implementation
# -------------------------------------------------------

my_labels = dbscan(X_scaled, eps, min_samples)

my_n_clusters = len(set(my_labels)) - (1 if -1 in my_labels else 0)
my_n_noise = my_labels.count(-1)

# compute ARI between sklearn DBSCAN and custom DBSCAN
ari_between = adjusted_rand_score(sk_labels, np.array(my_labels))

# compute ARI of own implementation vs true labels
ari_my = adjusted_rand_score(y_true, np.array(my_labels))

# -------------------------------------------------------
#                 Visualization
# -------------------------------------------------------

plt.figure(figsize=(14, 6))

# ---------- LEFT PLOT: BUILT-IN DBSCAN ----------
plt.subplot(1, 2, 1)
unique_labels = set(sk_labels)
colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

for lab, col in zip(unique_labels, colors):
    if lab == -1:
        col = (0, 0, 0, 1)  # noise = black
    pts = X_scaled[sk_labels == lab]
    plt.scatter(pts[:, 0], pts[:, 1], c=[col], s=30, edgecolor="k")

plt.title(f"sklearn DBSCAN\nClusters: {sk_n_clusters}, Noise: {sk_n_noise}\nARI vs truth: {ari_sk:.3f}")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

# ---------- RIGHT PLOT: YOUR DBSCAN ----------
plt.subplot(1, 2, 2)
unique_labels = set(my_labels)
colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

for lab, col in zip(unique_labels, colors):
    if lab == -1:
        col = (0, 0, 0, 1)
    pts = X_scaled[np.array(my_labels) == lab]
    plt.scatter(pts[:, 0], pts[:, 1], c=[col], s=30, edgecolor="k")

plt.title(f"My DBSCAN\nClusters: {my_n_clusters}, Noise: {my_n_noise}\nARI vs truth: {ari_my:.3f}")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.tight_layout()
plt.show()

# -------------------------------------------------------
#                    Print Results
# -------------------------------------------------------

print("===== BUILT-IN DBSCAN =====")
print("Clusters:", sk_n_clusters)
print("Noise:", sk_n_noise)
print("ARI vs true labels:", ari_sk)

print("\n===== MY DBSCAN =====")
print("Clusters:", my_n_clusters)
print("Noise:", my_n_noise)
print("ARI vs true labels:", ari_my)

# optional: still show ARI between sklearn and yours
print("\nARI (sklearn vs mine):", ari_between)
