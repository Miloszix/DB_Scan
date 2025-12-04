import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler


# -------------------------------------------------------
#             DBSCAN Implementation
# -------------------------------------------------------

def distance(p1, p2):
    """Euclidean distance between two points."""
    return np.sqrt(np.sum((p1 - p2) ** 2))


def region_query(X, point_id, eps):
    """Find all points within radius eps of point_id."""
    neighbors = []
    for i in range(len(X)):
        if distance(X[point_id], X[i]) <= eps:
            neighbors.append(i)
    return neighbors


def expand_cluster(X, labels, point_id, neighbors, cluster_id, eps, min_samples):
    """Expand a cluster — the main growth step of DBSCAN."""
    labels[point_id] = cluster_id

    i = 0
    while i < len(neighbors):
        neighbor_id = neighbors[i]

        if labels[neighbor_id] == -1:
            labels[neighbor_id] = cluster_id

        elif labels[neighbor_id] == 0:
            labels[neighbor_id] = cluster_id
            new_neighbors = region_query(X, neighbor_id, eps)

            if len(new_neighbors) >= min_samples:
                neighbors += new_neighbors
        i += 1


def dbscan(X, eps, min_samples):
    """Main DBSCAN function."""
    labels = [0] * len(X)  # 0 = unvisited
    cluster_id = 0

    for point_id in range(len(X)):
        if labels[point_id] != 0:
            continue

        neighbors = region_query(X, point_id, eps)

        if len(neighbors) < min_samples:
            labels[point_id] = -1  # noise
        else:
            cluster_id += 1
            expand_cluster(X, labels, point_id, neighbors, cluster_id, eps, min_samples)

    return labels


# -------------------------------------------------------
#                        TEST
# -------------------------------------------------------
if __name__ == "__main__":
    # Generate Data
    X, _ = make_moons(n_samples=300, noise=0.1, random_state=42)
    X = StandardScaler().fit_transform(X)

    eps = 0.3
    min_samples = 5
    labels = dbscan(X, eps, min_samples)

    # Visualization
    plt.figure(figsize=(8, 6))

    unique_labels = set(labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

    for label, color in zip(unique_labels, colors):
        if label == -1:
            color = (0, 0, 0, 1)  # Black Points - Noise
        cluster_points = X[np.array(labels) == label]
        plt.scatter(cluster_points[:, 0], cluster_points[:, 1], c=[color], s=30, edgecolor="k")

    plt.title("DBSCAN Implementation")
    plt.show()

    # Results
    print("Number of Clusters:", len(set(labels)) - (1 if -1 in labels else 0))
    print("Number of Noise:", labels.count(-1))