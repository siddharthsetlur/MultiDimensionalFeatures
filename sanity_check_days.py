"""
Simple sanity check: Visualize the 'days of week' cluster decoder vectors
to see if they form a circle
"""

import sys
sys.path.append('sae_multid_feature_discovery')

from sae_multid_feature_discovery.utils import get_sae
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import numpy as np

# Load GPT-2 layer 7 SAE
print("Loading SAE...")
sae = get_sae(device="cpu", model_name="gpt-2", layer=7)

# Get decoder matrix X (this is the full point cloud)
X = sae.W_dec.cpu().numpy()  # Shape: [24576, 768]
print(f"Decoder matrix shape: {X.shape}")

# Days of week cluster (from README)
c_days = [2592, 4445, 4663, 4733, 6531, 8179, 9566, 20927, 24185]
print(f"Cluster size: {len(c_days)}")

# Extract C = decoder vectors for this cluster
C = X[c_days, :]  # Shape: [9, 768]
print(f"Cluster decoder vectors shape: {C.shape}")

# Check average pairwise cosine similarity (should be ~0.63 per README)
similarities = []
for i in range(len(c_days)):
    for j in range(i+1, len(c_days)):
        cos_sim = np.dot(C[i], C[j]) / (np.linalg.norm(C[i]) * np.linalg.norm(C[j]))
        similarities.append(cos_sim)
avg_sim = np.mean(similarities)
print(f"Average pairwise cosine similarity: {avg_sim:.3f} (expected ~0.63)")

# Do PCA on just these 9 decoder vectors
pca = PCA(n_components=min(5, len(c_days)))
C_pca = pca.fit_transform(C)  # Shape: [9, 5]

print(f"\nPCA explained variance ratios:")
for i, var in enumerate(pca.explained_variance_ratio_[:5]):
    print(f"  PC{i+1}: {var:.3f}")

# Plot the 9 decoder vectors in 2D PCA space
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Plot PC1 vs PC2
axes[0].scatter(C_pca[:, 0], C_pca[:, 1], s=100, c='blue', alpha=0.6)
for i, idx in enumerate(c_days):
    axes[0].annotate(f'{idx}', (C_pca[i, 0], C_pca[i, 1]), fontsize=8)
axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} var)')
axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var)')
axes[0].set_title('Days of Week Cluster: PC1 vs PC2')
axes[0].grid(True, alpha=0.3)

# Plot PC2 vs PC3
axes[1].scatter(C_pca[:, 1], C_pca[:, 2], s=100, c='green', alpha=0.6)
for i, idx in enumerate(c_days):
    axes[1].annotate(f'{idx}', (C_pca[i, 1], C_pca[i, 2]), fontsize=8)
axes[1].set_xlabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var)')
axes[1].set_ylabel(f'PC3 ({pca.explained_variance_ratio_[2]:.1%} var)')
axes[1].set_title('Days of Week Cluster: PC2 vs PC3')
axes[1].grid(True, alpha=0.3)

# Plot PC3 vs PC4
axes[2].scatter(C_pca[:, 2], C_pca[:, 3], s=100, c='red', alpha=0.6)
for i, idx in enumerate(c_days):
    axes[2].annotate(f'{idx}', (C_pca[i, 2], C_pca[i, 3]), fontsize=8)
axes[2].set_xlabel(f'PC3 ({pca.explained_variance_ratio_[2]:.1%} var)')
axes[2].set_ylabel(f'PC4 ({pca.explained_variance_ratio_[3]:.1%} var)')
axes[2].set_title('Days of Week Cluster: PC3 vs PC4')
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('days_cluster_sanity_check.png', dpi=150, bbox_inches='tight')
print("\nPlot saved as 'days_cluster_sanity_check.png'")
plt.show()

# Optional: Compute X_C (projection of ALL decoder vectors onto the cluster subspace)
print("\n" + "="*60)
print("Computing X_C (projection of all 24576 vectors onto cluster subspace)...")
print("="*60)

# Project X onto span(C)
# X_C = X @ C.T @ (C @ C.T)^{-1} @ C
CCT = C @ C.T  # [9, 9]
CCT_inv = np.linalg.pinv(CCT)  # Pseudo-inverse
X_C = X @ C.T @ CCT_inv @ C  # [24576, 768]

print(f"X_C shape: {X_C.shape}")

# PCA on X_C
pca_full = PCA(n_components=5)
X_C_pca = pca_full.fit_transform(X_C)  # [24576, 5]

print(f"\nPCA on X_C explained variance ratios:")
for i, var in enumerate(pca_full.explained_variance_ratio_[:5]):
    print(f"  PC{i+1}: {var:.3f}")

# Plot first 2 PCs of X_C
fig2, ax = plt.subplots(1, 1, figsize=(8, 8))
ax.scatter(X_C_pca[:, 0], X_C_pca[:, 1], s=1, alpha=0.3, c='gray')

# Highlight the cluster points themselves
cluster_projections = X_C[c_days, :]
cluster_pca = pca_full.transform(cluster_projections)
ax.scatter(cluster_pca[:, 0], cluster_pca[:, 1], s=100, c='red',
           alpha=0.8, edgecolors='black', linewidths=2, label='Cluster neurons')

ax.set_xlabel(f'PC1 ({pca_full.explained_variance_ratio_[0]:.1%} var)')
ax.set_ylabel(f'PC2 ({pca_full.explained_variance_ratio_[1]:.1%} var)')
ax.set_title('All decoder vectors projected onto "days of week" subspace')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('X_C_projection.png', dpi=150, bbox_inches='tight')
print("\nProjection plot saved as 'X_C_projection.png'")
plt.show()
