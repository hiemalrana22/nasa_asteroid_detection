import os
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

try:
    import umap
    HAS_UMAP = True
except Exception:
    HAS_UMAP = False

from src.utils import ensure_dir


def dimensionality_reduction(X: pd.DataFrame, y: pd.Series, out_dir: str) -> None:
    ensure_dir(out_dir)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=42)
    Xp = pca.fit_transform(Xs)
    plt.figure(figsize=(7, 6))
    plt.scatter(Xp[:, 0], Xp[:, 1], c=y, cmap="coolwarm", alpha=0.6)
    plt.title("PCA (2D) - Asteroid Clusters")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pca_clusters.png"))
    plt.close()

    if HAS_UMAP:
        reducer = umap.UMAP(n_components=2, random_state=42)
        # Sample if too large
        if Xs.shape[0] > 10000:
            idx = np.random.choice(Xs.shape[0], 10000, replace=False)
            Xs_sample = Xs[idx]
            y_sample = y.iloc[idx]
        else:
            Xs_sample = Xs
            y_sample = y
            
        Xu = reducer.fit_transform(Xs_sample)
        plt.figure(figsize=(7, 6))
        plt.scatter(Xu[:, 0], Xu[:, 1], c=y_sample, cmap="coolwarm", alpha=0.6)
        plt.title("UMAP (2D) - Asteroid Clusters")
        plt.xlabel("UMAP-1")
        plt.ylabel("UMAP-2")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "umap_clusters.png"))
        plt.close()