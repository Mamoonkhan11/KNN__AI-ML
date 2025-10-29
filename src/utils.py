# Utility functions module

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

def Plot_decision_boundary(model, X, y, out_path):
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    # Define boundaries
    h = .02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    # Train another model with only 2 features
    from sklearn.neighbors import KNeighborsClassifier
    temp_model = KNeighborsClassifier(n_neighbors=model.n_neighbors)
    temp_model.fit(X[:, :2], y)
    
    Z = temp_model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8,6))
    cmap_light = ListedColormap(["#B77C7C", '#AAFFAA', '#AAAAFF'])
    cmap_bold = ListedColormap(["#801515", "#115711", '#0000FF'])
    plt.contourf(xx, yy, Z, alpha=0.4, cmap=cmap_light)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap_bold, edgecolor='k', s=40)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("Decision Boundary (First 2 Features)")
    plt.savefig(out_path)
    plt.close()