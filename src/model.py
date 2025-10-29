# Create module for evaluation metrics

from sklearn.neighbors import KNeighborsClassifier

def Train_knn(X_train, y_train, k=5):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    return model