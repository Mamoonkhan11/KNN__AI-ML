# Main script to run KNN on Iris dataset with different K values

from src.data_loader import Load_data
from src.model import Train_knn
from src.evaluate import Evaluate_model
from src.utils import Plot_decision_boundary
import matplotlib.pyplot as plt

def main():
    print("\n Loading Iris dataset...\n")

    X_train, X_test, y_train, y_test = Load_data(file_path="Data/Iris.csv")

    print("\n Training and evaluating models with different K values...\n")
    accuracies = []
    k_values = range(1, 21)

    for k in k_values:
        model = Train_knn(X_train, y_train, k)
        acc = Evaluate_model(model, X_test, y_test)
        accuracies.append(acc)
        print(f"K={k}, Accuracy={acc:.3f}")

    # Plot accuracy vs K
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, accuracies, marker='o', linestyle='-')
    plt.title("KNN Accuracy vs Number of Neighbors (K)")
    plt.xlabel("Number of Neighbors (K)")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.savefig("Outputs/accuracy_vs_k.png")
    plt.close()

    best_k = k_values[accuracies.index(max(accuracies))]
    print(f"\n Best K = {best_k} with Accuracy = {max(accuracies):.3f}\n")

    best_model = Train_knn(X_train, y_train, best_k)

    print("\n Plotting decision boundary...\n")
    Plot_decision_boundary(best_model, X_train, y_train, out_path="Outputs/decision_boundary.png")

    print("\n Training complete! Check the 'outputs/' folder for results.\n")

if __name__ == "__main__":
    main()
