import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

labels = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Laying"]

dense = np.array([[441,6,24,18,7,0],[13,432,19,5,2,0],[6,4,387,10,13,0],
                  [0,19,0,405,62,5],[1,2,0,84,445,0],[0,18,0,0,0,519]])
cnn_lstm = np.array([[481,4,11,0,0,0],[5,441,24,1,0,0],[0,1,419,0,0,0],
                     [0,4,0,403,84,0],[0,0,0,81,451,0],[0,27,0,0,0,510]])

# Confusion matrices side by side
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
for a, cm, title in zip(ax, [dense, cnn_lstm],
                        ["Dense baseline (89.2%)", "CNN-LSTM (91.8%)"]):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels,
                yticklabels=labels, ax=a, cbar=False)
    a.set_title(title); a.set_xlabel("Predicted"); a.set_ylabel("True")
plt.tight_layout(); plt.savefig("confusion_matrices.png", dpi=150); plt.close()

# Accuracy and size comparison
names = ["Dense", "CNN-LSTM", "CNN-LSTM\nquantized"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].bar(names, [89.2, 91.8, 91.8], color=["#888", "#028090", "#02C39A"])
ax[0].set_ylim(80, 95); ax[0].set_title("Test accuracy (%)")
ax[1].bar(names, [290, 187.4, 64.5], color=["#888", "#028090", "#02C39A"])
ax[1].set_title("Model size (KB)")
plt.tight_layout(); plt.savefig("model_comparison.png", dpi=150); plt.close()
print("saved")