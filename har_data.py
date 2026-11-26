import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = "data/UCI HAR Dataset/"
SIGNALS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
LABELS = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Laying"]


def load_split(split):
    arrays = []
    for s in SIGNALS:
        path = f"{BASE}{split}/Inertial Signals/{s}_{split}.txt"
        arrays.append(pd.read_csv(path, sep=r"\s+", header=None).values)
    X = np.stack(arrays, axis=-1)  # (samples, 128, 9)
    y = pd.read_csv(f"{BASE}{split}/y_{split}.txt", header=None).values.ravel() - 1
    return X, y


def get_data():
    X_train, y_train = load_split("train")
    X_test, y_test = load_split("test")

    # 80/20 train/validation split (stratified keeps class ratios equal)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
    )

    # Standardize per channel, using TRAIN statistics only
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    return X_train, y_train, X_val, y_val, X_test, y_test, mean, std