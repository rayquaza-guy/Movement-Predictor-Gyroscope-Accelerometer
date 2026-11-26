from har_data import get_data

X_train, y_train, X_val, y_val, X_test, y_test, mean, std = get_data()

print("Train:", X_train.shape, "Val:", X_val.shape, "Test:", X_test.shape)
print("Train mean per channel:", X_train.mean(axis=(0, 1)).round(3))
print("Train std per channel: ", X_train.std(axis=(0, 1)).round(3))