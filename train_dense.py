from tensorflow import keras
from har_data import get_data

X_train, y_train, X_val, y_val, X_test, y_test, mean, std = get_data()

model = keras.Sequential([
    keras.layers.Input(shape=(128, 9)),
    keras.layers.Flatten(),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(6, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=64,
)
import numpy as np
from sklearn.metrics import confusion_matrix
from har_data import LABELS

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print("Test accuracy:", round(test_acc, 4))

pred = np.argmax(model.predict(X_test), axis=1)  # pick the biggest probability
cm = confusion_matrix(y_test, pred)
print(LABELS)
print(cm)