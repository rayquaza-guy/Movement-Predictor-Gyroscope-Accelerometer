import numpy as np
from tensorflow import keras
from sklearn.metrics import confusion_matrix
from har_data import get_data, LABELS

X_train, y_train, X_val, y_val, X_test, y_test, mean, std = get_data()

model = keras.Sequential([
    keras.layers.Input(shape=(128, 9)),
    keras.layers.Conv1D(32, kernel_size=5, activation="relu"),
    keras.layers.MaxPooling1D(2),
    keras.layers.Conv1D(64, kernel_size=5, activation="relu"),
    keras.layers.MaxPooling1D(2),
    keras.layers.LSTM(64),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(6, activation="softmax"),
])

model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.summary()

model.fit(X_train, y_train,
          validation_data=(X_val, y_val),
          epochs=20, batch_size=64)

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print("Test accuracy:", round(test_acc, 4))

pred = np.argmax(model.predict(X_test), axis=1)
print(LABELS)
print(confusion_matrix(y_test, pred))

model.save("cnn_lstm.keras")   # we'll need this for the edge step later