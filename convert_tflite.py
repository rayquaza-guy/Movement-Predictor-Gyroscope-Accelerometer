import os
import numpy as np
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter
from tensorflow import keras
from har_data import get_data


_, _, _, _, X_test, y_test, _, _ = get_data()
model = keras.models.load_model("cnn_lstm.keras")


def build(batch_size=None):
    return keras.Sequential([
        keras.layers.Input(shape=(128, 9), batch_size=batch_size),
        keras.layers.Conv1D(32, kernel_size=5, activation="relu"),
        keras.layers.MaxPooling1D(2),
        keras.layers.Conv1D(64, kernel_size=5, activation="relu"),
        keras.layers.MaxPooling1D(2),
        keras.layers.LSTM(64),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(6, activation="softmax"),
    ])


fixed = build(batch_size=1)
fixed.set_weights(model.get_weights())   # same trained weights, fixed batch size

# 1. plain conversion (weights still 32-bit)
conv = tf.lite.TFLiteConverter.from_keras_model(fixed)
open("model_float.tflite", "wb").write(conv.convert())

# 2. quantized conversion (weights become 8-bit)
conv = tf.lite.TFLiteConverter.from_keras_model(fixed)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
open("model_quant.tflite", "wb").write(conv.convert())

def tflite_accuracy(path):
    interp = Interpreter(model_path=path)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]["index"]
    out = interp.get_output_details()[0]["index"]
    correct = 0
    for x, y in zip(X_test, y_test):
        interp.set_tensor(inp, x[np.newaxis].astype(np.float32))
        interp.invoke()
        correct += int(np.argmax(interp.get_tensor(out)) == y)
    return correct / len(y_test)


for name in ["cnn_lstm.keras", "model_float.tflite", "model_quant.tflite"]:
    print(name, round(os.path.getsize(name) / 1024, 1), "KB")

print("float32 TFLite accuracy:", round(tflite_accuracy("model_float.tflite"), 4))
print("quantized accuracy:     ", round(tflite_accuracy("model_quant.tflite"), 4))