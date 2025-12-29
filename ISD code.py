import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import time, random

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score,
    roc_auc_score
)


SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

df = pd.read_csv("dataset/iot23_combined.csv")
df = df.drop(columns=["Unnamed: 0", "id.orig_h"])

def map_label(label):
    if "Benign" in label:
        return "Benign"
    elif "PortScan" in label:
        return "PortScan"
    elif "DDoS" in label:
        return "DDoS"
    elif "C&C" in label or "Torii" in label or "Mirai" in label:
        return "Botnet"
    else:
        return "OtherAttack"

df["label"] = df["label"].apply(map_label)

MAX_SAMPLES = 300_000
df = df.groupby("label", group_keys=False).apply(
    lambda x: x.sample(
        min(len(x), MAX_SAMPLES // df["label"].nunique()),
        random_state=SEED
    )
).reset_index(drop=True)

X = df.drop(columns=["label"])
y = df["label"]

scaler = StandardScaler()
X = scaler.fit_transform(X).astype(np.float32)

le = LabelEncoder()
y = le.fit_transform(y)

NUM_CLASSES = len(le.classes_)

SEQ_LEN = 20   

def create_sequences(X, y, seq_len):
    Xs, ys = [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i:i+seq_len])
        ys.append(y[i+seq_len])
    return np.array(Xs), np.array(ys)

X_seq, y_seq = create_sequences(X, y, SEQ_LEN)

X_train, X_test, y_train, y_test = train_test_split(
    X_seq, y_seq,
    test_size=0.2,
    stratify=y_seq,
    random_state=SEED
)

def focal_loss(alpha=0.25, gamma=2.0):
    def loss(y_true, y_pred):
        y_true = tf.one_hot(tf.cast(y_true, tf.int32), depth=NUM_CLASSES)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
        ce = -y_true * tf.math.log(y_pred)
        weight = alpha * tf.pow(1 - y_pred, gamma)
        return tf.reduce_sum(weight * ce, axis=1)
    return loss

input_layer = tf.keras.Input(shape=(SEQ_LEN, X_train.shape[2]))

cnn = tf.keras.layers.Conv1D(64, 3, activation="relu")(input_layer)
cnn = tf.keras.layers.MaxPooling1D()(cnn)
cnn = tf.keras.layers.Flatten()(cnn)

attn = tf.keras.layers.MultiHeadAttention(
    num_heads=4, key_dim=32
)(input_layer, input_layer)
attn = tf.keras.layers.LayerNormalization()(attn)
attn = tf.keras.layers.GlobalAveragePooling1D()(attn)


fusion = tf.keras.layers.Concatenate()([cnn, attn])
fusion = tf.keras.layers.Dense(128, activation="relu")(fusion)
fusion = tf.keras.layers.Dropout(0.25)(fusion)  

output = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(fusion)

model = tf.keras.Model(inputs=input_layer, outputs=output)

model.compile(
    optimizer="adam",
    loss=focal_loss(alpha=0.25, gamma=2.0),
    metrics=["accuracy"]
)

model.summary()

history = model.fit(
    X_train, y_train,
    validation_split=0.1,
    epochs=20,
    batch_size=256,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            patience=3, restore_best_weights=True
        )
    ],
    verbose=1
)

y_pred_prob = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_prob, axis=1)

accuracy = accuracy_score(y_test, y_pred)
sensitivity = recall_score(y_test, y_pred, average="macro", zero_division=0)
ppv = precision_score(y_test, y_pred, average="macro", zero_division=0)

y_test_oh = tf.keras.utils.to_categorical(y_test)
auc = roc_auc_score(y_test_oh, y_pred_prob, multi_class="ovr")

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7,6))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=le.classes_,
    yticklabels=le.classes_
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

start = time.time()
_ = model.predict(X_test[:2000], verbose=0)
end = time.time()
time_to_capture = (end - start) / 2000

print("\n================ FINAL RESULTS ================")
print(f"Accuracy                    : {accuracy:.4f}")
print(f"Sensitivity (Recall)        : {sensitivity:.4f}")
print(f"Positive Predictive Value   : {ppv:.4f}")
print(f"Multi-class AUC (OvR)       : {auc:.4f}")
print(f"Time to Capture (sec/sample): {time_to_capture:.6f}")
print("==========================================================")

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=le.classes_,
    zero_division=0
))



