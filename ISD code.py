import os, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
import tensorflow_addons as tfa
from tensorflow import keras
from tensorflow.keras import layers

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, roc_auc_score,
                             average_precision_score,
                             classification_report, confusion_matrix)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("TF version:", tf.__version__)
print("GPU available:", tf.config.list_physical_devices('GPU'))


DATA_PATH = ""  
LABEL_COL = "label" 
POSITIVE_LABELS = {"Malicious", "malicious", "Attack", "Botnet", "1", 1}

assert DATA_PATH and os.path.exists(DATA_PATH), "Upload and set DATA_PATH to your dataset file."

df = pd.read_csv(DATA_PATH) if DATA_PATH.endswith('.csv') else pd.read_parquet(DATA_PATH)
print("Loaded dataset:", df.shape)


num_cols = [c for c in df.columns if c != LABEL_COL and pd.api.types.is_numeric_dtype(df[c])]
assert LABEL_COL in df.columns, "Correct the LABEL_COL to match your dataset."


y_raw = df[LABEL_COL].values
if y_raw.dtype.kind in {'U','S','O'}:
    y = np.array([1 if v in POSITIVE_LABELS else 0 for v in y_raw], dtype=np.int32)
else:
    y = (y_raw.astype(int) != 0).astype(np.int32)

X = df[num_cols].astype(np.float32).values
print("Features:", X.shape, "Label distribution → botnet:", y.sum(), "/", len(y))


X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30,
                                                    random_state=SEED, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50,
                                                random_state=SEED, stratify=y_temp)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)


def to_seq(a): return np.expand_dims(a, -1)
X_train_seq, X_val_seq, X_test_seq = to_seq(X_train), to_seq(X_val), to_seq(X_test)
seq_len = X_train.shape[1]

class_weights = {
    0: len(y_train)/(2*(y_train==0).sum()),
    1: len(y_train)/(2*(y_train==1).sum())
}
print("Class weights:", class_weights)


class PositionalEncoding(layers.Layer):
    def __init__(self, d_model): super().__init__(); self.d_model = d_model
    def call(self, x):
        seq = tf.shape(x)[1]; pos = tf.cast(tf.range(seq)[:, None], tf.float32)
        i = tf.cast(tf.range(self.d_model)[None, :], tf.float32)
        rates = 1 / tf.pow(10000.0, (2*(i//2)) / tf.cast(self.d_model, tf.float32))
        angle = pos * rates
        s, c = tf.sin(angle[:, 0::2]), tf.cos(angle[:, 1::2])
        pe = tf.reshape(tf.stack([s, c], axis=-1), (seq, -1))[:, :self.d_model]
        return x + pe[None, :, :]

def transformer_encoder(x, heads=4, key_dim=32, ff_dim=128, dropout=0.1):
    attn = layers.MultiHeadAttention(num_heads=heads, key_dim=key_dim)(x, x)
    x = layers.Add()([x, attn]); x = layers.LayerNormalization(epsilon=1e-6)(x)
    ffn = keras.Sequential([layers.Dense(ff_dim, activation='gelu'),
                             layers.Dense(x.shape[-1])])
    x = layers.Add()([x, ffn(x)]); x = layers.LayerNormalization(epsilon=1e-6)(x)
    return layers.Dropout(dropout)(x)


def build_hybrid(seq_len):
    inp = layers.Input((seq_len,1))
    # CNN path
    c = layers.Conv1D(64,5,padding="same")(inp); c = layers.BatchNormalization()(c)
    c = layers.Activation("gelu")(c); c = layers.MaxPool1D(2)(c)
    c = layers.Conv1D(128,3,padding="same")(c); c = layers.BatchNormalization()(c)
    c = layers.Activation("gelu")(c); c = layers.GlobalAveragePooling1D()(c)

    # Transformer path
    t = layers.Conv1D(64,1,padding="same")(inp); t = layers.Activation("gelu")(t)
    t = PositionalEncoding(64)(t)
    t = transformer_encoder(t); t = transformer_encoder(t)
    t = layers.GlobalAveragePooling1D()(t)

    x = layers.Concatenate()([c, t])
    x = layers.Dropout(0.15)(x)
    x = layers.Dense(128, activation="gelu")(x)
    x = layers.Dropout(0.15)(x)
    out = layers.Dense(1, activation="sigmoid")(x)

    m = keras.Model(inp, out, name="HybridModel")
    m.compile(optimizer=keras.optimizers.Adam(3e-4),
              loss="binary_crossentropy",
              metrics=["accuracy", keras.metrics.AUC(name="roc_auc")])
    return m

model = build_hybrid(seq_len)
model.summary()


callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=10, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", factor=0.5, patience=5, min_lr=1e-6)
]
history = model.fit(X_train_seq, y_train,
                    validation_data=(X_val_seq, y_val),
                    epochs=60, batch_size=512,
                    class_weight=class_weights,
                    callbacks=callbacks, verbose=1)


def eval_model(name, mod, Xs, ys):
    prob = mod.predict(Xs, verbose=0).ravel()
    pred = (prob >= 0.5).astype(int)
    print(f"\n{name} → Acc: {accuracy_score(ys,pred)*100:.2f}%, ROC-AUC: {roc_auc_score(ys,prob):.4f}, PR-AUC: {average_precision_score(ys,prob):.4f}")
    print(classification_report(ys, pred, digits=4))
    return accuracy_score(ys,pred)

hybrid_acc = eval_model("Hybrid CNN+Transformer", model, X_test_seq, y_test)


def measure_latency(mod, Xs, repeats=3):
    _ = mod.predict(Xs[:512], verbose=0)
    t0 = time.time()
    for _ in range(repeats): _ = mod.predict(Xs, batch_size=2048, verbose=0)
    total = (time.time() - t0) / repeats
    print(f"Avg batch predict time: {total:.4f}s → per-sample: {total/len(Xs)*1000:.3f} ms")

measure_latency(model, X_test_seq)
scores = []


knn = KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1)
knn.fit(X_train, y_train)
knn_prob = knn.predict_proba(X_test)[:,1]
knn_pred = (knn_prob >= 0.5).astype(int)
knn_acc = accuracy_score(y_test, knn_pred)
knn_roc = roc_auc_score(y_test, knn_prob)
knn_pr  = average_precision_score(y_test, knn_prob)
scores.append(("KNN (k=5)", knn_acc, knn_roc, knn_pr))


def build_cnn_only(seq_len):
    inp = layers.Input(shape=(seq_len,1))
    x = layers.Conv1D(64,5,padding="same")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("gelu")(x)
    x = layers.MaxPool1D(2)(x)
    x = layers.Conv1D(128,3,padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("gelu")(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation="gelu")(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(3e-4),
              loss="binary_crossentropy",
              metrics=[keras.metrics.BinaryAccuracy(name="acc")])
    return m

cnn = build_cnn_only(n_features)
cnn.fit(X_train_seq, y_train, validation_data=(X_val_seq, y_val),
        epochs=40, batch_size=512, verbose=0, callbacks=[
            keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)
        ])
cnn_prob = cnn.predict(X_test_seq, verbose=0).ravel()
cnn_pred = (cnn_prob>=0.5).astype(int)
cnn_acc = accuracy_score(y_test, cnn_pred)
cnn_roc = roc_auc_score(y_test, cnn_prob)
cnn_pr  = average_precision_score(y_test, cnn_prob)
scores.append(("CNN (baseline)", cnn_acc, cnn_roc, cnn_pr))


def build_autoencoder(seq_len, latent=64):
    inp = layers.Input(shape=(seq_len,))
    x = layers.Dense(256, activation="gelu")(inp)
    x = layers.Dense(128, activation="gelu")(x)
    z = layers.Dense(latent, activation="linear")(x)
    x = layers.Dense(128, activation="gelu")(z)
    x = layers.Dense(256, activation="gelu")(x)
    out = layers.Dense(seq_len, activation="linear")(x)
    ae = keras.Model(inp, out)
    ae.compile(optimizer=keras.optimizers.Adam(3e-4), loss="mse")
    return ae

ae = build_autoencoder(n_features)

X_train_benign = X_train[y_train==0]
ae.fit(X_train_benign, X_train_benign, epochs=40, batch_size=512,
       validation_split=0.1, verbose=0,
       callbacks=[keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)])
recon = ae.predict(X_test, verbose=0)
err = np.mean((X_test - recon)**2, axis=1)
thr = np.percentile(err[y_test==0], 95) 
ae_pred = (err >= thr).astype(int)
ae_acc = accuracy_score(y_test, ae_pred)

err_scaled = (err - err.min())/(err.ptp()+1e-8)
ae_roc = roc_auc_score(y_test, err_scaled)
ae_pr  = average_precision_score(y_test, err_scaled)
scores.append(("Autoencoder", ae_acc, ae_roc, ae_pr))


def build_dnn_embed(seq_len):
    inp = layers.Input(shape=(seq_len,))
    x = layers.Dense(256, activation="gelu")(inp)
    x = layers.Dense(128, activation="gelu")(x)
    emb = layers.Dense(64, activation="linear", name="embedding")(x)
    out = layers.Dense(1, activation="sigmoid")(emb)
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(3e-4), loss="binary_crossentropy", metrics=["acc"])
    return m

dnn = build_dnn_embed(n_features)
dnn.fit(X_train, y_train, validation_data=(X_val, y_val),
        epochs=30, batch_size=512, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])

embed_model = keras.Model(dnn.input, dnn.get_layer("embedding").output)
Z_train = embed_model.predict(X_train, verbose=0)
Z_test  = embed_model.predict(X_test,  verbose=0)

dt = DecisionTreeClassifier(max_depth=10, random_state=SEED)
dt.fit(Z_train, y_train)
dt_pred = dt.predict(Z_test)

try:
    dt_prob = dt.predict_proba(Z_test)[:,1]
except:
    dt_prob = dt_pred.astype(float)
dt_acc = accuracy_score(y_test, dt_pred)
dt_roc = roc_auc_score(y_test, dt_prob)
dt_pr  = average_precision_score(y_test, dt_prob)
scores.append(("DNN-DT", dt_acc, dt_roc, dt_pr))


scores.append(("Hybrid CNN+Transformer (proposed)", hybrid_metrics["acc"], hybrid_metrics["roc"], hybrid_metrics["pr"]))


summary_df = pd.DataFrame(scores, columns=["Model","Accuracy","ROC_AUC","PR_AUC"])
summary_df = summary_df.sort_values(by="Accuracy", ascending=False).reset_index(drop=True)
print("\n=== Summary ===")
print(summary_df.to_string(index=False))


plt.figure(figsize=(5,4))
cm = hybrid_metrics["cm"]
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix — Hybrid CNN+Transformer")
plt.xlabel("Predicted"); plt.ylabel("True")
plt.tight_layout()
plt.show()


def plot_history(h):
    plt.figure()
    plt.plot(h.history["acc"], label="train_acc")
    plt.plot(h.history["val_acc"], label="val_acc")
    plt.title("Accuracy")
    plt.legend(); plt.xlabel("Epoch"); plt.ylabel("Acc")
    plt.show()

    plt.figure()
    plt.plot(h.history["loss"], label="train_loss")
    plt.plot(h.history["val_loss"], label="val_loss")
    plt.title("Loss")
    plt.legend(); plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.show()

plot_history(history)


