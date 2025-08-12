import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

# --- 1. Data Preparation ---
# Buat dataset sederhana, binary classification
X, y = make_classification(
    n_samples=1000,
    n_features=2,
    n_informative=2,
    n_redundant=0,
    n_clusters_per_class=1,
    random_state=42
)

# Split train-test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Standardisasi fitur
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --- 2. Model Architecture ---
model = keras.Sequential([
    layers.Dense(16, activation='relu', input_shape=(2,)),
    layers.Dense(8, activation='relu'),  # Layer tambahan sesuai PR
    layers.Dense(1, activation='sigmoid')
])

# --- 3. Compile Model ---
model.compile(
    optimizer='sgd',  # diubah dari 'adam' ke 'sgd'
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# --- 4. Train Model ---
history = model.fit(
    X_train, y_train,
    epochs=100,   # diubah dari 50 ke 100
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# --- 5. Evaluate Model ---
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {test_acc:.4f}")
