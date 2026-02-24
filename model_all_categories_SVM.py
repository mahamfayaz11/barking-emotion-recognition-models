import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

from audio_preprocessing import generate_spectrogram

# ===============================
# 1. Load Dataset
# ===============================
df = pd.read_csv('data/dataset.csv')

# Keep only required classes
df = df[df.label.isin(['Playfulness', 'Aggressiveness'])]

# ===============================
# 2. Generate Spectrograms
# ===============================
def load_spec(row):
    path = f"data/audioset_audios/{row['ytid']}_{int(row['start'])}_{int(row['stop'])}_cut.mp3"
    return generate_spectrogram(path)

df['spectrogram'] = df.apply(load_spec, axis=1)

print(f"{df['spectrogram'].isna().sum()} files missing")

df = df.dropna(subset=['spectrogram'])

# ===============================
# 3. FIX: Make spectrograms same size
# ===============================
MAX_TIME_STEPS = 128   # 👈 FIXED WIDTH

def fix_shape(spec):
    if spec.shape[1] < MAX_TIME_STEPS:
        pad_width = MAX_TIME_STEPS - spec.shape[1]
        spec = np.pad(spec, ((0, 0), (0, pad_width)), mode='constant')
    else:
        spec = spec[:, :MAX_TIME_STEPS]
    return spec

df['spectrogram'] = df['spectrogram'].apply(fix_shape)

# ===============================
# 4. Prepare X and y
# ===============================
X = np.array(df['spectrogram'].tolist())
X = X.reshape(X.shape[0], -1)  # flatten for SVM

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df['label'])

# ===============================
# 5. Train / Test Split
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Train samples: {X_train.shape[0]}")
print(f"Test samples: {X_test.shape[0]}")

# ===============================
# 6. SVM + GridSearch
# ===============================
svm = SVC()

param_grid = {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 'auto']
}

grid = GridSearchCV(
    svm,
    param_grid,
    scoring='accuracy',
    cv=3,
    verbose=10
)

grid.fit(X_train, y_train)

best_model = grid.best_estimator_

print("Best Params:", grid.best_params_)

# ===============================
# 7. Evaluation
# ===============================
y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)

plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()
