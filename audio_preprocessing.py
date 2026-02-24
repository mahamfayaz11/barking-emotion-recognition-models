import os
import pandas as pd
import librosa
import librosa.display
import numpy as np
from matplotlib import pyplot as plt
from random import randint

# -----------------------------
# Paths
# -----------------------------
CSV_FILE = 'data/dataset_2.csv'
CUT_AUDIO_PATH = 'data/audioset_audios'
SPEC_PATH = 'data/spectrograms'
os.makedirs(SPEC_PATH, exist_ok=True)

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv(CSV_FILE)
df = df.dropna(subset=['ytid', 'start', 'stop'])

# Convert start/stop to int to match cut filenames
df['start'] = df['start'].astype(float).astype(int)
df['stop'] = df['stop'].astype(float).astype(int)
df = df[df['start'] < df['stop']]

print(f"🧮 Total valid rows: {len(df)}")

# -----------------------------
# Load audio
# -----------------------------
def load_audio(file_path, target_sample_length=None):
    try:
        y, sr = librosa.load(file_path, sr=None)  # keep original sample rate
        # Only pad if target length is given and audio is shorter
        if target_sample_length is not None and len(y) < target_sample_length:
            y = librosa.util.pad_center(y, size=target_sample_length)
        return y, sr
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None, None

# -----------------------------
# Generate spectrograms
# -----------------------------
def generate_spectrogram(file_path, target_sample_length=None):
    y, sr = load_audio(file_path, target_sample_length)
    if y is None:
        return None
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    return D

def generate_mel_spectrogram(file_path, target_sample_length=None):
    y, sr = load_audio(file_path, target_sample_length)
    if y is None:
        return None
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=256)
    S_db = librosa.amplitude_to_db(S, ref=np.max)
    return S_db

# -----------------------------
# Frequency masking augmentation
# -----------------------------
def random_frequency_mask(spectrogram, n_freq_masks=1, freq_mask_max_width=10):
    spec_copy = spectrogram.copy()
    for _ in range(n_freq_masks):
        mask_width = randint(1, freq_mask_max_width)
        mask_start = randint(0, spectrogram.shape[0] - mask_width)
        spec_copy[mask_start:mask_start + mask_width, :] = 0
    return spec_copy

# -----------------------------
# Save spectrograms
# -----------------------------
def save_spectrograms(video_id, start, stop, label='unknown'):
    cut_file = os.path.join(CUT_AUDIO_PATH, f"{video_id}_{start}_{stop}_cut.mp3")

    if not os.path.isfile(cut_file):
        print(f"⚠ File not found: {cut_file}, skipping")
        return

    # Generate spectrograms
    spec = generate_spectrogram(cut_file)
    mel_spec = generate_mel_spectrogram(cut_file)

    if spec is not None:
        fig, ax = plt.subplots(figsize=(10, 5))
        img = librosa.display.specshow(spec, x_axis='time', y_axis='log', ax=ax)
        ax.set_title(f"Spectrogram {video_id} ({label})", fontsize=16)
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
        plt.savefig(os.path.join(SPEC_PATH, f"{video_id}_{start}_{stop}_{label}_spec.png"))
        plt.close(fig)

    if mel_spec is not None:
        fig, ax = plt.subplots(figsize=(10, 5))
        img = librosa.display.specshow(mel_spec, x_axis='time', y_axis='log', ax=ax)
        ax.set_title(f"Mel-Spectrogram {video_id} ({label})", fontsize=16)
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
        plt.savefig(os.path.join(SPEC_PATH, f"{video_id}_{start}_{stop}_{label}_mel-spec.png"))
        plt.close(fig)

    print(f"✅ Spectrograms saved for {video_id}_{start}_{stop}")

# -----------------------------
# Process dataset
# -----------------------------
for idx, row in df.iterrows():
    vid = str(row['ytid']).strip()
    start = int(row['start'])
    stop = int(row['stop'])
    label = str(row.get('label', 'unknown'))

    save_spectrograms(vid, start, stop, label)

print("\n✅ All preprocessing done successfully!")
print(f"🔹 Check your spectrogram images in folder: {SPEC_PATH}")
