import os

AUDIO_DIR = "data/audioset_audios"

for file in os.listdir(AUDIO_DIR):
    file_path = os.path.join(AUDIO_DIR, file)

    if os.path.isfile(file_path) and "." not in file:
        new_name = file + ".mp3"
        os.rename(file_path, os.path.join(AUDIO_DIR, new_name))
        print(f"Renamed: {file} → {new_name}")

print("✅ All extensions fixed")
