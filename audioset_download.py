# =====================================
# Stable YouTube Audio Download + Cut with Node.js Runtime
# =====================================

import os
import pandas as pd
import yt_dlp
from pydub import AudioSegment

# ===============================
# 1. Paths
# ===============================
csv_file_path = 'data/dataset_2.csv'
base_output_path = 'data/audioset_audios'
full_audio_path = os.path.join(base_output_path, 'full_video')

os.makedirs(full_audio_path, exist_ok=True)
os.makedirs(base_output_path, exist_ok=True)

# ===============================
# 2. Load dataset
# ===============================
df = pd.read_csv(csv_file_path)

# 🔥 Remove NaN / invalid rows
df = df.dropna(subset=['ytid', 'start', 'stop'])

# Convert safely to int
df['start'] = df['start'].astype(float).astype(int)
df['stop'] = df['stop'].astype(float).astype(int)

# Keep only valid time ranges
df = df[df['start'] < df['stop']]

print("✅ Clean dataset loaded!")
print(df.head())
print(f"🧮 Total valid rows: {len(df)}")

# ===============================
# 3. Download audio with Node.js runtime
# ===============================
def download_audio(video_id):

    final_mp3 = os.path.join(full_audio_path, f"{video_id}.mp3")

    if os.path.isfile(final_mp3) and os.path.getsize(final_mp3) > 10000:
        print(f"⏭ Already downloaded: {video_id}")
        return

    url = f"https://www.youtube.com/watch?v={video_id}"
    outtmpl = os.path.join(full_audio_path, "%(id)s.%(ext)s")

    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': outtmpl,
        'noplaylist': True,
        'quiet': True,
        'no_warnings': True,
        'js_runtimes': {'C:\Program Files\nodejs\node.exe': {}},  # ✅ Correct format
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        print(f"✅ Downloaded: {video_id}")
    except Exception as e:
        print(f"❌ Download failed {video_id}: {e}")

# ===============================
# 4. Cut audio
# ===============================
def cut_audio(video_id, start, stop):

    input_mp3 = os.path.join(full_audio_path, f"{video_id}.mp3")
    output_mp3 = os.path.join(
        base_output_path,
        f"{video_id}_{start}_{stop}_cut.mp3"
    )

    if not os.path.isfile(input_mp3):
        print(f"⚠ Missing full audio: {video_id}")
        return

    if os.path.isfile(output_mp3):
        print(f"⏭ Already cut: {output_mp3}")
        return

    try:
        audio = AudioSegment.from_file(input_mp3, format="mp3")
        cut = audio[start * 1000:stop * 1000]
        cut.export(output_mp3, format="mp3")
        print(f"✂ Cut saved: {output_mp3}")
    except Exception as e:
        print(f"❌ Cut failed {video_id}: {e}")

# ===============================
# 5. Process rows
# ===============================
def process_row(row):
    video_id = str(row['ytid']).strip()
    start = int(row['start'])
    stop = int(row['stop'])
    download_audio(video_id)
    cut_audio(video_id, start, stop)

# ===============================
# 6. Main
# ===============================
if __name__ == "__main__":
    print("\n🚀 Starting processing...\n")
    df.apply(process_row, axis=1)
    print("\n✅ DONE — All valid audio processed!")
