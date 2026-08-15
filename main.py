import os
import sys
import re
import gc
import json
import shutil
import logging
import subprocess
import yt_dlp
import imageio_ffmpeg
from faster_whisper import WhisperModel, BatchedInferencePipeline

# Suppress Hugging Face warning messages
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

# ==============================================================================
# CONFIGURATION & ENVIRONMENT SETUP
# ==============================================================================

# 1. Setup NVIDIA CUDA / cuDNN paths if installed via pip
site_packages = os.path.join(sys.prefix, "Lib", "site-packages")
cublas_path = os.path.join(site_packages, "nvidia", "cublas", "bin")
cudnn_path = os.path.join(site_packages, "nvidia", "cudnn", "bin")

if os.path.exists(cublas_path):
    os.environ["PATH"] = cublas_path + os.pathsep + os.environ["PATH"]
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(cublas_path)

if os.path.exists(cudnn_path):
    os.environ["PATH"] = cudnn_path + os.pathsep + os.environ["PATH"]
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(cudnn_path)

# 2. Setup FFmpeg binary executable
ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
if not os.path.exists("ffmpeg.exe"):
    shutil.copy(ffmpeg_path, "ffmpeg.exe")

os.environ["PATH"] = os.getcwd() + os.pathsep + os.environ.get("PATH", "")

# 3. Output directory setup
OUTPUT_DIR = os.path.join("downloadable_shorts")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 4. Input Configuration
YOUTUBE_URL = input("🔗 Paste the YouTube video link here: ").strip()

# AI Provider Configuration
AI_PROVIDER = "gemini" 
API_KEY = os.getenv("GEMINI_API_KEY", "AQ.Ab8RN6KLjVzaXs5e0-aZFxZl0GBRu2aKNipReTQ_aPXjHEAhag")

# Target Output Resolution ("4k" or "1080p")
TARGET_RESOLUTION = "1080p"  # "4k" = 2160x3840 | "1080p" = 1080x1920

# Check PyTorch / GPU availability
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE_TYPE = "float16" if DEVICE == "cuda" else "int8"
print(f"⚙️ Running on device: {DEVICE.upper()} ({COMPUTE_TYPE})")

# ==============================================================================
# STEP 1: HIGH-RES VIDEO DOWNLOAD WITH CACHING & DYNAMIC TITLE
# ==============================================================================
print("\n🔍 Step 1: Fetching video metadata...")

ydl_opts_meta = {
    'quiet': True,
    'no_warnings': True,
    'extractor_args': {'youtube': {'player_client': ['android', 'web']}}
}

with yt_dlp.YoutubeDL(ydl_opts_meta) as ydl:
    info_dict = ydl.extract_info(YOUTUBE_URL, download=False)
    raw_title = info_dict.get('title', 'source_video')

# Clean title for safe Windows/Linux filenames
safe_title = re.sub(r'[\\/*?:"<>|]', "", raw_title)
source_filename = f"{safe_title}.mp4"

print(f"🎬 Target Video Title: '{safe_title}'")

if os.path.exists(source_filename) and os.path.getsize(source_filename) > 1024 * 1024:
    print(f"⚡ Video '{source_filename}' already exists locally. Skipping download!")
else:
    print(f"📥 Downloading '{safe_title}' in maximum resolution...")
    format_option = 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]' if TARGET_RESOLUTION.lower() == "4k" else 'bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]'
    ydl_opts_download = {
        'format': format_option,
        'outtmpl': source_filename,
        'overwrites': True,
        'extractor_args': {'youtube': {'player_client': ['android', 'web']}}
    }

    with yt_dlp.YoutubeDL(ydl_opts_download) as ydl:
        ydl.download([YOUTUBE_URL])

# ==============================================================================
# STEP 2: FAST WORD-LEVEL TIMESTAMPS (faster-whisper Multilingual)
# ==============================================================================
print("\n🎙️ Step 2: Extracting word-level timestamps...")

# Pre-extract lightweight mono WAV audio file to speed up Whisper processing
subprocess.run([
    "ffmpeg", "-y", "-i", source_filename,
    "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
    "temp_audio.wav"
], check=True)

try:
    print("⏳ Loading Whisper model ('medium' multilingual) into memory...")
    model = WhisperModel("medium", device=DEVICE, compute_type=COMPUTE_TYPE, cpu_threads=os.cpu_count())
    batched_model = BatchedInferencePipeline(model=model)

    print("⚡ Transcribing audio with word timestamps...")
    segments, info = batched_model.transcribe(
        "temp_audio.wav", 
        batch_size=8, 
        vad_filter=True, 
        word_timestamps=True,
        task="transcribe"
    )

    if hasattr(info, "language"):
        print(f"🌐 Auto-detected spoken language: '{info.language}' (probability: {getattr(info, 'language_probability', 1.0):.2f})")

    segments_data = []
    for i, seg in enumerate(segments):
        print(f"  --> Transcribed chunk {i+1} [{seg.start:.1f}s - {seg.end:.1f}s]: {seg.text[:40]}...")
        words_list = []
        for w in (seg.words or []):
            words_list.append({
                "word": w.word,
                "start": w.start,
                "end": w.end,
                "probability": w.probability
            })
        segments_data.append({
            "start": seg.start,
            "end": seg.end,
            "text": seg.text,
            "words": words_list
        })

    print(f"✅ Extracted timestamps across {len(segments_data)} segments!")
finally:
    # Cleanup temporary audio file safely
    if os.path.exists("temp_audio.wav"):
        os.remove("temp_audio.wav")
    del batched_model
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("🧹 Cleared GPU VRAM cache!")

# ==============================================================================
# STEP 3: ADVANCED AI CLIP SELECTION (Gemini API)
# ==============================================================================
print(f"\n🧠 Step 3: Analyzing transcript with {AI_PROVIDER.upper()} API...")

transcript_text = ""
for seg in segments_data:
    transcript_text += f"[{seg['start']:.1f}s - {seg['end']:.1f}s]: {seg['text']}\n"

prompt = f"""
You are an expert video editor and viral content strategist.
Analyze the transcript below and identify ALL highly engaging, funny, interesting, or viral-worthy clip segments (each between 30 to 60 seconds long).
Identify AT LEAST 3 to 8 distinct, non-overlapping clips distributed across the video transcript.

Return ONLY valid JSON array matching this exact structure, with no markdown formatting or commentary:
[
  {{"start": 12.5, "end": 45.0, "title": "clip_1"}},
  {{"start": 95.0, "end": 140.0, "title": "clip_2"}}
]

Transcript:
{transcript_text[:50000]}
"""

def get_highlights_from_ai(provider, prompt, api_key):
    if provider == "gemini":
        from google import genai
        import time
        
        client = genai.Client(api_key=api_key)
        models_to_try = ['gemini-2.0-flash', 'gemini-1.5-flash', 'gemini-1.5-pro']
        
        for model_name in models_to_try:
            try:
                print(f"🤖 Requesting multi-clip selection using {model_name}...")
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                
                json_match = re.search(r'\[.*\]', response.text, re.DOTALL)
                if json_match:
                    parsed_clips = json.loads(json_match.group(0))
                    if isinstance(parsed_clips, list) and len(parsed_clips) > 0:
                        return parsed_clips
                raise ValueError("No valid JSON array found in AI response.")
                    
            except Exception as err:
                print(f"⚠️ {model_name} unavailable or failed ({err}). Trying next model...")
                time.sleep(2)
                
        raise Exception("All Gemini models failed due to API errors.")

try:
    clips_to_render = get_highlights_from_ai(AI_PROVIDER, prompt, API_KEY)
    print(f"🎯 AI identified {len(clips_to_render)} engaging viral clips!")
except Exception as e:
    print(f"⚠️ AI Parsing Warning ({e}). Generating multi-clip fallback sequence.")
    total_dur = segments_data[-1]['end'] if segments_data else 180.0
    clips_to_render = []
    clip_dur = 45.0
    step = max(clip_dur, total_dur / 5)
    curr = 15.0
    idx = 1
    while curr + clip_dur <= total_dur and len(clips_to_render) < 5:
        clips_to_render.append({"start": round(curr, 1), "end": round(curr + clip_dur, 1), "title": f"clip_{idx}"})
        curr += step + 10.0
        idx += 1
    if not clips_to_render:
        clips_to_render = [{"start": 15.0, "end": min(60.0, total_dur), "title": "clip_1"}]

# ==============================================================================
# STEP 4: GENERATE ENHANCED ACCURATE SUBTITLES (.SRT FILE)
# ==============================================================================
def generate_srt(segments, start_time, end_time, output_srt_path, words_per_line=3):
    def format_time(seconds):
        hrs = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds - int(seconds)) * 1000)
        return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"

    srt_lines = []
    index = 1

    clip_words = []
    for seg in segments:
        words = seg.get("words", [])
        if words:
            for word_info in words:
                w_start = word_info.get("start", seg.get("start", 0))
                w_end = word_info.get("end", seg.get("end", 0))
                w_text = word_info.get("text", word_info.get("word", "")).strip().upper()
                if start_time <= w_start < end_time and w_text:
                    clip_words.append({
                        "start": w_start,
                        "end": w_end,
                        "text": w_text
                    })
        else:
            seg_start = seg.get("start", 0)
            seg_end = seg.get("end", 0)
            seg_text = seg.get("text", "").strip().upper()
            if start_time <= seg_start < end_time and seg_text:
                clip_words.append({
                    "start": seg_start,
                    "end": seg_end,
                    "text": seg_text
                })

    i = 0
    while i < len(clip_words):
        chunk = clip_words[i : i + words_per_line]
        rel_start = max(0, chunk[0]["start"] - start_time)
        rel_end = max(rel_start + 0.4, chunk[-1]["end"] - start_time)
        rel_end = min(rel_end, end_time - start_time)

        phrase = " ".join([w["text"] for w in chunk])
        
        srt_lines.append(f"{index}")
        srt_lines.append(f"{format_time(rel_start)} --> {format_time(rel_end)}")
        srt_lines.append(f"{phrase}\n")
        index += 1
        i += words_per_line

    with open(output_srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(srt_lines))

# ==============================================================================
# STEP 5: 9:16 VERTICAL RENDERING WITH BLACK BACKGROUND (FFMPEG)
# ==============================================================================
print("\n🎥 Step 5: Rendering downloadable high-res vertical clips with black background...")

if TARGET_RESOLUTION.lower() == "4k":
    out_w, out_h = 1080, 1920  # True 4K 9:16 Vertical
    font_size = 20
else:
    out_w, out_h = 480, 720  # True 1080p 9:16 Vertical
    font_size = 14

# Select encoder based on GPU availability
video_encoder = "h264_nvenc" if DEVICE == "cuda" else "libx264"

for idx, clip in enumerate(clips_to_render):
    start = clip["start"]
    end = clip["end"]
    duration = end - start
    
    srt_filename = f"clip_{idx+1}.srt"
    output_filepath = os.path.join(OUTPUT_DIR, f"{safe_title}_Clip_{idx+1}.mp4")
    
    # Generate precision subtitles for this timeframe (grouped 3 words per line)
    generate_srt(segments_data, start, end, srt_filename, words_per_line=3)

    srt_escaped = srt_filename.replace("\\", "/").replace(":", "\\:")
    
    # 9:16 Solid Black background filter pipeline with smaller lower-area subtitles
    filter_graph = (
        f"[0:v]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease,"
        f"pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2:color=black[v_padded];"
        f"[v_padded]subtitles='{srt_escaped}':force_style='Alignment=2,FontSize={font_size}"
        f"PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=2,Bold=1'[outv]"
    )

    print(f"🚀 Processing Downloadable Clip {idx+1}/{len(clips_to_render)} ({start:.1f}s - {end:.1f}s, {TARGET_RESOLUTION.upper()})...")

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-i", source_filename,
        "-t", str(duration),
        "-filter_complex", filter_graph,
        "-map", "[outv]",
        "-map", "0:a",
        "-c:v", video_encoder,
        "-threads", "0",
        "-c:a", "aac",
        "-b:a", "192k"
    ]

    if video_encoder == "h264_nvenc":
        ffmpeg_cmd.extend(["-preset", "p1", "-cq", "20"])
    else:
        ffmpeg_cmd.extend(["-preset", "ultrafast", "-crf", "20"])

    ffmpeg_cmd.append(output_filepath)

    print(f"🚀 Rendering clip {idx+1}...")
    subprocess.run(ffmpeg_cmd, check=True)
    
    # Cleanup temporary SRT file
    if os.path.exists(srt_filename):
        os.remove(srt_filename)

print(f"\n🎉 DONE! All downloadable high-res clips are saved in: {os.path.abspath(OUTPUT_DIR)}")