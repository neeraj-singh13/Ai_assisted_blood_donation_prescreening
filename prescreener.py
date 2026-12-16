"""
prescreener.py  -  Donor Pre-Screening Data Collection Pipeline
================================================================
Smooth, realtime-feel offline AI avatar interview.
Collects donor data, transcribes Hindi/Hinglish speech, and stores
records into an SQLite database (donor_data.db) & JSON archives.

Features:
  - Persistent, uninterrupted avatar window (no popping/closing)
  - Faster Whisper with Hinglish code-mixing support
  - Voice Activity Detection (VAD) with visual listening indicator
  - Zero disruptive text logging during conversation
  - Automatic SQLite database + JSON storage

Usage:
    python prescreener.py
"""

import os
import sys
import subprocess
import time
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write as wav_write
import cv2
import pygame
from faster_whisper import WhisperModel

from database import DonorDB

# --- CONFIGURATION ------------------------------------------------------------

SADTALKER_DIR   = os.path.abspath("SadTalker")
TTS_AUDIO_DIR   = os.path.abspath("tts_audio")
RESULTS_DIR     = os.path.abspath("results")
DONOR_DATA_DIR  = os.path.abspath("donor_data")
TEMP_AUDIO      = "temp_answer.wav"
AVATAR_IMAGE    = "photo.jpg"
FALLBACK_AVATAR = os.path.join(SADTALKER_DIR, "examples", "source_image", "happy.png")

# Audio/Video Sync Configuration (in milliseconds):
# Increase (e.g. +50) if lips move AFTER the voice.
# Decrease (e.g. -50) if lips move BEFORE the voice.
AV_SYNC_OFFSET_MS = 0
AUDIO_BUFFER_SIZE = 512   # Low-latency buffer (32ms at 16kHz) to eliminate audio start delay

WINDOW_TITLE    = "Blood Bank - Donor Pre-Screening"
DISPLAY_SIZE    = (512, 512)   # High-res smooth display
SAMPLE_RATE     = 16000

# Whisper Configuration:
# "small" is lightweight, fast on CPU, and supports multilingual/Hindi transcription.
WHISPER_MODEL_SIZE = "small"
WHISPER_DEVICE     = "cpu"
WHISPER_COMPUTE    = "int8"

# Domain prompt to guide Whisper decoder for Hindi/English code-mixing
WHISPER_PROMPT = (
    "Blood donation donor pre-screening interview in Hindi and English code-mixing (Hinglish). "
    "Common responses: haan, ha, nahi, no, yes, age (e.g. 24 saal, 25 years), weight (e.g. 65 kg, 60 kilo), "
    "purush, mahila, male, female, 4 ghante pehle, lunch kiya tha, pehli baar, 3 mahine pehle, "
    "koi bimari nahi hai, koi dawai nahi, BP ki dawai, sugar, thyroid, allergy, operation nahi hua."
)

# --- QUESTIONS CONFIGURATION --------------------------------------------------

from tts_generator import QUESTIONS_CONFIG, OUTRO_CONFIG

# Quick mode questions (5 core questions with existing pre-rendered videos)
QUICK_QUESTIONS = [
    {"key": "name",            "audio": "question1.wav", "label": "Full Name"},
    {"key": "age",             "audio": "question2.wav", "label": "Age"},
    {"key": "weight",          "audio": "question3.wav", "label": "Weight (kg)"},
    {"key": "recent_donation", "audio": "question4.wav", "label": "Donated in last 3 months?"},
    {"key": "medication",      "audio": "question5.wav", "label": "On medication?"},
]

# Full comprehensive questionnaire (all questions from the form)
FULL_QUESTIONS = QUESTIONS_CONFIG

# Default active questions list (can be switched via --full flag)
QUESTIONS = QUICK_QUESTIONS
OUTRO_AUDIO = OUTRO_CONFIG.get("audio", "outro.wav")


# --- AVATAR & UI HELPERS ------------------------------------------------------

def get_avatar_image_path():
    """Ensure photo.jpg is strictly used as the source avatar image."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    jpg_path = os.path.join(base_dir, "photo.jpg")
    png_path = os.path.join(base_dir, "photo.png")

    if os.path.exists(jpg_path):
        return jpg_path
    elif os.path.exists(png_path):
        return png_path
    else:
        raise FileNotFoundError("Source image 'photo.jpg' not found in project directory.")


def load_idle_avatar():
    """Load the base avatar image resized to display dimensions."""
    img_path = get_avatar_image_path()
    img = cv2.imread(img_path)
    if img is None:
        img = np.zeros((DISPLAY_SIZE[1], DISPLAY_SIZE[0], 3), dtype=np.uint8)
    else:
        img = cv2.resize(img, DISPLAY_SIZE, interpolation=cv2.INTER_CUBIC)
    return img


def draw_hud(frame, status_text="Listening...", dot_color=(0, 220, 0)):
    """Render a modern, non-intrusive status pill at the bottom of the avatar."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # Semi-transparent bottom banner
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, h - 45), (w, h), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    # Status indicator circle
    cv2.circle(canvas, (24, h - 23), 6, dot_color, -1)

    # Status text
    cv2.putText(
        canvas,
        status_text,
        (38, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


# --- VIDEO GENERATION ---------------------------------------------------------

def generate_video(audio_filename, label):
    """Generate or retrieve cached lip-sync video."""
    audio_path   = os.path.join(TTS_AUDIO_DIR, audio_filename)
    out_dir      = os.path.join(RESULTS_DIR, label)
    cached_video = os.path.join(out_dir, "output.mp4")

    if os.path.exists(cached_video):
        return cached_video

    if not os.path.exists(audio_path):
        return None

    os.makedirs(out_dir, exist_ok=True)
    avatar = get_avatar_image_path()

    cmd = [
        sys.executable,
        os.path.join(SADTALKER_DIR, "inference.py"),
        "--source_image",     avatar,
        "--driven_audio",     audio_path,
        "--result_dir",       out_dir,
        "--expression_scale", "1.0",
        "--still",
        "--cpu",
        "--preprocess",       "crop",
    ]

    print(f"  [Generating video for {label}... takes 2-4 min on CPU (first run only)]")
    proc = subprocess.run(cmd, cwd=SADTALKER_DIR)
    if proc.returncode != 0:
        return None

    mp4_files = sorted(Path(out_dir).glob("*.mp4"), key=os.path.getmtime)
    if mp4_files:
        os.rename(str(mp4_files[-1]), cached_video)
        return cached_video

    return None


# --- VIDEO PLAYBACK (WALL-CLOCK DRIVEN — NEVER FREEZES) ----------------------

def init_audio_mixer():
    """Initialize PyGame mixer once with ultra-low buffer (512 samples) to eliminate audio latency."""
    try:
        if not pygame.mixer.get_init():
            pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=1, buffer=AUDIO_BUFFER_SIZE)
    except Exception as e:
        try:
            pygame.mixer.init()
        except Exception:
            pass


def play_synced_video(video_path, audio_path, idle_frame):
    """
    Play lip-sync video with frame-accurate audio hardware synchronization.

    Locks the video frame progression directly to pygame.mixer.music.get_pos()
    (the physical hardware sound output clock), completely eliminating audio-video
    drift and startup buffer lag.
    """
    init_audio_mixer()

    if not video_path or not os.path.exists(video_path):
        # No video available — play audio over idle frame instead
        if audio_path and os.path.exists(audio_path):
            try:
                pygame.mixer.music.load(audio_path)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    cv2.imshow(WINDOW_TITLE, idle_frame)
                    if cv2.waitKey(30) & 0xFF == ord("q"):
                        pygame.mixer.music.stop()
                        break
            except Exception:
                pass
        return idle_frame

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return idle_frame

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Pre-read first frame
    ret, frame = cap.read()
    if not ret:
        cap.release()
        return idle_frame

    last_frame = cv2.resize(frame, DISPLAY_SIZE, interpolation=cv2.INTER_LINEAR)

    # Load audio
    has_audio = audio_path and os.path.exists(audio_path)
    if has_audio:
        try:
            pygame.mixer.music.load(audio_path)
            pygame.mixer.music.play()
        except Exception:
            has_audio = False

    # Show first frame
    cv2.imshow(WINDOW_TITLE, last_frame)
    cv2.waitKey(1)

    frame_index = 1  # Already showed frame 0
    start_time = time.time()

    # --- Main playback loop: Audio-hardware clock driven ---
    while frame_index < total_frames:
        # Measure playback timestamp from sound card output (get_pos() in ms)
        if has_audio and pygame.mixer.music.get_busy():
            pos_ms = pygame.mixer.music.get_pos()
            if pos_ms >= 0:
                elapsed = max(0.0, (pos_ms + AV_SYNC_OFFSET_MS) / 1000.0)
            else:
                elapsed = time.time() - start_time
        else:
            elapsed = time.time() - start_time

        target_frame = int(elapsed * fps)

        if target_frame >= frame_index:
            # Skip frames if we're behind
            frames_to_skip = target_frame - frame_index
            for _ in range(frames_to_skip):
                cap.read()
                frame_index += 1
                if frame_index >= total_frames:
                    break

            if frame_index >= total_frames:
                break

            ret, frame = cap.read()
            frame_index += 1
            if not ret:
                break
            last_frame = cv2.resize(frame, DISPLAY_SIZE, interpolation=cv2.INTER_LINEAR)
            cv2.imshow(WINDOW_TITLE, last_frame)

        # Wait for next frame — also handles 'q' to skip
        wait_ms = max(1, int((frame_index / fps - elapsed) * 1000))
        wait_ms = min(wait_ms, 30)  # Low wait for snappy response
        if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
            if has_audio:
                pygame.mixer.music.stop()
            break

    cap.release()

    # Wait for audio to finish if it's still playing after video ends
    if has_audio:
        while pygame.mixer.music.get_busy():
            cv2.imshow(WINDOW_TITLE, last_frame)
            if cv2.waitKey(20) & 0xFF == ord("q"):
                pygame.mixer.music.stop()
                break

    return last_frame


# --- REALTIME LISTENING WITH VAD & PERSISTENT WINDOW --------------------------

def record_answer_smooth(idle_frame, max_duration=14.0, silence_limit=1.5, start_timeout=5.0):
    """
    Record donor's speech while keeping the avatar looking at them attentively.
    Auto-detects speech onset and cutoff (VAD) without freezing the GUI.
    """
    chunk_duration = 0.1  # 100ms
    chunk_samples  = int(SAMPLE_RATE * chunk_duration)

    audio_chunks = []
    silence_time = 0.0
    has_spoken   = False
    elapsed_time = 0.0

    hud_frame = draw_hud(idle_frame, status_text="Listening... speak now", dot_color=(0, 230, 80))
    cv2.imshow(WINDOW_TITLE, hud_frame)
    cv2.waitKey(1)

    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='int16') as stream:
            while elapsed_time < max_duration:
                chunk, _ = stream.read(chunk_samples)
                audio_chunks.append(chunk)
                elapsed_time += chunk_duration

                volume = np.max(np.abs(chunk))

                if volume > 450:  # Speech threshold
                    if not has_spoken:
                        has_spoken = True
                        hud_frame = draw_hud(idle_frame, status_text="Listening...", dot_color=(0, 240, 255))
                    silence_time = 0.0
                else:
                    silence_time += chunk_duration

                # Keep window alive & responsive during audio capture
                cv2.imshow(WINDOW_TITLE, hud_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                # Stop if donor finished talking
                if has_spoken and silence_time >= silence_limit:
                    break

                # Stop if no speech started within timeout
                if not has_spoken and silence_time >= start_timeout:
                    break

    except Exception as e:
        print(f"  [Microphone Notice]: {e}")
        return None

    # Show neutral face while processing
    cv2.imshow(WINDOW_TITLE, idle_frame)
    cv2.waitKey(1)

    if not has_spoken or not audio_chunks:
        return None

    full_audio = np.concatenate(audio_chunks, axis=0)
    wav_write(TEMP_AUDIO, SAMPLE_RATE, full_audio)
    return TEMP_AUDIO


# --- OFFLINE SPEECH RECOGNITION (FASTER WHISPER) -------------------------------

def transcribe_offline(audio_file: str, model: WhisperModel) -> str:
    """
    Transcribes audio using Faster Whisper with Hinglish domain priming.
    Executes quietly in background without console spam.
    """
    if not model or not audio_file or not os.path.exists(audio_file):
        return ""
    try:
        segments, _ = model.transcribe(
            audio_file,
            beam_size=5,
            initial_prompt=WHISPER_PROMPT,
            vad_filter=True,
        )
        text = " ".join([s.text for s in segments]).strip()
        return text
    except Exception:
        return ""


# --- MAIN ORCHESTRATION -------------------------------------------------------

def run_prescreening(questions_list=None):
    active_questions = questions_list if questions_list is not None else QUESTIONS

    print("\n" + "=" * 60)
    print("   Blood Bank - Donor Pre-Screening System (Offline)")
    print(f"   Active Questionnaire: {len(active_questions)} Questions")
    print("=" * 60)

    # 1. Initialize Pygame (will be re-initialized per video in play_synced_video)
    pygame.init()

    # 2. Load Whisper Model
    print(f"\n[1/3] Loading Speech Engine ({WHISPER_MODEL_SIZE} on {WHISPER_DEVICE})...")
    try:
        model = WhisperModel(
            WHISPER_MODEL_SIZE,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE
        )
        print("      Speech engine ready.")
    except Exception as e:
        print(f"  [Error loading Whisper model '{WHISPER_MODEL_SIZE}']: {e}")
        print("  Falling back to 'base' model...")
        model = WhisperModel("base", device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE)

    # 3. Check / Pre-generate Cached Videos
    print("\n[2/3] Preparing avatar animations...")
    video_map = {}
    all_items = active_questions + [{"key": "outro", "audio": OUTRO_AUDIO, "label": "outro"}]
    for item in all_items:
        key = item["key"]
        v_path = generate_video(item["audio"], key)
        video_map[key] = v_path
    print("      Avatar ready.")

    # 4. Open Persistent Avatar Window
    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, DISPLAY_SIZE[0], DISPLAY_SIZE[1])
    idle_frame = load_idle_avatar()
    cv2.imshow(WINDOW_TITLE, idle_frame)
    cv2.waitKey(100)

    print("\n[3/3] Interview in progress. Look at the avatar window...")
    print("      (Press 'q' in the avatar window anytime to exit)\n")

    answers = {}
    current_frame = idle_frame

    # 5. Interactive Interview Loop (Zero Console Disruption)
    for q in active_questions:
        key   = q["key"]
        label = q["label"]
        video = video_map.get(key)
        audio = os.path.join(TTS_AUDIO_DIR, q["audio"])

        # Avatar asks question
        current_frame = play_synced_video(video, audio, idle_frame)

        # Avatar listens attentively
        rec_file = record_answer_smooth(current_frame)

        # Transcribe in background silently
        transcription = transcribe_offline(rec_file, model)
        answers[key] = transcription

        # Brief pause between questions for natural conversational pacing
        time.sleep(0.3)

    # 6. Outro Video
    outro_video = video_map.get("outro")
    outro_audio = os.path.join(TTS_AUDIO_DIR, OUTRO_AUDIO)
    play_synced_video(outro_video, outro_audio, current_frame)

    # Close the avatar window gracefully
    time.sleep(0.5)
    cv2.destroyAllWindows()
    pygame.quit()

    # 7. Persist to Database & JSON
    now = datetime.now()
    session_id = f"donor_{now.strftime('%Y%m%d_%H%M%S')}"
    timestamp_iso = now.isoformat()

    # Save to SQLite Database
    try:
        db = DonorDB()
        db.save_session(session_id, timestamp_iso, answers)
        db.close()
    except Exception as e:
        print(f"  [Warning: SQLite save error]: {e}")

    # Save to JSON File
    os.makedirs(DONOR_DATA_DIR, exist_ok=True)
    json_path = os.path.join(DONOR_DATA_DIR, f"{session_id}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"session_id": session_id, "timestamp": timestamp_iso, "answers": answers}, f, ensure_ascii=False, indent=2)

    # Cleanup temp audio
    if os.path.exists(TEMP_AUDIO):
        try:
            os.remove(TEMP_AUDIO)
        except Exception:
            pass

    # 8. Present the Final Summary
    print("=" * 60)
    print("   PRE-SCREENING COMPLETED - DONOR DATA RECORDED")
    print("=" * 60)
    print(f"  Session ID : {session_id}")
    print(f"  Timestamp  : {now.strftime('%Y-%m-%d %H:%M:%S')}")
    print("-" * 60)
    for q in active_questions:
        val = answers.get(q["key"], "").strip() or "(No answer recorded)"
        print(f"  {q['label']:<28} : {val}")
    print("-" * 60)
    print(f"  [Database]  Record saved to 'donor_data.db'")
    print(f"  [File]      JSON saved to '{json_path}'")
    print(f"  [Viewer]    Run 'python view_donors.py' to view all records")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Blood Bank Donor Pre-Screening Avatar")
    parser.add_argument("--full", action="store_true", help="Run full 25-question interview from donor questionnaire")
    parser.add_argument("--question", type=str, help="Run interview for a single question key")
    parser.add_argument("--sync-offset", type=int, default=0, help="Audio-video sync offset in milliseconds (e.g. +50 or -50)")
    args = parser.parse_args()

    if args.sync_offset != 0:
        AV_SYNC_OFFSET_MS = args.sync_offset
        print(f"  [A/V Sync Calibration: {AV_SYNC_OFFSET_MS:+d} ms]")

    selected_questions = QUICK_QUESTIONS
    if args.full:
        selected_questions = FULL_QUESTIONS
        print("  [Mode: Full 25-Question Screening]")
    elif args.question:
        matched = [q for q in FULL_QUESTIONS if q["key"].lower() == args.question.lower()]
        if matched:
            selected_questions = matched
            print(f"  [Mode: Single Question Test -> {args.question}]")
        else:
            print(f"  [Error]: Question '{args.question}' not found. Using default quick mode.")
    else:
        print("  [Mode: Quick 5-Question Screening]")

    run_prescreening(selected_questions)
