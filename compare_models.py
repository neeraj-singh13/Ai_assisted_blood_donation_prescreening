"""
compare_models.py  -  Benchmark STT Models on the Same Sentence
================================================================
Side-by-side comparison of:
  1. Vakyansh (Navana Tech / Wav2Vec2 Hindi)
  2. AI4Bharat (IndicWhisper - vasista22/whisper-hindi-medium)
  3. Faster Whisper (Current project model with Hinglish domain priming)

Usage:
  python compare_models.py                # Record 6s from microphone and test
  python compare_models.py --audio temp_answer.wav   # Test on an existing WAV file
"""

import os
import sys
import time
import argparse
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write as wav_write

SAMPLE_RATE = 16000
TEST_AUDIO_FILE = "test_sentence.wav"


# --- AUDIO RECORDING HELPER ---

def record_test_audio(duration=6.0):
    print(f"\n{'=' * 65}")
    print(f"  🎤 RECORDING TEST SENTENCE ({int(duration)} seconds)")
    print(f"{'=' * 65}")
    print("  Suggested sentence to test Hindi + Code-Mixing (Hinglish):")
    print('  "मेरा नाम राहुल है, मेरी age 25 years है और वजन 65 kg है।"')
    print("-" * 65)

    input("  Press ENTER when ready to speak...")
    print(f"  [Recording for {duration} seconds... Speak now!]")

    audio = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='int16')
    sd.wait()

    wav_write(TEST_AUDIO_FILE, SAMPLE_RATE, audio)
    print("  ✅ Recording finished and saved to 'test_sentence.wav'.\n")
    return TEST_AUDIO_FILE


# --- MODEL 1: VAKYANSH (WAV2VEC2) ---

def run_vakyansh(audio_path):
    print("[1/3] Testing Vakyansh (Navana Tech - Wav2Vec2 Hindi)...")
    try:
        from transformers import pipeline

        t0 = time.time()
        asr = pipeline(
            task="automatic-speech-recognition",
            model="Harveenchadha/vakyansh-wav2vec2-hindi-him-4200",
            device=-1  # CPU
        )
        load_time = time.time() - t0

        t1 = time.time()
        result = asr(audio_path)
        inference_time = time.time() - t1

        text = result.get("text", "").strip()
        return {
            "name": "Vakyansh (Wav2Vec2)",
            "output": text or "(Empty output)",
            "inference_time": f"{inference_time:.2f}s",
            "load_time": f"{load_time:.2f}s",
            "status": "OK"
        }
    except Exception as e:
        return {
            "name": "Vakyansh (Wav2Vec2)",
            "output": f"Error: {e}",
            "inference_time": "—",
            "load_time": "—",
            "status": "FAILED"
        }


# --- MODEL 2: AI4BHARAT (INDICWHISPER) ---

def run_ai4bharat(audio_path):
    print("[2/3] Testing AI4Bharat (IndicWhisper - vasista22/whisper-hindi-medium)...")
    try:
        import torch
        from transformers import pipeline

        t0 = time.time()
        asr = pipeline(
            task="automatic-speech-recognition",
            model="vasista22/whisper-hindi-medium",
            chunk_length_s=30,
            device="cpu"
        )
        # Force Hindi decoding
        asr.model.config.forced_decoder_ids = asr.tokenizer.get_decoder_prompt_ids(
            language="hi", task="transcribe"
        )
        load_time = time.time() - t0

        t1 = time.time()
        result = asr(audio_path)
        inference_time = time.time() - t1

        text = result.get("text", "").strip()
        return {
            "name": "AI4Bharat (IndicWhisper)",
            "output": text or "(Empty output)",
            "inference_time": f"{inference_time:.2f}s",
            "load_time": f"{load_time:.2f}s",
            "status": "OK"
        }
    except Exception as e:
        return {
            "name": "AI4Bharat (IndicWhisper)",
            "output": f"Error: {e}",
            "inference_time": "—",
            "load_time": "—",
            "status": "FAILED"
        }


# --- MODEL 3: FASTER WHISPER (TURBO WITH HINGLISH PROMPT) ---

def run_faster_whisper(audio_path):
    print("[3/3] Testing Faster Whisper (small with Hinglish Priming)...")
    try:
        from faster_whisper import WhisperModel

        t0 = time.time()
        model = WhisperModel("small", device="cpu", compute_type="int8")
        model_tag = "small"

        load_time = time.time() - t0

        prompt = (
            "Blood donation donor pre-screening in Hindi and English code-mixing (Hinglish). "
            "मेरा नाम, age 24 years, weight 65 kg, blood donation, koi dawai nahi."
        )

        t1 = time.time()
        segments, info = model.transcribe(
            audio_path,
            beam_size=5,
            initial_prompt=prompt,
            vad_filter=True
        )
        text = " ".join([s.text for s in segments]).strip()
        inference_time = time.time() - t1

        return {
            "name": f"Faster Whisper ({model_tag})",
            "output": text or "(Empty output)",
            "inference_time": f"{inference_time:.2f}s",
            "load_time": f"{load_time:.2f}s",
            "status": "OK"
        }
    except Exception as e:
        return {
            "name": "Faster Whisper",
            "output": f"Error: {e}",
            "inference_time": "—",
            "load_time": "—",
            "status": "FAILED"
        }


# --- MAIN BENCHMARK DRIVER ---

def main():
    parser = argparse.ArgumentParser(description="Benchmark AI4Bharat vs Vakyansh vs Faster Whisper on same sentence.")
    parser.add_argument("--audio", type=str, default=None, help="Path to an existing audio WAV file (16kHz)")
    args = parser.parse_args()

    # Determine audio source
    if args.audio and os.path.exists(args.audio):
        audio_file = args.audio
        print(f"\nUsing provided audio file: {audio_file}")
    else:
        audio_file = record_test_audio()

    print(f"{'=' * 65}")
    print("  RUNNING BENCHMARK ACROSS MODELS")
    print(f"{'=' * 65}\n")

    results = []
    results.append(run_vakyansh(audio_file))
    print()
    results.append(run_ai4bharat(audio_file))
    print()
    results.append(run_faster_whisper(audio_file))

    # Print Side-by-Side Comparison Table
    print("\n" + "=" * 80)
    print("   MODEL COMPARISON RESULTS (Same Input Sentence)")
    print("=" * 80)
    for r in results:
        print(f"\n🔹 Model: {r['name']}  |  Speed: {r['inference_time']}")
        print(f"   Transcription:\n   \"{r['output']}\"")
        print("-" * 80)

    print("\nBenchmark completed!\n")


if __name__ == "__main__":
    main()
