"""
tts_generator.py  -  Hindi Audio Generator based on Donor Database Schema
==========================================================================
Generates strictly 16kHz mono WAV files (required by SadTalker & Avatar engine)
from the donor pre-screening questionnaire schema.

Engines Supported:
  1. edge-tts (Default): Microsoft Neural Hindi Voice (hi-IN-MadhurNeural)
     * If you see 403 error, run: pip install --upgrade edge-tts
  2. gtts (Fallback): Google Text-to-Speech (Hindi 'hi')
     * Highly stable, free, no 403 token issues: pip install gTTS

Usage:
  python tts_generator.py               # Generate using Edge-TTS (default)
  python tts_generator.py --engine gtts # Generate using Google TTS (safe against 403 errors)
  python tts_generator.py --force       # Re-generate existing files
  python tts_generator.py --list        # Display schema questions
  python tts_generator.py --voice hi-IN-SwaraNeural  # Female Hindi voice
"""

import asyncio
import os
import sys
import shutil
import tempfile
import argparse
import subprocess
from pathlib import Path

# --- CONFIGURATION ------------------------------------------------------------

OUTPUT_DIR = "tts_audio"
DEFAULT_VOICE = "hi-IN-MadhurNeural"  # Natural male Hindi voice
DEFAULT_ENGINE = "auto"               # 'auto', 'edge', or 'gtts'

# --- FFMPEG DISCOVERY ---------------------------------------------------------

def get_ffmpeg_binary():
    """
    Locate the ffmpeg binary across system PATH, imageio-ffmpeg, and WinGet packages.
    """
    p = shutil.which("ffmpeg")
    if p:
        return p

    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:
        pass

    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if local_app_data:
        winget_root = os.path.join(local_app_data, "Microsoft", "WinGet", "Packages")
        if os.path.exists(winget_root):
            for path in Path(winget_root).rglob("ffmpeg.exe"):
                if path.is_file():
                    return str(path)

    fallback_locations = [
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        r"C:\ProgramData\chocolatey\bin\ffmpeg.exe",
    ]
    for loc in fallback_locations:
        if os.path.exists(loc):
            return loc

    return "ffmpeg"


# --- QUESTIONS MAPPED DIRECTLY TO DATABASE SCHEMA COLUMNS ---------------------

QUESTIONS_CONFIG = [
    # --- Section 1: Donor Demographics ---
    {
        "key": "name",
        "audio": "q01_name.wav",
        "text_hi": "आपका पूरा नाम क्या है?",
        "label": "Full Name",
        "q_no": "D1",
    },
    {
        "key": "age",
        "audio": "q02_age.wav",
        "text_hi": "आपकी उम्र क्या है?",
        "label": "Age",
        "q_no": "D2",
    },
    {
        "key": "gender",
        "audio": "q03_gender.wav",
        "text_hi": "आपका लिंग क्या है - पुरुष या महिला?",
        "label": "Gender",
        "q_no": "D3",
    },
    {
        "key": "weight",
        "audio": "q04_weight.wav",
        "text_hi": "आपका वजन कितने किलोग्राम है?",
        "label": "Weight (kg)",
        "q_no": "D4",
    },
    {
        "key": "last_meal_time",
        "audio": "q05_last_meal.wav",
        "text_hi": "आपने आखिरी बार भोजन किस समय किया था?",
        "label": "Last Meal Time",
        "q_no": "D5",
    },

    # --- Section 2: Previous Donation History ---
    {
        "key": "donated_previously",
        "audio": "q06_donated_previously.wav",
        "text_hi": "क्या आपने इससे पहले कभी रक्तदान किया है?",
        "label": "Donated Previously?",
        "q_no": "P1",
    },
    {
        "key": "last_donation_date",
        "audio": "q07_last_donation.wav",
        "text_hi": "यदि हाँ, तो आपने अंतिम बार रक्तदान कब किया था?",
        "label": "When Last Donated",
        "q_no": "P2",
    },
    {
        "key": "previous_discomfort",
        "audio": "q08_discomfort.wav",
        "text_hi": "क्या पहले कभी रक्तदान के दौरान या बाद में आपको कोई असुविधा महसूस हुई थी?",
        "label": "Past Donation Discomfort",
        "q_no": "P3",
    },

    # --- Section 3: Immediate Pre-Donation Status (Q01-Q05) ---
    {
        "key": "feel_well_today",
        "audio": "q09_feel_well_today.wav",
        "text_hi": "क्या आज आप पूरी तरह से स्वस्थ महसूस कर रहे हैं?",
        "label": "Feel Well Today?",
        "q_no": "01",
    },
    {
        "key": "eaten_last_4h",
        "audio": "q10_eaten_last_4h.wav",
        "text_hi": "क्या आपने पिछले चार घंटों में कुछ खाया है?",
        "label": "Eaten in Last 4 Hours?",
        "q_no": "02",
    },
    {
        "key": "slept_well",
        "audio": "q11_slept_well.wav",
        "text_hi": "क्या आप पिछली रात अच्छी तरह से सोए थे?",
        "label": "Slept Well Last Night?",
        "q_no": "03",
    },
    {
        "key": "risk_infection",
        "audio": "q12_risk_infection.wav",
        "text_hi": "क्या आपको हेपेटाइटिस, मलेरिया, एचआईवी या किसी अन्य संक्रमण का कोई अंदेशा है?",
        "label": "Infection Risk?",
        "q_no": "04",
    },
    {
        "key": "heavy_work_today",
        "audio": "q13_heavy_work.wav",
        "text_hi": "रक्तदान के बाद क्या आज आपको भारी काम, भारी वाहन चलाना या ऊंचाई पर काम करना है?",
        "label": "Heavy Work/Driving Today?",
        "q_no": "05",
    },

    # --- Section 4: Recent Symptoms & Exposures (Q06-Q07) ---
    {
        "key": "recent_symptoms_6m",
        "audio": "q14_recent_symptoms_6m.wav",
        "text_hi": "क्या पिछले छह महीनों में आपका अकारण वजन घटा है, या लगातार बुखार, खांसी, दांतों का इलाज या ग्रंथियों में सूजन रही है?",
        "label": "Symptoms in Last 6 Months?",
        "q_no": "06",
    },
    {
        "key": "recent_exposures_12m",
        "audio": "q15_recent_exposures_12m.wav",
        "text_hi": "क्या पिछले बारह महीनों में आपने टैटू बनवाया, कान-नाक छिदवाया, रेबीज का टीका लगवाया या कोई सुई चुभी है?",
        "label": "Tattoo/Piercing/Vaccine in 12m?",
        "q_no": "07",
    },

    # --- Section 5: Disease History (Q08) ---
    {
        "key": "major_diseases",
        "audio": "q16_major_diseases.wav",
        "text_hi": "क्या आपको कभी हृदय रोग, मिर्गी, गुर्दे की बीमारी, कैंसर, डायबिटीज, दमा या पीलिया जैसी कोई गंभीर बीमारी रही है?",
        "label": "Major Illness History?",
        "q_no": "08a",
    },
    {
        "key": "recent_illness",
        "audio": "q17_recent_illness.wav",
        "text_hi": "क्या हाल ही में आपको मलेरिया, डेंगू, चिकनगुनिया, सर्दी-जुकाम, या टीबी जैसी कोई बीमारी हुई है?",
        "label": "Recent Illness (Malaria/Dengue/Flu)?",
        "q_no": "08b",
    },

    # --- Section 6: Family & Surgeries (Q09-Q10) ---
    {
        "key": "family_diseases",
        "audio": "q18_family_diseases.wav",
        "text_hi": "क्या आपके परिवार में किसी को हेपेटाइटिस, खून बहने की बीमारी, या एचआईवी है?",
        "label": "Family Disease History?",
        "q_no": "09",
    },
    {
        "key": "surgery_transfusion_12m",
        "audio": "q19_surgery_transfusion.wav",
        "text_hi": "क्या पिछले बारह महीनों में आपका कोई ऑपरेशन हुआ है अथवा आपको खून चढ़ाया गया है?",
        "label": "Surgery/Transfusion in 12m?",
        "q_no": "10",
    },

    # --- Section 7: Medications & Habits (Q11-Q12) ---
    {
        "key": "medications",
        "audio": "q20_medications.wav",
        "text_hi": "क्या आप अभी कोई दवा, एंटीबायोटिक, एस्पिरिन, थायरॉइड या रक्तचाप की दवा ले रहे हैं?",
        "label": "Currently on Medication?",
        "q_no": "11",
    },
    {
        "key": "alcohol_24h",
        "audio": "q21_alcohol_24h.wav",
        "text_hi": "क्या आपने पिछले चौबीस घंटों में शराब का सेवन किया है?",
        "label": "Alcohol in Last 24 Hours?",
        "q_no": "11b",
    },
    {
        "key": "high_risk_behavior",
        "audio": "q22_high_risk.wav",
        "text_hi": "क्या आप या आपके साथी में नशीली दवाओं के इंजेक्शन या असुरक्षित यौन संबंध का कोई इतिहास है?",
        "label": "High-Risk Exposure/Conditions?",
        "q_no": "12",
    },

    # --- Section 8: Female Donors & Consent (Q13-Q15) ---
    {
        "key": "female_specific",
        "audio": "q23_female_specific.wav",
        "text_hi": "यदि आप महिला रक्तदाता हैं, तो क्या आप गर्भवती हैं, बच्चे को स्तनपान करा रही हैं या आज मासिक धर्म है?",
        "label": "Female Donor Specific (Pregnancy/Period)?",
        "q_no": "13",
    },
    {
        "key": "result_notification",
        "audio": "q24_result_notification.wav",
        "text_hi": "यदि जांच में कोई असामान्यता आती है, तो क्या आप इसकी जानकारी डाक, ईमेल या फोन द्वारा पाना चाहते हैं?",
        "label": "Abnormal Result Notification?",
        "q_no": "14",
    },
    {
        "key": "truthfulness_consent",
        "audio": "q25_truthfulness.wav",
        "text_hi": "क्या आपने सभी प्रश्नों को समझकर अपने उत्तर पूरी सच्चाई और ईमानदारी से दिए हैं?",
        "label": "Truthfulness & Consent Declaration?",
        "q_no": "15",
    },
]

OUTRO_CONFIG = {
    "key": "outro",
    "audio": "outro.wav",
    "text_hi": "धन्यवाद। आपकी सभी जानकारियां सफलतापूर्वक दर्ज कर ली गई हैं।",
    "label": "Closing & Thank You",
    "q_no": "OUTRO",
}

# Legacy dictionary format
QUESTIONS = {q["audio"].replace(".wav", ""): q["text_hi"] for q in QUESTIONS_CONFIG}
QUESTIONS["outro"] = OUTRO_CONFIG["text_hi"]


# --- AUDIO GENERATION & WAV CONVERSION ENGINE ---------------------------------

def convert_mp3_to_wav(mp3_path: str, wav_path: str, ffmpeg_bin: str) -> bool:
    """Convert any MP3 file to 16kHz mono 16-bit PCM WAV using FFmpeg."""
    if not os.path.exists(mp3_path) or os.path.getsize(mp3_path) == 0:
        return False

    cmd = [
        ffmpeg_bin, "-y",
        "-i", mp3_path,
        "-ar", "16000",       # 16kHz sample rate
        "-ac", "1",           # Mono channel
        "-c:a", "pcm_s16le",  # Standard 16-bit PCM WAV
        wav_path
    ]

    try:
        proc = subprocess.run(cmd, capture_output=True, check=True)
        return os.path.exists(wav_path) and os.path.getsize(wav_path) > 1000
    except Exception as e:
        return False


async def synthesize_speech(text: str, voice: str, engine: str, temp_mp3_path: str):
    """
    Synthesize speech using selected engine ('edge', 'gtts', or 'auto').
    """
    # 1. Try Edge TTS if requested or auto
    if engine in ("edge", "auto"):
        try:
            import edge_tts
            communicate = edge_tts.Communicate(text, voice)
            await communicate.save(temp_mp3_path)
            if os.path.exists(temp_mp3_path) and os.path.getsize(temp_mp3_path) > 0:
                return "edge"
        except Exception as e:
            err_str = str(e)
            if "403" in err_str:
                print(f"\n  [!] Edge-TTS 403 Forbidden: Microsoft updated its tokens.")
                print(f"      To fix Edge-TTS, run: pip install --upgrade edge-tts")
            if engine == "edge":
                raise e
            print(f"  --> Falling back to Google TTS (gTTS)...")

    # 2. Fallback to gTTS (Google Text-to-Speech)
    try:
        from gtts import gTTS
        tts = gTTS(text=text, lang="hi", slow=False)
        tts.save(temp_mp3_path)
        if os.path.exists(temp_mp3_path) and os.path.getsize(temp_mp3_path) > 0:
            return "gtts"
    except ImportError:
        print("  [Tip] Install gTTS fallback via: pip install gTTS")
        raise RuntimeError("Neither Edge-TTS nor gTTS succeeded. Please run: pip install --upgrade edge-tts")

    raise RuntimeError("TTS generation produced empty audio.")


async def generate_wav_file(filename: str, text: str, voice: str, ffmpeg_bin: str, engine: str = DEFAULT_ENGINE, force: bool = False):
    """
    Synthesize speech and immediately write out a 16kHz mono WAV file.
    No intermediate .mp3 files are kept in tts_audio/.
    """
    if not filename.endswith(".wav"):
        filename = f"{os.path.splitext(filename)[0]}.wav"

    wav_path = os.path.join(OUTPUT_DIR, filename)

    if os.path.exists(wav_path) and os.path.getsize(wav_path) > 1000 and not force:
        print(f"  [Skip] {filename:<28} -> Valid WAV exists ({os.path.getsize(wav_path)} bytes)")
        return

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as temp_mp3:
        temp_mp3_path = temp_mp3.name

    try:
        used_engine = await synthesize_speech(text, voice, engine, temp_mp3_path)
        success = convert_mp3_to_wav(temp_mp3_path, wav_path, ffmpeg_bin)

        if success:
            size_kb = os.path.getsize(wav_path) // 1024
            print(f"  [OK]   {filename:<28} -> {size_kb} KB WAV ({used_engine})")
        else:
            print(f"  [Fail] Could not convert to WAV for {filename}")

    except Exception as e:
        print(f"  [Error] {filename}: {e}")

    finally:
        if os.path.exists(temp_mp3_path):
            try:
                os.remove(temp_mp3_path)
            except Exception:
                pass


async def generate_audio_file(filename: str, text: str, voice: str = DEFAULT_VOICE, engine: str = DEFAULT_ENGINE, force: bool = False):
    """Wrapper function for external callers (e.g. generate_avatar_videos.py)."""
    ffmpeg_bin = get_ffmpeg_binary()
    await generate_wav_file(filename, text, voice, ffmpeg_bin, engine=engine, force=force)


async def generate_all(voice: str = DEFAULT_VOICE, engine: str = DEFAULT_ENGINE, force: bool = False):
    """Generate 16kHz mono WAV files for all questions and outro."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ffmpeg_bin = get_ffmpeg_binary()

    print(f"\n{'=' * 75}")
    print(f"  🎙️ GENERATING HINDI PRE-SCREENING .WAV AUDIO")
    print(f"  Engine : {engine}")
    print(f"  Voice  : {voice}")
    print(f"  FFmpeg : {ffmpeg_bin}")
    print(f"  Target : 16kHz, 16-bit PCM, Mono WAV (SadTalker Compatible)")
    print(f"{'=' * 75}\n")

    items = QUESTIONS_CONFIG + [OUTRO_CONFIG]
    total = len(items)

    for idx, item in enumerate(items, 1):
        print(f"[{idx:02d}/{total:02d}] {item['label']} ({item['q_no']})")
        await generate_wav_file(item["audio"], item["text_hi"], voice, ffmpeg_bin, engine=engine, force=force)

    print(f"\n{'=' * 75}")
    print(f"  ✅ Completed! All files saved as .wav in '{OUTPUT_DIR}/'")
    print(f"{'=' * 75}\n")


def print_question_list():
    """Print a clean table of all questions, database columns, and WAV files."""
    print(f"\n{'=' * 105}")
    print(f"{'Q#':<6} {'DB Column (Key)':<24} {'Target WAV File':<28} {'Spoken Hindi Question'}")
    print(f"{'=' * 105}")

    for q in QUESTIONS_CONFIG:
        print(f"{q['q_no']:<6} {q['key']:<24} {q['audio']:<28} {q['text_hi']}")

    print(f"{OUTRO_CONFIG['q_no']:<6} {OUTRO_CONFIG['key']:<24} {OUTRO_CONFIG['audio']:<28} {OUTRO_CONFIG['text_hi']}")
    print(f"{'=' * 105}")
    print(f"Total Schema Questions: {len(QUESTIONS_CONFIG)} + 1 Outro\n")


# --- CLI ENTRYPOINT -----------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate Hindi WAV audio prompts for donor pre-screening."
    )
    parser.add_argument(
        "--engine",
        default=DEFAULT_ENGINE,
        choices=["auto", "edge", "gtts"],
        help="TTS engine to use: 'auto' (tries Edge then gTTS), 'edge', or 'gtts'",
    )
    parser.add_argument(
        "--voice",
        default=DEFAULT_VOICE,
        help=f"Edge TTS voice to use (default: {DEFAULT_VOICE}, or hi-IN-SwaraNeural)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-generation of existing WAV files",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all questions with their corresponding database columns and WAV targets",
    )

    args = parser.parse_args()

    if args.list:
        print_question_list()
        return

    asyncio.run(generate_all(voice=args.voice, engine=args.engine, force=args.force))


if __name__ == "__main__":
    main()
