# Donor Pre-Screening — Data Collection System (Offline)

An AI avatar-based system that conducts a real-time, interactive voice interview in Hindi/Hinglish to collect donor pre-screening data. Fully offline, with local SQLite database storage.

---

## Key Features

1. **Seamless Realtime Conversation**:
   - The avatar window remains open continuously across the entire interview.
   - When the avatar finishes asking a question, it stays on screen looking attentively at the donor with a subtle listening indicator (`Listening...`).
   - As soon as the donor finishes speaking (auto-detected via Voice Activity Detection), it smoothly moves to the next question.
   - **No disruptive console logging or transcription spam during the interview.**

2. **High-Accuracy Hindi & Code-Mixing (Hinglish)**:
   - Powered by **Faster Whisper `large-v3-turbo`** with INT8 CPU optimization.
   - Enhanced with domain priming (`initial_prompt`) for Hinglish (e.g., *"Mera weight 65 kg hai"*, *"3 months pehle donate kiya tha"*, *"Koi medication nahi"*).

3. **Persistent SQLite Database**:
   - All donor responses are automatically saved into `donor_data.db`.
   - Complete JSON session archives are preserved in `donor_data/`.
   - Included command-line viewer (`view_donors.py`) for viewing, searching, and exporting donor records to CSV.

---

## Data Collected

| # | Field | Question (Hindi) |
|---|-------|-------------------|
| 1 | Name | आपका पूरा नाम क्या है? |
| 2 | Age | आपकी उम्र क्या है? |
| 3 | Weight | आपका वजन कितने किलोग्राम है? |
| 4 | Recent Donation | क्या आपने पिछले तीन महीनों में रक्तदान किया है? |
| 5 | Medication | क्या आप अभी कोई दवाई ले रहे हैं? |

---

## Setup & Running

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Pre-Screening Interview
```bash
python prescreener.py
```
* **First run:** Faster Whisper will download `large-v3-turbo` (~800 MB). Subsequent runs are 100% offline.
* Look at the avatar window and answer naturally when the indicator shows `Listening...`.
* The final recorded answers will be displayed in a clean summary at the end of the session.

---

## Accessing Saved Donor Records

### View records in a table:
```bash
python view_donors.py
```

### Search records by donor name:
```bash
python view_donors.py --search "Neeraj"
```

### Export all records to CSV:
```bash
python view_donors.py --export
```
*(Exports to `donors_export.csv` which can be opened in Excel or Google Sheets)*

---

## Benchmark & Compare Speech Models

Test and compare **AI4Bharat**, **Vakyansh**, and **Faster Whisper** side-by-side on the exact same sentence:

```bash
# Speak a test sentence into your microphone:
python compare_models.py

# Or test against an existing audio WAV file:
python compare_models.py --audio test_sentence.wav
```

---

## Project Structure

```
prescreening donor/
├── prescreener.py      # Main entry point (run this for interview)
├── database.py         # SQLite database connector & schema
├── view_donors.py      # CLI tool to view, search & export records
├── tts_generator.py    # Generates question audio files
├── requirements.txt    # Python dependencies
├── photo.jpg           # Avatar image
├── tts_audio/          # Question WAV files
├── results/            # Cached SadTalker avatar videos
├── donor_data.db       # SQLite Database containing all donor records
└── donor_data/         # JSON archives per session
```
