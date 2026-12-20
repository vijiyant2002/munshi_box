import os
import re
import time
import tracemalloc
import pandas as pd
import whisper
import jiwer
from rapidfuzz import fuzz
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

# ==========================================
# 1. PATHS MATCHING YOUR MUNSHI-BOX FOLDER
# ==========================================
EXCEL_FILE = "SEGMENTS_P1.csv"
AUDIO_FOLDER = os.path.join("Segments", "Segments_P1")
OUTPUT_CSV = "exp1_p1_whisper_gpt4omini.csv"
WHISPER_SIZE = "small"       # Options: tiny, base, small, medium
LLM_MODEL = "gpt-4o-mini"

# ==========================================
# 2. SETUP & HELPER FUNCTIONS
# ==========================================
load_dotenv()
client = OpenAI()

class LedgerItem(BaseModel):
    item_name: str
    quantity: float
    price: float
    total_price: float

def clean_for_comparison(text) -> str:
    """Lowercases text, removes bracketed hints like (55), and strips punctuation."""
    if pd.isna(text):
        return ""
    text = re.sub(r"\([^)]*\)", "", str(text))
    text = re.sub(r"[^\w\s]", "", text.lower())
    return " ".join(text.split())

def find_audio_file(folder: str, base_name: str):
    """Finds seg1_p1.mp3 (or .wav / .m4a) inside Segments/Segments_P1."""
    for ext in [".mp3", ".wav", ".m4a", ".ogg"]:
        candidate = os.path.join(folder, base_name + ext)
        if os.path.exists(candidate):
            return candidate
    direct = os.path.join(folder, base_name)
    return direct if os.path.exists(direct) else None

# ==========================================
# 3. LOAD EXCEL & WHISPER MODEL
# ==========================================
print(f"1. Reading {EXCEL_FILE}...")
df = pd.read_csv(EXCEL_FILE)

# Skip the 'grand_total' summary row and blank rows
df = df[df["audio_file"].notna()]
df = df[~df["audio_file"].astype(str).str.lower().str.contains("grand_total")]

print(f"2. Loading Whisper ({WHISPER_SIZE}) model...")
asr_model = whisper.load_model(WHISPER_SIZE)

results = []

# ==========================================
# 4. RUN EACH AUDIO SEGMENT & GRADE IT
# ==========================================
for idx, row in df.iterrows():
    seg_name = str(row["audio_file"]).strip()
    audio_path = find_audio_file(AUDIO_FOLDER, seg_name)

    if not audio_path:
        print(f"  [!] Missing audio file for {seg_name} in {AUDIO_FOLDER} — skipping")
        continue

    print(f"  Processing {seg_name} ({audio_path})...")
    tracemalloc.start()

    # Step A: Whisper listens to audio
    t0 = time.perf_counter()
    asr_out = asr_model.transcribe(audio_path)
    ai_transcript = asr_out["text"].strip()
    asr_ms = (time.perf_counter() - t0) * 1000

    # Step B: GPT-4o-mini extracts structured fields
    t1 = time.perf_counter()
    completion = client.beta.chat.completions.parse(
        model=LLM_MODEL,
        temperature=0.0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an Indian shopkeeper ledger assistant. Extract 4 fields from Hinglish speech: "
                    "item_name (in lowercase English, e.g., 'calculator', 'battery cell', 'stick notes'), "
                    "quantity (number), price (unit price in INR), and total_price (quantity * price). "
                    "Handle Hindi numbers (e.g., bara=12, pachpan=55, ek so pethis=135, "
                    "char hazar no so ninanawe=4999) and speaker self-corrections (e.g., 'pethis nahi pachpan' -> 55)."
                ),
            },
            {"role": "user", "content": ai_transcript},
        ],
        response_format=LedgerItem,
    )
    ai_fields = completion.choices[0].message.parsed
    llm_ms = (time.perf_counter() - t1) * 1000

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Step C: Compare AI vs. Human Gold Standard 
    gold_text = clean_for_comparison(row["transcription"])
    pred_text = clean_for_comparison(ai_transcript)
    wer = jiwer.wer(gold_text, pred_text) if gold_text else 0.0
    asr_acc_pct = round(max(0.0, (1.0 - wer) * 100), 1)

    gold_item = clean_for_comparison(row["item_name"])
    pred_item = clean_for_comparison(ai_fields.item_name)
    item_match = int(gold_item == pred_item)
    item_similarity = round(fuzz.ratio(gold_item, pred_item), 1)

    gold_qty = float(row["quantity"])
    qty_match = int(abs(gold_qty - ai_fields.quantity) < 0.01)

    gold_price = float(str(row["price"]).replace(",", ""))
    price_match = int(abs(gold_price - ai_fields.price) < 0.01)

    raw_total = str(row["total_price"]).strip()
    if raw_total == "?" or pd.isna(row["total_price"]):
        total_match = None
    else:
        gold_total = float(raw_total.replace(",", ""))
        total_match = int(abs(gold_total - ai_fields.total_price) < 0.01)

    results.append({
        "audio_file": seg_name,
        "asr_latency_ms": round(asr_ms, 1),
        "llm_latency_ms": round(llm_ms, 1),
        "total_latency_ms": round(asr_ms + llm_ms, 1),
        "peak_ram_mb": round(peak_bytes / (1024 * 1024), 2),
        "human_transcript": row["transcription"],
        "ai_transcript": ai_transcript,
        "asr_wer": round(wer, 3),
        "asr_accuracy_pct": asr_acc_pct,
        "human_item": row["item_name"],
        "ai_item": ai_fields.item_name,
        "item_exact_match": item_match,
        "item_fuzzy_pct": item_similarity,
        "human_qty": gold_qty,
        "ai_qty": ai_fields.quantity,
        "qty_match": qty_match,
        "human_price": gold_price,
        "ai_price": ai_fields.price,
        "price_match": price_match,
        "human_total": raw_total,
        "ai_total": ai_fields.total_price,
        "total_match": total_match,
    })

# ==========================================
# 5. SAVE RESULTS & PRINT SUMMARY SCORECARD
# ==========================================
out_df = pd.DataFrame(results)
out_df.to_csv(OUTPUT_CSV, index=False)

print("\n================ P1 SUMMARY SCORECARD ================")
print(f"Segments Evaluated      : {len(out_df)}")
print(f"Avg ASR Accuracy        : {out_df['asr_accuracy_pct'].mean():.1f}%")
print(f"Item Name Exact Match   : {out_df['item_exact_match'].mean() * 100:.1f}%")
print(f"Quantity Accuracy       : {out_df['qty_match'].mean() * 100:.1f}%")
print(f"Unit Price Accuracy     : {out_df['price_match'].mean() * 100:.1f}%")
print(f"Total Price Accuracy    : {out_df['total_match'].dropna().mean() * 100:.1f}%")
print(f"Avg Total Latency       : {out_df['total_latency_ms'].mean():.1f} ms")
print(f"Saved full table to     : {OUTPUT_CSV}")