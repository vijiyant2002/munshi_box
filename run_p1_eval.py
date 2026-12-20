import os
import re
import time
import tracemalloc
from pathlib import Path
from typing import Optional

import jiwer
import pandas as pd
import whisper
from openai import OpenAI
from pydantic import BaseModel
from rapidfuzz import fuzz


# ---------------------------------------------------------------------------
# Data Schema (for OpenAI Structured Outputs)
# ---------------------------------------------------------------------------
class TransactionExtraction(BaseModel):
    item_name: str
    quantity: Optional[float] = None
    price: Optional[float] = None
    total_price: Optional[float] = None
    confirmation_text: str


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
def get_config() -> dict:
    """Centralizes all file paths and model settings in one place."""
    return {
        "csv_path": Path("SEGMENTS_P1.csv"),
        "audio_dir": Path("Segments/Segments_P1"),
        "output_excel": Path("exp1_p1_whisper_gpt4omini.xlsx"),
        "output_csv": Path("exp1_p1_whisper_gpt4omini.csv"),
        "whisper_model": "small",
        "llm_model": "gpt-4o-mini",
        "audio_extensions": (".mp3", ".wav", ".m4a", ".ogg"),
    }


# ---------------------------------------------------------------------------
# 2. Text & File Helper Functions
# ---------------------------------------------------------------------------
def normalize_text(text: object) -> str:
    """Lowercases text, removes bracketed notes like (55), and strips punctuation."""
    if pd.isna(text):
        return ""
    cleaned = str(text).lower()
    cleaned = re.sub(r"\([^)]*\)", "", cleaned)
    cleaned = re.sub(r"[^\w\s]", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_number(value: object) -> Optional[float]:
    """Safely converts a CSV cell into a float; returns None for blanks or '?'."""
    if pd.isna(value):
        return None
    text = str(value).strip()
    if text in ("", "?"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def find_audio_file(audio_dir: Path, segment_id: str, extensions: tuple) -> Optional[Path]:
    """Finds the matching audio file (e.g., seg1_p1.mp3) for a given segment ID."""
    for ext in extensions:
        candidate = audio_dir / f"{segment_id}{ext}"
        if candidate.exists():
            return candidate
    return None


# ---------------------------------------------------------------------------
# 3. Data Loading & Model Initialization
# ---------------------------------------------------------------------------
def load_gold_standard(csv_path: Path) -> pd.DataFrame:
    """Reads the gold-standard CSV and drops blank or 'grand_total' summary rows."""
    df = pd.read_csv(csv_path)
    first_col = df.columns[0]
    df = df.dropna(subset=[first_col])
    df = df[~df[first_col].astype(str).str.lower().str.contains("grand_total")]
    return df.reset_index(drop=True)


def init_models(whisper_model_name: str) -> tuple:
    """Loads the local Whisper model and initializes the OpenAI client."""
    print(f"Loading Whisper '{whisper_model_name}' model...")
    asr_model = whisper.load_model(whisper_model_name)
    llm_client = OpenAI()  # reads OPENAI_API_KEY from environment
    return asr_model, llm_client


# ---------------------------------------------------------------------------
# 4. Core AI Inference (ASR + LLM Extraction & Confirmation)
# ---------------------------------------------------------------------------
def transcribe_audio(asr_model, audio_path: Path) -> str:
    """Runs Whisper speech-to-text on a single audio file."""
    result = asr_model.transcribe(str(audio_path))
    return result["text"].strip()


def extract_transaction(
    llm_client: OpenAI, llm_model: str, transcript: str
) -> tuple:
    """Extracts structured fields and a confirmation message using OpenAI."""
    system_prompt = (
        "You extract retail transaction fields from Hinglish/Hindi-English speech transcripts. "
        "Handle self-corrections (always use the final corrected value) and return exact numbers only. "
        "If a field is not mentioned, return null. "
        "Also generate a concise 'confirmation_text' sentence that a voice assistant would read back "
        "to the shopkeeper to confirm the recorded item, quantity, price, and total."
    )
    response = llm_client.beta.chat.completions.parse(
        model=llm_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Transcript: {transcript}"},
        ],
        response_format=TransactionExtraction,
        temperature=0,
    )
    parsed = response.choices[0].message.parsed
    raw_llm_json = response.choices[0].message.content or ""
    return parsed, raw_llm_json


# ---------------------------------------------------------------------------
# 5. Grading / Metric Calculation
# ---------------------------------------------------------------------------
def numbers_match(
    pred: Optional[float], gold: Optional[float], tol: float = 0.01
) -> Optional[int]:
    """Returns 1 if numbers match within tolerance, 0 if not, or None if gold is missing."""
    if gold is None:
        return None
    if pred is None:
        return 0
    return int(abs(pred - gold) <= tol)


def evaluate_prediction(
    row: pd.Series, ai_transcript: str, pred: TransactionExtraction
) -> dict:
    """Compares AI transcript and extracted fields against one gold-standard row."""
    gold_text = normalize_text(row.get("transcription", ""))
    pred_text = normalize_text(ai_transcript)
    wer = jiwer.wer(gold_text, pred_text) if gold_text else None
    asr_acc = round((1.0 - wer) * 100, 2) if wer is not None else None

    gold_item = normalize_text(row.get("item_name", ""))
    pred_item = normalize_text(pred.item_name)
    item_exact = int(gold_item == pred_item) if gold_item else None
    item_fuzzy = round(fuzz.ratio(gold_item, pred_item), 2) if gold_item else None

    return {
        "wer": round(wer, 4) if wer is not None else None,
        "asr_accuracy_pct": asr_acc,
        "item_exact_match": item_exact,
        "item_fuzzy_pct": item_fuzzy,
        "qty_match": numbers_match(pred.quantity, parse_number(row.get("quantity"))),
        "price_match": numbers_match(pred.price, parse_number(row.get("price"))),
        "total_match": numbers_match(
            pred.total_price, parse_number(row.get("total_price"))
        ),
    }


# ---------------------------------------------------------------------------
# 6. Per-Segment Runner, Saving & Summary Printing
# ---------------------------------------------------------------------------
def process_segment(
    row: pd.Series, asr_model, llm_client: OpenAI, config: dict
) -> Optional[dict]:
    """Runs timing, memory tracking, ASR, LLM extraction, and scoring for one row."""
    segment_id = str(row.iloc[0]).strip()
    audio_path = find_audio_file(
        config["audio_dir"], segment_id, config["audio_extensions"]
    )
    if audio_path is None:
        print(f"[SKIP] Audio not found for: {segment_id}")
        return None

    tracemalloc.start()
    start_time = time.perf_counter()

    whisper_transcript = transcribe_audio(asr_model, audio_path)
    prediction, raw_llm_json = extract_transaction(
        llm_client, config["llm_model"], whisper_transcript
    )

    latency_sec = round(time.perf_counter() - start_time, 3)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_ram_mb = round(peak_bytes / (1024 * 1024), 2)

    scores = evaluate_prediction(row, whisper_transcript, prediction)

    return {
        "segment_id": segment_id,
        "gold_transcript": row.get("transcription", ""),
        "whisper_raw_output": whisper_transcript,
        "llm_confirmation_text": prediction.confirmation_text,
        "llm_raw_json": raw_llm_json,
        "gold_item": row.get("item_name", ""),
        "pred_item": prediction.item_name,
        "gold_qty": row.get("quantity", ""),
        "pred_qty": prediction.quantity,
        "gold_price": row.get("price", ""),
        "pred_price": prediction.price,
        "gold_total": row.get("total_price", ""),
        "pred_total": prediction.total_price,
        "latency_sec": latency_sec,
        "peak_ram_mb": peak_ram_mb,
        **scores,
    }


def save_and_print_summary(
    results: list, output_excel: Path, output_csv: Path
) -> None:
    """Writes per-segment results to Excel and CSV, then prints average metrics."""
    if not results:
        print("No segments were processed.")
        return

    df_out = pd.DataFrame(results)
    df_out.to_excel(output_excel, index=False)
    df_out.to_csv(output_csv, index=False)
    print(f"\nSaved Excel results to: {output_excel}")
    print(f"Saved CSV results to  : {output_csv}")

    print("\n--- Summary Scorecard (Averages) ---")
    for col in [
        "asr_accuracy_pct",
        "item_exact_match",
        "item_fuzzy_pct",
        "qty_match",
        "price_match",
        "total_match",
        "latency_sec",
        "peak_ram_mb",
    ]:
        if col in df_out.columns:
            print(f"{col:20s}: {df_out[col].mean(skipna=True):.3f}")


def main() -> None:
    """Orchestrates the full evaluation pipeline from config to saved scorecard."""
    config = get_config()
    df_gold = load_gold_standard(config["csv_path"])
    asr_model, llm_client = init_models(config["whisper_model"])

    results = []
    for _, row in df_gold.iterrows():
        record = process_segment(row, asr_model, llm_client, config)
        if record is not None:
            results.append(record)

    save_and_print_summary(results, config["output_excel"], config["output_csv"])


if __name__ == "__main__":
    main()