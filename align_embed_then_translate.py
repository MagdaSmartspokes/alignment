#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
DE↔EN Alignment mit Embeddings + Übersetzungs-Fallback (Ollama)

Voraussetzungen:
- Ordnerstruktur:
    BASIS/
      DE/*.txt   (deutsche Dateien)
      EN/*.txt   (englische Dateien)
      align_embed_then_translate.py

- Python-Pakete:
    pip install torch sentence-transformers pandas requests

Aufruf-Beispiele:
    python align_embed_then_translate.py --dir "Q:\\WORKSPACE\\...\\fits" --ollama-model llama3.2
    python align_embed_then_translate.py --dir "Q:\\...\\fits" --ollama-model llama3.2 --map "Q:\\...\\fits\\beste_zuordnung_en_vs_en_word.csv"
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import pandas as pd
import requests
from sentence_transformers import SentenceTransformer, util

# ================== Konfiguration ==================

# Embedding-Modell (multilingual, gut für DE/EN)
EMBED_MODEL_DEFAULT = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

# Ollama
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_MODEL_DEFAULT = "llama3.1:8b"
OLLAMA_TIMEOUT = 120

# Regex
RE_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
RE_MAIL = re.compile(r"[\w.\-+]+@[\w.\-]+\.[A-Za-z]{2,}", re.I)
RE_ONLYS = re.compile(r"^[^\w\s]+$", re.U)
RE_SORRY = re.compile(r"\b(i'?m\s+sorry|cannot|can'?t|unable|not\s+(a\s+)?valid)\b", re.I)

# einfache Stoppwörter für Spracherkennung
EN_STOP = {
    "the", "and", "of", "to", "in", "is", "for", "on", "with", "as", "by",
    "an", "or", "be", "are", "from", "that", "this", "it", "at", "your",
    "we", "you", "not", "can", "will", "have"
}
DE_STOP = {
    "der", "die", "das", "und", "oder", "nicht", "für", "mit", "auf", "ist",
    "sind", "im", "in", "von", "den", "dem", "wir", "sie", "du", "eine",
    "einen", "einem", "einer", "als", "zu"
}

# Penalties
PUNCT_PENALTY_FACTOR = 0.8          # z.B. 0.8 = 20% Abschlag bei unterschiedlicher Punktzahl
LENGTH_PENALTY_FACTOR = 0.7         # z.B. 0.7 = 30% Abschlag bei großer Längendifferenz
LENGTH_PENALTY_THRESHOLD = 0.40     # ab 40% relativer Längendifferenz wird gepenalt
LENGTH_DIFF_TRIGGER_FOR_FALLBACK = 0.40  # ab dieser Längendifferenz zusätzlich Ollama versuchen


# ================== Hilfsfunktionen: Text ==================

def normalize(s: str) -> str:
    """Trimmt und reduziert Mehrfachspaces auf einen."""
    return re.sub(r"\s+", " ", (s or "").strip())


def read_lines_from_txt(path: Path) -> List[str]:
    """Liest eine TXT-Datei, splittet nach Zeilen, normalisiert und entfernt Leerzeilen."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    raw_lines = re.split(r"[\r\n]+", text)
    lines: List[str] = []
    for l in raw_lines:
        t = normalize(l)
        if t:
            lines.append(t)
    return lines


def dedupe_preserve_order(lines: List[str]) -> List[str]:
    """Entfernt Duplikate (case-insensitiv), behält erste Vorkommen."""
    seen = set()
    out: List[str] = []
    for l in lines:
        low = l.lower()
        if low in seen:
            continue
        seen.add(low)
        out.append(l)
    return out


def tokens(s: str) -> List[str]:
    return [t.lower() for t in re.findall(r"[A-Za-z0-9]+", s or "")]


def is_probably_german(s: str) -> bool:
    """Grobe Heuristik, um deutsche Zeilen zu erkennen."""
    if not s:
        return False
    low = s.lower()
    if any(ch in low for ch in ("ä", "ö", "ü", "ß")):
        return True
    toks = tokens(low)
    if not toks:
        return False
    de_hits = sum(1 for t in toks if t in DE_STOP)
    en_hits = sum(1 for t in toks if t in EN_STOP)
    return de_hits >= en_hits + 2


def is_probably_english(s: str) -> bool:
    """Grobe Heuristik, um englische Zeilen zu erkennen."""
    if not s:
        return False
    low = s.lower()
    if any(ch in low for ch in ("ä", "ö", "ü", "ß")):
        return False
    toks = tokens(low)
    if not toks:
        return False
    en_hits = sum(1 for t in toks if t in EN_STOP)
    de_hits = sum(1 for t in toks if t in DE_STOP)
    return en_hits >= de_hits


def strip_en_exact_duplicates_by_de(
    de_lines: List[str],
    en_lines: List[str],
    case_sensitive: bool = True
) -> Tuple[List[str], int]:
    """
    Entfernt in EN alle Zeilen, die 1:1 identisch auch in DE vorkommen.
    Gibt (gefilterte_en_lines, entfernte_anzahl) zurück.
    """
    def norm(s: str) -> str:
        t = (s or "").strip()
        return t if case_sensitive else t.lower()

    de_norms = {norm(s) for s in de_lines if (s or "").strip()}
    cleaned: List[str] = []
    removed = 0
    for s in en_lines:
        if (s or "").strip() and norm(s) in de_norms:
            removed += 1
            continue
        cleaned.append(s)
    return cleaned, removed


def count_sentence_points(s: str) -> int:
    """Zählt Satzpunkte – hier bewusst nur '.' wie gewünscht."""
    return s.count(".")


def length_diff_ratio(a: str, b: str) -> float:
    """
    Relative Längendifferenz (0..1) anhand der Zeichenanzahl.
    0 = identische Länge, 1 = maximal verschieden.
    """
    la, lb = len(a), len(b)
    if la == 0 and lb == 0:
        return 0.0
    return abs(la - lb) / max(la, lb)


# ================== Übersetzung via Ollama ==================

def trivial_translation_rule(s: str) -> Optional[str]:
    """
    Schnelle Abkürzungen:
      - leer -> ""
      - nur Sonderzeichen -> unverändert
      - nur URL/E-Mail -> unverändert
      - Von:/An:/Betreff: -> feste Übersetzung
      - Ja/Nein -> Yes/No
    """
    t = (s or "").strip()
    if not t:
        return ""
    t = re.sub(r"\s+:\s*$", ":", t)  # "An  :" -> "An:"
    if RE_ONLYS.match(t):
        return t
    if RE_MAIL.fullmatch(t) or RE_URL.fullmatch(t):
        return t
    low = t.lower()
    if low == "von:":
        return "From:"
    if low == "an:":
        return "To:"
    if low == "betreff:":
        return "Subject:"
    if low in ("ja", "nein"):
        return "Yes" if low == "ja" else "No"
    return None


def _take_json_en(text: str) -> str:
    """
    Erwartet {"en":"..."}; wenn das Modell spinnt, nimm 1. Zeile ohne Entschuldigungen.
    """
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "en" in obj:
            return str(obj["en"]).strip()
    except Exception:
        pass
    first = (text or "").strip().splitlines()[0].strip()
    if RE_SORRY.search(first):
        return ""
    return first


def translate_with_ollama(
    sentence: str,
    model: str,
    temperature: float = 0.0,
    retries: int = 3,
    backoff_s: float = 0.6
) -> str:
    """
    German → English, wörtlich. Gibt NUR die Übersetzung zurück.
    Links/E-Mails im Satz bleiben erhalten, der Rest wird übersetzt.
    """
    # 0) triviale Fälle
    tv = trivial_translation_rule(sentence)
    if tv is not None:
        return tv

    system = (
        "You are a professional German→English translator.\n"
        "Your task is to produce a literal, grammatically correct English translation.\n"
        'Return ONLY JSON in this exact format: {"en": "..."}\n\n'
        "STRICT RULES:\n"
        "• Translate EVERYTHING that is in German into English.\n"
        "• If a URL or email appears INSIDE a sentence, keep ONLY that element unchanged, "
        "  but translate all surrounding text.\n"
        "• If the sentence is ONLY a URL or ONLY an email, return it unchanged.\n"
        "• Do NOT return the German sentence.\n"
        "• Do NOT apologize or explain.\n"
        "• Do NOT include examples or comments.\n"
        "• Preserve punctuation and spacing.\n"
    )

    shots = (
        'German: "Von:"\nEnglish (JSON): {"en":"From:"}\n'
        'German: "An:"\nEnglish (JSON): {"en":"To:"}\n'
        'German: "Betreff:"\nEnglish (JSON): {"en":"Subject:"}\n'
        'German: "http://example.com"\nEnglish (JSON): {"en":"http://example.com"}\n'
        'German: "Dieser Link ist unsicher: http://example.com"\n'
        'English (JSON): {"en":"This link is insecure: http://example.com"}\n'
    )

    payload = {
        "model": model,
        "system": system,
        "prompt": f"{shots}\nGerman: {sentence}\nEnglish (JSON):",
        "format": "json",
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": 1.0,
            "mirostat": 0,
            "repeat_penalty": 1.05,
            "num_predict": 200
        },
    }

    for _ in range(retries):
        try:
            r = requests.post(OLLAMA_URL, json=payload, timeout=OLLAMA_TIMEOUT)
            r.raise_for_status()
            raw = r.json().get("response", "")
            out = _take_json_en(raw)
            if out and not RE_SORRY.search(out):
                return out.strip()
        except Exception:
            import time
            time.sleep(backoff_s)
            continue

    # Fallback: lieber den Ausgangstext zurückgeben als gar nichts
    return sentence


# ================== Alignment pro Datei ==================

def align_file(
    de_path: Path,
    en_path: Path,
    embed_model: SentenceTransformer,
    min_score: float,
    fallback_if_below: float,
    use_ollama: bool,
    ollama_model: str,
) -> List[Dict]:
    print(f"\n🔹 Datei: {de_path.name}  (DE: {de_path.name}, EN: {en_path.name})")

    # 1) DE & EN einlesen
    de_lines_raw = read_lines_from_txt(de_path)
    de_lines = dedupe_preserve_order(de_lines_raw)

    en_lines_raw = read_lines_from_txt(en_path)
    # exakte Duplikate zwischen DE und EN löschen
    en_lines_1, removed = strip_en_exact_duplicates_by_de(de_lines, en_lines_raw, case_sensitive=True)
    if removed:
        print(f"  – {removed} 1:1-DE-Zeilen aus EN entfernt.")
    # innerhalb EN: Duplikate raus
    en_lines_2 = dedupe_preserve_order(en_lines_1)
    # vermutete deutschen Zeilen aus EN raus
    en_lines = [l for l in en_lines_2 if not is_probably_german(l)]

    if not de_lines:
        print("  ⚠️ Keine DE-Zeilen gefunden.")
        return []
    if not en_lines:
        print("  ⚠️ Keine EN-Zeilen (nach Bereinigung) gefunden.")
        return [
            {
                "file": de_path.name,
                "de_sentence": d,
                "translated_de_en": "",
                "best_en": "",
                "score_embed": 0.0,
                "score_after_trans": 0.0,
                "final_score": 0.0,
                "method": "",
                "en_index": -1,
                "len_diff_initial": 0.0,
                "len_diff_final": 0.0,
                "punct_de": 0,
                "punct_en": 0,
                "punct_diff": 0
            }
            for d in de_lines
        ]

    # 2) EN Embeddings vorbereiten
    en_embs = embed_model.encode(en_lines, convert_to_tensor=True, show_progress_bar=False)

    results: List[Dict] = []

    for i, de_sent in enumerate(de_lines):
        de_sent_norm = normalize(de_sent)
        if not de_sent_norm:
            continue

        # --- Schritt 1: direkt embeddings mit deutschem Satz (multilingual) ---
        de_emb = embed_model.encode(de_sent_norm, convert_to_tensor=True)
        sim_scores = util.cos_sim(de_emb, en_embs)[0]  # 1 x N

        best_idx = int(sim_scores.argmax().item())
        best_score = float(sim_scores[best_idx].item())
        best_en = en_lines[best_idx]

        # Längen-Diff für initiales Match
        len_diff_initial = length_diff_ratio(de_sent_norm, best_en) if best_en else 0.0

        score_after_trans = 0.0
        final_idx = best_idx
        final_en = best_en
        final_score = best_score
        method = "embed"

        # --- Schritt 2: Immer Übersetzung holen (für QA),
        #     aber nur bei Bedarf fürs Alignment nutzen ---
        need_fallback = (best_score < fallback_if_below) or (len_diff_initial > LENGTH_DIFF_TRIGGER_FOR_FALLBACK)

        translated = ""
        if use_ollama:
            translated = translate_with_ollama(de_sent_norm, ollama_model)
            translated_norm = normalize(translated)
            if translated_norm:
                trans_emb = embed_model.encode(translated_norm, convert_to_tensor=True)
                sim_scores_trans = util.cos_sim(trans_emb, en_embs)[0]
                best_idx2 = int(sim_scores_trans.argmax().item())
                best_score2 = float(sim_scores_trans[best_idx2].item())
                best_en2 = en_lines[best_idx2]
                score_after_trans = best_score2

                # Nur wenn der ursprüngliche Match wackelig ist, darf die Übersetzung eingreifen
                if need_fallback and best_score2 > best_score:
                    final_idx = best_idx2
                    final_en = best_en2
                    final_score = best_score2
                    method = "embed+trans"

            else:
                translated = ""

        # Längen-Diff für das finale Match
        len_diff_final = length_diff_ratio(de_sent_norm, final_en) if final_en else len_diff_initial

        # --- Sentence-Punkt-Analyse ---
        punct_de = count_sentence_points(de_sent_norm)
        punct_en = count_sentence_points(final_en) if final_en else 0
        punct_diff = abs(punct_de - punct_en)

        # --- Penalties in den Score einrechnen ---
        if final_score > 0:
            # Längen-Penalty
            if len_diff_final > LENGTH_PENALTY_THRESHOLD:
                final_score *= LENGTH_PENALTY_FACTOR
            # Punktzahl-Penalty
            if punct_diff > 0:
                final_score *= PUNCT_PENALTY_FACTOR

        # Score-Filter: wenn final_score < min_score → lieber als "none" markieren
        if final_score < min_score:
            final_idx = -1
            final_en = ""
            method = "none"

        results.append(
            {
                "file": de_path.name,
                "de_sentence": de_sent,
                "translated_de_en": translated,
                "best_en": final_en,
                "score_embed": round(best_score, 4),
                "score_after_trans": round(score_after_trans, 4),
                "final_score": round(final_score, 4),
                "method": method,
                "en_index": final_idx,
                "len_diff_initial": round(len_diff_initial, 4),
                "len_diff_final": round(len_diff_final, 4),
                "punct_de": punct_de,
                "punct_en": punct_en,
                "punct_diff": punct_diff
            }
        )

    return results


# ================== Mapping laden ==================

def load_mapping_pairs(csv_path: Path) -> List[Tuple[str, str]]:
    """
    Lädt Zuordnung aus einer CSV.
    Erwartung:
      - mindestens 2 Spalten
      - bevorzugt Spaltennamen mit 'de' und 'en' im Namen
      - sonst werden einfach die ersten beiden Spalten genommen

    Rückgabe: Liste von (de_filename, en_filename)
    """
    df = pd.read_csv(csv_path)
    cols = list(df.columns)
    if len(cols) < 2:
        raise ValueError(f"Zuordnungsdatei {csv_path} hat weniger als 2 Spalten.")

    de_candidates = [c for c in cols if "de" in c.lower()]
    en_candidates = [c for c in cols if "en" in c.lower()]

    if de_candidates and en_candidates:
        col_de = de_candidates[0]
        col_en = en_candidates[0]
    else:
        # Fallback: einfach erste beiden Spalten
        col_de, col_en = cols[0], cols[1]

    print(f"📑 Verwende Mapping aus {csv_path.name}: DE-Spalte = {col_de!r}, EN-Spalte = {col_en!r}")

    pairs: List[Tuple[str, str]] = []
    for _, row in df.iterrows():
        de_name = str(row[col_de]).strip()
        en_name = str(row[col_en]).strip()
        if not de_name or not en_name:
            continue
        pairs.append((de_name, en_name))
    return pairs


# ================== Main ==================

def main():
    parser = argparse.ArgumentParser(
        description="DE↔EN Alignment mit Sentence-Transformer Embeddings und Ollama-Fallback"
    )
    parser.add_argument(
        "--dir",
        default=".",
        help="Basisordner, der Unterordner DE/ und EN/ enthält (Default: aktueller Ordner).",
    )
    parser.add_argument(
        "--embed-model",
        default=EMBED_MODEL_DEFAULT,
        help=f"Sentence-Transformer Modell (Default: {EMBED_MODEL_DEFAULT})",
    )
    parser.add_argument(
        "--ollama-model",
        default=OLLAMA_MODEL_DEFAULT,
        help=f"Ollama Modell für Übersetzungs-Fallback (Default: {OLLAMA_MODEL_DEFAULT})",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.50,
        help="Minimale End-Similarity, damit ein Match akzeptiert wird (darunter → none).",
    )
    parser.add_argument(
        "--fallback-if-below",
        type=float,
        default=0.60,
        help="Wenn Embedding-Score darunter liegt, wird Übersetzungs-Fallback versucht.",
    )
    parser.add_argument(
        "--out",
        default="align_result",
        help="Basisname der Output-Dateien (ohne Endung, Default: align_result).",
    )
    parser.add_argument(
        "--map",
        default=None,
        help="(Optional) Pfad zu einer Zuordnungs-CSV (z.B. beste_zuordnung_en_vs_en_word.csv).",
    )

    args = parser.parse_args()

    base = Path(args.dir)
    de_dir = base / "DE"
    en_dir = base / "EN"

    if not de_dir.exists() or not en_dir.exists():
        sys.exit(f"❌ Unterordner 'DE' und/oder 'EN' wurden im Basisordner {base} nicht gefunden.")

    # Mapping-Datei bestimmen
    map_path: Optional[Path] = None
    if args.map:
        mp = Path(args.map)
        if not mp.is_file():
            sys.exit(f"❌ Angegebene Zuordnungsdatei nicht gefunden: {mp}")
        map_path = mp
    else:
        auto_map = base / "beste_zuordnung_en_vs_en_word.csv"
        if auto_map.is_file():
            map_path = auto_map

    print(f"📂 Basisordner: {base}")
    print(f"   DE: {de_dir}")
    print(f"   EN: {en_dir}")
    print(f"🧠 Embedding-Modell: {args.embed_model}")
    print(f"🤖 Ollama-Modell   : {args.ollama_model}")
    print(f"   min_score       : {args.min_score}")
    print(f"   fallback_if_below: {args.fallback_if_below}")
    if map_path:
        print(f"🔗 Mapping-Datei   : {map_path}")
    else:
        print("🔗 Mapping-Datei   : keine (Paare nach identischem Dateinamen)")

    # Embedding-Modell laden
    print("\n🔁 Lade Sentence-Transformer Modell (kann beim ersten Mal etwas dauern)...")
    embed_model = SentenceTransformer(args.embed_model)

    # Dateilisten aufbauen
    de_files = {p.name: p for p in de_dir.glob("*.txt")}
    en_files = {p.name: p for p in en_dir.glob("*.txt")}

    # Paare bestimmen
    pairs: List[Tuple[Path, Path]] = []

    if map_path:
        try:
            mapped_pairs = load_mapping_pairs(map_path)
        except Exception as e:
            sys.exit(f"❌ Fehler beim Lesen der Mapping-Datei: {e}")

        for de_name, en_name in mapped_pairs:
            if de_name not in de_files:
                print(f"  ⚠️ DE-Datei aus Mapping nicht gefunden (übersprungen): {de_name}")
                continue
            if en_name not in en_files:
                print(f"  ⚠️ EN-Datei aus Mapping nicht gefunden (übersprungen): {en_name}")
                continue
            pairs.append((de_files[de_name], en_files[en_name]))

        if not pairs:
            sys.exit("❌ Mapping-Datei ergab keine gültigen DE/EN-Paare (Dateien fehlen?)")
    else:
        common_names = sorted(set(de_files) & set(en_files))
        if not common_names:
            sys.exit("❌ Keine gemeinsamen Dateinamen in DE/ und EN/ gefunden (z.B. slide10.txt in beiden).")
        for name in common_names:
            pairs.append((de_files[name], en_files[name]))

    all_rows: List[Dict] = []

    for de_path, en_path in pairs:
        rows = align_file(
            de_path=de_path,
            en_path=en_path,
            embed_model=embed_model,
            min_score=args.min_score,
            fallback_if_below=args.fallback_if_below,
            use_ollama=True,
            ollama_model=args.ollama_model,
        )
        all_rows.extend(rows)

    if not all_rows:
        sys.exit("⚠️ Keine Ergebnisse – eventuell keine verwertbaren Sätze gefunden.")

    # Speichern
    out_csv = base / f"{args.out}.csv"
    out_json = base / f"{args.out}.json"

    df = pd.DataFrame(all_rows)
    df.to_csv(out_csv, index=False, encoding="utf-8")
    out_json.write_text(json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n✅ Fertig!")
    print(f"   CSV : {out_csv}")
    print(f"   JSON: {out_json}")


if __name__ == "__main__":
    main()
