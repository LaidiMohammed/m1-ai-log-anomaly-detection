"""Local LLM explanations of flagged HDFS_v1 blocks via Ollama.

Input comes from evaluate(): flagged blocks have y_pred == 1 and
recon_error > threshold. The model must answer with strict JSON containing
why_atypical, probable_cause and severity (1-5). All inference is local;
no data is sent to any external service.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter

import requests

from .config import Config

CSV_COLUMNS = [
    "block_id", "recon_error", "why_atypical",
    "probable_cause", "severity", "ollama_status",
]


def build_prompt(sequence: dict) -> str:
    """Build a French prompt requesting strict JSON with three keys."""
    # Compress repeated templates so the reasoning model spends its token
    # budget on the analysis, not on re-reading duplicated events.
    counts = Counter(sequence["templates"])
    events = "\n".join(f"{count}x {template}" for template, count in counts.items())
    return f"""Tu es un analyste cybersécurité. Voici la séquence de templates d'événements HDFS d'un bloc signalé comme atypique (erreur de reconstruction {sequence['reconstruction_error']}, seuil {sequence['threshold']}).

Séquence d'événements :
{events}

Réponds UNIQUEMENT avec un objet JSON strict, sans texte autour ni balises Markdown, exactement sous cette forme :
{{"why_atypical": "description courte de ce qui est atypique", "probable_cause": "cause probable présentée comme une hypothèse, pas une certitude", "severity": 3}}

La valeur "severity" doit etre un entier entre 1 et 5."""


def parse_explanation(text: str) -> dict:
    """Parse and validate the strict JSON answer.

    deepseek-r1 writes a <think>...</think> reasoning block that may itself
    contain example JSON, so scan every balanced object and keep the last one
    that has all required keys.
    """
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned.strip())
    candidates: list[str] = []
    for start, char in enumerate(cleaned):
        if char != "{":
            continue
        depth = 0
        in_string = False
        escaped = False
        for end in range(start, len(cleaned)):
            current = cleaned[end]
            if in_string:
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    in_string = False
                continue
            if current == '"':
                in_string = True
            elif current == "{":
                depth += 1
            elif current == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(cleaned[start:end + 1])
                    break

    payload = None
    for candidate in reversed(candidates):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and all(
            key in parsed for key in ("why_atypical", "probable_cause", "severity")
        ):
            payload = parsed
            break
    if payload is None:
        raise ValueError("Ollama answer contains no valid JSON object with required keys")

    why = str(payload.get("why_atypical", "")).strip()
    cause = str(payload.get("probable_cause", "")).strip()
    severity = payload.get("severity")
    if isinstance(severity, bool):
        raise ValueError("severity must be an integer between 1 and 5")
    try:
        severity = int(severity)
    except (TypeError, ValueError) as exc:
        raise ValueError("severity must be an integer between 1 and 5") from exc
    if not 1 <= severity <= 5:
        raise ValueError("severity must be between 1 and 5")
    if not why or not cause:
        raise ValueError("missing why_atypical or probable_cause")
    return {
        "why_atypical": why,
        "probable_cause": cause,
        "severity": severity,
    }


def call_ollama(cfg: Config, prompt: str) -> dict:
    """Call the local Ollama generate endpoint; raise on any failure."""
    response = requests.post(
        f"{cfg.ollama_host}/api/generate",
        json={
            "model": cfg.ollama_model,
            "prompt": prompt,
            "stream": False,
            "format": "json",  # force structured output
            "options": {"temperature": 0.2, "num_predict": 2048, "num_ctx": 4096},
        },
        # CPU-only inference of deepseek-r1:8b can exceed 180 s (cold model load
        # plus reasoning tokens). Allow up to 15 minutes per explanation.
        timeout=900,
    )
    response.raise_for_status()
    return parse_explanation(response.json().get("response", ""))


def _write_csv(cfg: Config, rows: list[dict]) -> None:
    """Write the explanation CSV (headers only when rows is empty)."""
    with cfg.artifact("anomalies_with_ai_explanation.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def explain(cfg: Config) -> None:
    """Explain flagged blocks. Stage: ``explain``."""
    flagged_path = cfg.artifact("flagged_sequences.json")
    if not flagged_path.exists():
        print("[explain] No flagged_sequences.json — run the 'evaluate' stage first.")
        _write_csv(cfg, [])
        return
    flagged = json.loads(flagged_path.read_text(encoding="utf-8"))
    # Highest reconstruction error first; only the top N go to the local LLM.
    flagged = sorted(
        flagged, key=lambda item: float(item["reconstruction_error"]), reverse=True
    )
    to_explain = flagged[: cfg.max_explanations]
    not_explained = flagged[cfg.max_explanations:]

    rows: list[dict] = []
    details: list[dict] = []
    failed_at: int | None = None
    for index, sequence in enumerate(to_explain):
        print(f"[explain] block {sequence['block_id']} via {cfg.ollama_model}")
        try:
            explanation = call_ollama(cfg, build_prompt(sequence))
            status = "ok"
        except requests.exceptions.RequestException as exc:
            # Report the exact error and keep everything already explained.
            # A mid-run timeout is a per-block failure, not a total outage.
            print(f"[explain] Ollama error: {exc}")
            explanation = {"why_atypical": "", "probable_cause": "", "severity": 0}
            status = f"error: {exc}"
            failed_at = index
        except Exception as exc:
            print(f"[warn] explanation failed for {sequence['block_id']}: {exc}")
            explanation = {"why_atypical": "", "probable_cause": "", "severity": 0}
            status = f"error: {exc}"

        row = {
            "block_id": sequence["block_id"],
            "recon_error": sequence["reconstruction_error"],
            "why_atypical": explanation["why_atypical"],
            "probable_cause": explanation["probable_cause"],
            "severity": explanation["severity"],
            "ollama_status": status,
        }
        rows.append(row)
        details.append({"block_id": sequence["block_id"], "explanation": explanation, "status": status})
        # Incremental save: a server restart must not lose completed work.
        _write_csv(cfg, rows)
        if failed_at is not None:
            break

    # Remaining flagged blocks stay in the CSV with empty fields and a marker.
    remainder = to_explain[failed_at + 1:] if failed_at is not None else []
    for sequence in remainder + not_explained:
        rows.append({
            "block_id": sequence["block_id"],
            "recon_error": sequence["reconstruction_error"],
            "why_atypical": "",
            "probable_cause": "",
            "severity": 0,
            "ollama_status": "not_explained",
        })
        details.append({
            "block_id": sequence["block_id"],
            "explanation": {"why_atypical": "", "probable_cause": "", "severity": 0},
            "status": "not_explained",
        })

    explained_count = sum(1 for row in rows if row["ollama_status"] == "ok")
    print(f"[explain] explained {explained_count} of {len(flagged)} flagged")

    network_failure = any(row["ollama_status"].startswith("error:") for row in rows)
    if explained_count == 0 and network_failure:
        # Explicit requirement: unreachable LLM -> headers-only CSV.
        print("[explain] Ollama unreachable — writing CSV with headers only.")
        _write_csv(cfg, [])
        return

    _write_csv(cfg, rows)
    (cfg.artifact("explanations.json")).write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Explications locales (Ollama) — blocs signalés",
        "",
        f"- Modèle : `{cfg.ollama_model}` (100 % local).",
        "- Les causes sont des **hypothèses**, pas des vérités établies.",
        "",
    ]
    for item in details:
        explanation = item["explanation"]
        lines += [
            f"## Bloc `{item['block_id']}`",
            "",
            f"- Nature atypique : {explanation['why_atypical'] or 'n/a'}",
            f"- Cause probable (hypothèse) : {explanation['probable_cause'] or 'n/a'}",
            f"- Gravité : {explanation['severity']}/5" if explanation["severity"] else "- Gravité : n/a",
            f"- Statut : {item['status']}",
            "",
        ]
    (cfg.artifact("explanations.md")).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[explain] wrote {len(rows)} row(s) to anomalies_with_ai_explanation.csv")
