import json
import os
import sys
import time
import argparse
from pathlib import Path

import requests
from dotenv import load_dotenv

from agent import GaiaAgent

BASE_URL = "https://agents-course-unit4-scoring.hf.space"
AGENT_CODE_URL = "https://github.com/Keremcanatass-58/hf-agents-final/tree/main"
FILES_DIR = Path("downloaded_files")
RESULTS_PATH = Path("results.json")


def _request_with_retries(method: str, url: str, retries: int = 5, **kwargs):
    """HTTP request with exponential backoff retries for transient network errors."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.request(method, url, **kwargs)
            resp.raise_for_status()
            return resp
        except (requests.ConnectionError, requests.Timeout, requests.RequestException) as exc:
            last_exc = exc
            if attempt < retries - 1:
                wait = 3.0 * (attempt + 1)
                print(f"  -> Ağ hatası ({exc.__class__.__name__}), {wait:.0f}s sonra yeniden deneniyor...")
                time.sleep(wait)
            else:
                raise last_exc  # type: ignore[misc]


def fetch_questions() -> list[dict]:
    """Fetch the 20 GAIA Level 1 questions from the scoring API."""
    resp = _request_with_retries("GET", f"{BASE_URL}/questions", timeout=30)
    return resp.json()


def fetch_task_file(task_id: str, retries: int = 3) -> bytes:
    """Download the attachment associated with a task_id with retries."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(f"{BASE_URL}/files/{task_id}", timeout=30)
            resp.raise_for_status()
            return resp.content
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(2.0 * (attempt + 1))
    raise last_exc  # type: ignore[misc]


def submit_answers(username: str, answers: list[dict]) -> dict:
    """Submit all answers to the scoring API and return the score response."""
    payload = {
        "username": username,
        "agent_code": AGENT_CODE_URL,
        "answers": answers,
    }
    resp = _request_with_retries("POST", f"{BASE_URL}/submit", json=payload, timeout=60)
    return resp.json()


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Run GAIA Level 1 Evaluation")
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of new questions to solve in this run")
    parser.add_argument("--submit-only", action="store_true", help="Only submit existing results.json to scoring API")
    args = parser.parse_args()

    hf_username = os.getenv("HUGGINGFACE_USERNAME", "").strip()
    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not hf_username or hf_username == "your_huggingface_username":
        raise SystemExit("Error: Set HUGGINGFACE_USERNAME in your .env file.")
    if not gemini_api_key or gemini_api_key == "your_gemini_api_key":
        raise SystemExit("Error: Set GEMINI_API_KEY in your .env file.")

    print("Fetching questions from scoring API...")
    questions = fetch_questions()
    print(f"Loaded {len(questions)} questions.\n")

    existing_by_id: dict[str, str] = {}
    if RESULTS_PATH.exists():
        try:
            saved = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
            for row in saved:
                if row.get("submitted_answer"):
                    existing_by_id[row["task_id"]] = row["submitted_answer"]
            if existing_by_id:
                print(f"Resuming: found {len(existing_by_id)} previously solved tasks in {RESULTS_PATH}.\n")
        except Exception:
            existing_by_id = {}

    if args.submit_only:
        answers = [{"task_id": item["task_id"], "submitted_answer": existing_by_id.get(item["task_id"], "")} for item in questions]
        print("\nSubmitting answers to scoring API...")
        result = submit_answers(hf_username, answers)
        print("\n=== EVALUATION RESULT ===")
        print(f"Username       : {result.get('username')}")
        print(f"Score          : {result.get('score')}%")
        print(f"Correct        : {result.get('correct_count')} / {result.get('total_attempted')}")
        print(f"Message        : {result.get('message')}")
        print(f"Timestamp      : {result.get('timestamp')}")
        return

    agent = GaiaAgent(api_key=gemini_api_key)
    answers: list[dict] = []
    new_solved_count = 0

    for idx, item in enumerate(questions, 1):
        task_id = item["task_id"]
        question = item["question"]
        file_name = item.get("file_name") or ""

        if task_id in existing_by_id:
            ans = existing_by_id[task_id]
            answers.append({"task_id": task_id, "submitted_answer": ans})
            continue

        if args.limit > 0 and new_solved_count >= args.limit:
            print(f"Reached limit of {args.limit} new solved questions for this run. Stopping early.")
            break

        file_bytes = None
        effective_question = question
        if file_name:
            print(f"[{idx}/{len(questions)}] Downloading attachment: {file_name}")
            try:
                file_bytes = fetch_task_file(task_id)
            except requests.RequestException as exc:
                print(f"  -> Warning: could not download {file_name} ({exc})")
                effective_question = (
                    f"{question}\n\n"
                    f"[System note: Attachment '{file_name}' could not be downloaded from the server. "
                    f"Do NOT search the local filesystem for it.]"
                )

        print(f"[{idx}/{len(questions)}] Solving task {task_id}...")
        try:
            answer = agent.answer_question(
                question=effective_question,
                file_bytes=file_bytes,
                file_name=file_name or None,
                work_dir=FILES_DIR,
            )
        except Exception as exc:
            print(f"  -> Error on task {task_id}: {exc}")
            answer = ""

        print(f"  -> Answer: {answer}")
        answers.append({"task_id": task_id, "submitted_answer": answer})
        existing_by_id[task_id] = answer
        new_solved_count += 1

        # Build full answers list covering all questions
        full_answers = [{"task_id": q["task_id"], "submitted_answer": existing_by_id.get(q["task_id"], "")} for q in questions]
        RESULTS_PATH.write_text(
            json.dumps(full_answers, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        time.sleep(1.0)

    # Ensure all questions are represented in results.json
    full_answers = [{"task_id": q["task_id"], "submitted_answer": existing_by_id.get(q["task_id"], "")} for q in questions]
    RESULTS_PATH.write_text(
        json.dumps(full_answers, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nTotal solved/cached in results.json: {len([a for a in full_answers if a['submitted_answer']])} / {len(questions)}")


if __name__ == "__main__":
    main()
