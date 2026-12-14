import io
import os
import re
import time
import contextlib
import concurrent.futures
from pathlib import Path
from typing import Optional

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from google import genai
from google.genai import types


SYSTEM_PROMPT = """You are a precise AI assistant solving GAIA Benchmark Level 1 questions.
You have access to the following tools:
- `web_search(query)`: Search the web using DuckDuckGo for up-to-date facts, Wikipedia pages, papers, or references.
- `fetch_webpage(url)`: Fetch and read the main text content of a webpage URL.
- `python_repl(code)`: Execute Python code for calculations, data processing, Excel/CSV analysis, or running/analyzing scripts.

CRITICAL OUTPUT RULES (EXACT MATCH):
1. Your final response MUST contain ONLY the exact answer — nothing else.
2. Do NOT include any explanation, reasoning, preamble, labels, or "FINAL ANSWER:" prefix.
3. Do NOT wrap the answer in code blocks, quotes, markdown, backticks, or trailing tags like <rust>.
4. Do NOT add trailing punctuation such as a period (.) at the end of your answer.
5. Follow standard GAIA formatting:
   - Numbers: plain digits without commas or units unless the question explicitly asks for units or a specific format (e.g. `42`, not `42.0` or `forty-two`).
   - Text/Names: concise exact string (e.g. `Paris`, not `Paris, France` unless requested).
   - Lists: comma-separated values (e.g. `apple, banana, cherry`) unless another format is requested.
6. Verify your answer carefully using tools before responding. Never guess when you can search or compute.
"""

MIME_MAP = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".mp3": "audio/mp3",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".pdf": "application/pdf",
}


def web_search(query: str) -> str:
    """Search the web using DuckDuckGo and return top results."""
    try:
        results = DDGS().text(query, max_results=6)
        if not results:
            return "No search results found."
        formatted = []
        for i, r in enumerate(results, 1):
            title = r.get("title", "")
            href = r.get("href", "")
            body = r.get("body", "")
            formatted.append(f"[{i}] {title}\nURL: {href}\nSnippet: {body}")
        return "\n\n".join(formatted)
    except Exception as exc:
        return f"Search error: {exc}"


def fetch_webpage(url: str) -> str:
    """Fetch a webpage and extract its readable text content."""
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            )
        }
        resp = requests.get(url, headers=headers, timeout=(5, 10), stream=True)
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "").lower()
        if "pdf" in content_type or "octet-stream" in content_type or "audio" in content_type or "image" in content_type:
            return f"Cannot parse binary content type: {content_type}"
        raw_bytes = resp.raw.read(500_000, decode_content=True)
        soup = BeautifulSoup(raw_bytes, "html.parser")
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        cleaned = "\n".join(lines)
        if len(cleaned) > 8000:
            cleaned = cleaned[:8000] + "\n...[truncated]"
        return cleaned or "Page returned empty text."
    except Exception as exc:
        return f"Fetch error: {exc}"


def python_repl(code: str) -> str:
    """Execute Python code and return stdout output or any error."""
    stdout_buf = io.StringIO()
    env = {"__builtins__": __builtins__}
    try:
        with contextlib.redirect_stdout(stdout_buf):
            exec(code, env)
        output = stdout_buf.getvalue().strip()
        return output if output else "Executed successfully (no stdout)."
    except Exception as exc:
        return f"Python error: {type(exc).__name__}: {exc}"


def _format_excel_preview(file_path: Path) -> str:
    """Extract a readable text preview of all sheets in an Excel workbook."""
    try:
        import pandas as pd

        excel_file = pd.ExcelFile(file_path)
        sections = []
        for sheet in excel_file.sheet_names:
            df = excel_file.parse(sheet)
            sections.append(f"--- Sheet: {sheet} ---\n{df.to_string(index=False)}")
        preview = "\n\n".join(sections)
        if len(preview) > 12000:
            preview = preview[:12000] + "\n...[truncated]"
        return preview
    except Exception as exc:
        return f"Could not parse Excel file automatically: {exc}"


def clean_answer(raw: str) -> str:
    """Normalize the model's final output for GAIA exact-match evaluation, stripping markdown blocks and tags."""
    text = (raw or "").strip()

    # Strip trailing LLM artifacts like <rust>, <python>, etc.
    text = re.sub(r"<[a-zA-Z0-9_-]+>\s*$", "", text).strip()

    # Strip markdown code blocks if present
    code_block_match = re.search(r"```(?:python|json|txt|sh)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if code_block_match:
        text = code_block_match.group(1).strip()

    text = re.sub(r"^(?:FINAL ANSWER|Final Answer|Answer)\s*:\s*", "", text).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'", "`"):
        text = text[1:-1].strip()
    if "\n" not in text and text.endswith("."):
        text = text[:-1].strip()

    # Final cleanup of any remaining trailing tags or markdown wrappers
    text = re.sub(r"<[a-zA-Z0-9_-]+>\s*$", "", text).strip()
    return text


class GaiaAgent:
    """Lightweight cloud-API GAIA agent powered by Gemini Flash models."""

    DEFAULT_MODELS = [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
    ]

    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-3.5-flash-lite"):
        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError("GEMINI_API_KEY is not set.")
        self.client = genai.Client(api_key=resolved_key)
        self.model = model
        self.fallback_models = [model] + [m for m in self.DEFAULT_MODELS if m != model]
        self.tools = [web_search, fetch_webpage, python_repl]
        self.tool_map = {fn.__name__: fn for fn in self.tools}

    def _build_user_parts(
        self,
        question: str,
        file_bytes: Optional[bytes] = None,
        file_name: Optional[str] = None,
        work_dir: Optional[Path] = None,
    ) -> list:
        """Build multimodal content parts for Gemini from question and optional attachment."""
        parts: list = []
        prompt_text = f"Question:\n{question}"

        if file_bytes is not None and file_name:
            ext = Path(file_name).suffix.lower()
            saved_path = None
            if work_dir is not None:
                work_dir.mkdir(parents=True, exist_ok=True)
                saved_path = work_dir / file_name
                saved_path.write_bytes(file_bytes)

            if ext in MIME_MAP:
                mime_type = MIME_MAP[ext]
                parts.append(types.Part.from_bytes(data=file_bytes, mime_type=mime_type))
                prompt_text += f"\n\nAttached file: {file_name} (provided as {mime_type} input)."
            elif ext in (".xlsx", ".xls"):
                if saved_path is not None:
                    preview = _format_excel_preview(saved_path)
                    prompt_text += (
                        f"\n\nAttached Excel file: {file_name}\n"
                        f"Local path (accessible in python_repl): {saved_path.as_posix()}\n"
                        f"Contents:\n{preview}"
                    )
            else:
                decoded = file_bytes.decode("utf-8", errors="replace")
                if len(decoded) > 15000:
                    decoded = decoded[:15000] + "\n...[truncated]"
                path_note = (
                    f"\nLocal path (accessible in python_repl): {saved_path.as_posix()}"
                    if saved_path is not None
                    else ""
                )
                prompt_text += f"\n\nAttached file ({file_name}):{path_note}\n```\n{decoded}\n```"

        parts.append(prompt_text)
        return parts

    def _generate_with_retry(self, contents: list, config: types.GenerateContentConfig, retries: int = 4):
        """Call Gemini generate_content with backoff and automatic fallback on daily quota exhaustion."""
        delay = 3.0
        for attempt in range(retries):
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            try:
                future = pool.submit(
                    self.client.models.generate_content,
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                return future.result(timeout=25)
            except concurrent.futures.TimeoutError:
                if attempt == retries - 1:
                    return None
                time.sleep(delay)
                delay *= 2
            except Exception as exc:
                msg = str(exc)
                low = msg.lower()
                if "generaterequestsperday" in low or "perday" in low:
                    next_models = [m for m in self.fallback_models if m != self.model]
                    if next_models:
                        self.model = next_models[0]
                        self.fallback_models = next_models
                        continue
                is_transient = any(k in low for k in ("429", "quota", "rate", "resource_exhausted", "503", "500", "http/1.1"))
                if attempt == retries - 1 or not is_transient:
                    return None
                time.sleep(delay)
                delay *= 2
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
        return None

    def answer_question(
        self,
        question: str,
        file_bytes: Optional[bytes] = None,
        file_name: Optional[str] = None,
        work_dir: Optional[Path] = None,
        max_steps: int = 12,
    ) -> str:
        """Run the tool-calling loop and return the exact-match answer string."""
        user_parts = self._build_user_parts(question, file_bytes, file_name, work_dir)
        contents = [types.Content(role="user", parts=[
            p if isinstance(p, types.Part) else types.Part.from_text(text=p)
            for p in user_parts
        ])]

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=self.tools,
            temperature=0.0,
        )

        for _ in range(max_steps):
            response = self._generate_with_retry(contents, config)
            if response is None:
                return "unknown"
            candidate = response.candidates[0]
            model_content = candidate.content
            contents.append(model_content)

            function_calls = [
                part.function_call
                for part in (model_content.parts or [])
                if part.function_call is not None
            ]

            if not function_calls:
                raw_text = response.text or ""
                return clean_answer(raw_text)

            tool_response_parts = []
            for fc in function_calls:
                fn = self.tool_map.get(fc.name)
                if fn is None:
                    result = f"Unknown tool: {fc.name}"
                else:
                    args = dict(fc.args or {})
                    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                    try:
                        future = pool.submit(fn, **args)
                        result = future.result(timeout=25)
                    except concurrent.futures.TimeoutError:
                        result = f"Tool timeout: {fc.name} exceeded 25s"
                    except Exception as exc:
                        result = f"Tool error: {exc}"
                    finally:
                        pool.shutdown(wait=False, cancel_futures=True)
                tool_response_parts.append(
                    types.Part.from_function_response(
                        name=fc.name,
                        response={"result": str(result)},
                    )
                )
            contents.append(types.Content(role="user", parts=tool_response_parts))

        # Fallback if max_steps reached without final text
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text="Provide your final exact answer now, with no explanation, no code blocks, and no tags.")],
            )
        )
        final_resp = self._generate_with_retry(
            contents,
            types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.0),
        )
        if final_resp is None:
            return "unknown"
        return clean_answer(final_resp.text or "")
