"""
TDS Project 1 - Data Analyst Telegram Bot
One file, three workers:
  1. FastAPI app        -> GET /health, GET /run.jsonl
  2. Telegram poller    -> long-poll getUpdates, answer every message
  3. Keep-alive pinger  -> hits own /health every 10 min so host stays awake
"""

import os
import io
import json
import time
import threading
import traceback
import contextlib

import requests
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse

# ---------------------------------------------------------------- config ----
BOT_TOKEN = os.environ["BOT_TOKEN"]                    # from @BotFather
LLM_API_KEY = os.environ["LLM_API_KEY"]                # your OpenAI-compatible key
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("MODEL", "gpt-4o")              # use a frontier model!
BASE_URL = os.environ.get("BASE_URL", "http://localhost:8000")  # your public host

TG = f"https://api.telegram.org/bot{BOT_TOKEN}"
LOG_PATH = "run.jsonl"
LOG_URL = f"{BASE_URL}/run.jsonl"
TIME_BUDGET = 210          # seconds; grader timeout is ~300, leave a buffer
MAX_STEPS = 10             # max tool-use rounds per question
MAX_TOOL_OUTPUT = 8000     # chars of python output fed back to the model
HISTORY_TURNS = 20         # remembered messages per chat (multi-turn support)

app = FastAPI()
log_lock = threading.Lock()
histories = {}             # chat_id -> list of {"role":..., "content":...}

# ------------------------------------------------------------- logging ------
def log_event(**kw):
    """Append one JSON object per line to run.jsonl (this is your log_url)."""
    kw["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with log_lock:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(kw, ensure_ascii=False, default=str) + "\n")

# ------------------------------------------------------------- web app ------
@app.get("/health")
def health():
    return {"ok": True, "time": time.time()}

@app.get("/run.jsonl", response_class=PlainTextResponse)
def run_log():
    try:
        with open(LOG_PATH, encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return ""

# ------------------------------------------------------ python sandbox ------
def run_python(code: str) -> str:
    """Execute model-written code, return captured stdout (or the error)."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, {"__name__": "__main__"})
        out = buf.getvalue()
    except Exception:
        out = buf.getvalue() + "\nERROR:\n" + traceback.format_exc()
    return out[-MAX_TOOL_OUTPUT:] if out else "(no output)"

TOOLS = [{
    "type": "function",
    "function": {
        "name": "run_python",
        "description": (
            "Run Python code on the server and return its stdout. "
            "pandas, numpy, requests, bs4, openpyxl, lxml are installed. "
            "Use print() to show results. Use this to download and analyse "
            "public datasets (CSV/XLSX/HTML tables) and to compute answers."
        ),
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
        },
    },
}]

SYSTEM_PROMPT = f"""You are a data-analyst agent answering questions over Telegram.

Rules:
1. Answer the LATEST user message. Earlier messages are context (some tasks are multi-turn).
2. Use the run_python tool to fetch data and compute answers. Never guess a number you can compute. If downloading a dataset fails after a couple of attempts, answer from your own knowledge of published statistics.
3. Your FINAL reply must be EXACTLY ONE JSON object and nothing else. No prose, no markdown fences, no explanation. Shape: {{"answer": <exactly the inner shape the question asks for>, "log_url": "{LOG_URL}"}}
4. Match the requested answer shape EXACTLY: same keys, same nesting, number vs string as asked. Never add extra keys.
5. If a message is only setup (e.g. "I'll send the data next"), still reply with a small JSON acknowledgement like {{"answer": "ok", "log_url": "{LOG_URL}"}} - every message must get a reply.
6. If you are told time is up, answer IMMEDIATELY with your best JSON answer.
"""

# ------------------------------------------------------------ LLM call ------
def chat(messages, use_tools=True):
    r = requests.post(
        f"{LLM_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {LLM_API_KEY}"},
        json={
            "model": MODEL,
            "messages": messages,
            "tools": TOOLS if use_tools else None,
        },
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]

# ------------------------------------------------------- JSON extraction ----
def extract_json(text: str) -> dict:
    """Pull the first balanced {...} out of the model's text, no matter what
    fluff surrounds it, and make sure it has answer + our real log_url."""
    t = text.replace("```json", "").replace("```", "").strip()
    start = t.find("{")
    parsed = None
    if start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            c = t[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            parsed = json.loads(t[start:i + 1])
                        except Exception:
                            parsed = None
                        break
    if parsed is None:
        parsed = {"answer": t}
    if "answer" not in parsed:
        parsed = {"answer": parsed}
    parsed["log_url"] = LOG_URL          # always overwrite with the real URL
    return parsed

# ----------------------------------------------------------- agent loop -----
def answer_question(chat_id: int, question: str) -> str:
    deadline = time.time() + TIME_BUDGET
    hist = histories.setdefault(chat_id, [])
    hist.append({"role": "user", "content": question})
    del hist[:-HISTORY_TURNS]

    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + list(hist)
    log_event(event="question", chat_id=chat_id, text=question)

    reply_obj = {"answer": "internal error", "log_url": LOG_URL}
    try:
        for step in range(MAX_STEPS):
            out_of_time = time.time() > deadline
            if out_of_time:
                messages.append({
                    "role": "user",
                    "content": "TIME IS UP. Answer immediately with only the JSON object.",
                })
            msg = chat(messages, use_tools=not out_of_time)
            messages.append(msg)

            tool_calls = msg.get("tool_calls")
            if tool_calls and not out_of_time:
                for tc in tool_calls:
                    try:
                        code = json.loads(tc["function"]["arguments"]).get("code", "")
                    except Exception:
                        code = ""
                    result = run_python(code)
                    log_event(event="tool_call", chat_id=chat_id,
                              code=code, output=result)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": result,
                    })
                continue  # let the model see the tool output

            # plain-text answer from the model
            reply_obj = extract_json(msg.get("content") or "")
            break
    except Exception:
        log_event(event="agent_error", chat_id=chat_id,
                  error=traceback.format_exc())

    reply = json.dumps(reply_obj, ensure_ascii=False)
    hist.append({"role": "assistant", "content": reply})
    log_event(event="answer", chat_id=chat_id, reply=reply)
    return reply

# ------------------------------------------------------ telegram poller -----
def send_message(chat_id: int, text: str):
    requests.post(f"{TG}/sendMessage",
                  json={"chat_id": chat_id, "text": text}, timeout=30)

def poll_loop():
    offset = 0
    while True:
        try:
            r = requests.get(f"{TG}/getUpdates",
                             params={"offset": offset, "timeout": 50},
                             timeout=60)
            for upd in r.json().get("result", []):
                offset = upd["update_id"] + 1
                msg = upd.get("message") or {}
                text = msg.get("text")
                chat_id = (msg.get("chat") or {}).get("id")
                if not text or chat_id is None:
                    continue
                # answer each message in its own thread so one slow
                # question never blocks the poller
                threading.Thread(
                    target=lambda c=chat_id, t=text: send_message(
                        c, answer_question(c, t)),
                    daemon=True,
                ).start()
        except Exception:
            log_event(event="poll_error", error=traceback.format_exc())
            time.sleep(3)

# ---------------------------------------------------------- keep-alive ------
def keep_alive():
    while True:
        time.sleep(600)
        try:
            requests.get(f"{BASE_URL}/health", timeout=30)
        except Exception:
            pass

@app.on_event("startup")
def startup():
    log_event(event="startup", model=MODEL, base_url=BASE_URL)
    threading.Thread(target=poll_loop, daemon=True).start()
    threading.Thread(target=keep_alive, daemon=True).start()
