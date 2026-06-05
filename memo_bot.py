import json
import os
import re
import subprocess
from pathlib import Path

ENV_FILE = Path(".env")


def load_env(path: Path) -> dict:
    env = {}
    if not path.exists():
        return env

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip().strip('"').strip("'")
    return env


env = load_env(ENV_FILE)

MEMORY_FILE = Path(env.get("MEMORY_FILE") or os.getenv("MEMORY_FILE") or "memory.json")
MODEL_NAME = env.get("OLLAMA_MODEL_NAME") or os.getenv("OLLAMA_MODEL_NAME") or "llama2"
OLLAMA_COMMAND = env.get("OLLAMA_COMMAND") or os.getenv("OLLAMA_COMMAND") or "ollama"
MAX_MEMORY_ITEMS = int(env.get("MAX_MEMORY_ITEMS") or os.getenv("MAX_MEMORY_ITEMS") or 20)

SYSTEM_INSTRUCTION = (
    "You are a warm, helpful chatbot. "
    "Answer the user's current message directly. Do not repeat the same generic greeting for every message. "
    "Use saved memory only as helpful background, not as the whole answer. "
    "If the user asks a question, answer the question clearly. "
    "Use natural, friendly language. "
    "Return plain text only. Do not return JSON."
)

INITIAL_MEMORY = {"system": [], "human": []}


def load_memory() -> dict:
    if not MEMORY_FILE.exists():
        save_memory(INITIAL_MEMORY)
        return INITIAL_MEMORY.copy()

    with MEMORY_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_memory(memory: dict) -> None:
    MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with MEMORY_FILE.open("w", encoding="utf-8") as f:
        json.dump(memory, f, ensure_ascii=False, indent=2)


def add_memory(memory: dict, role: str, text: str) -> None:
    if role not in ("system", "human"):
        raise ValueError("Memory role must be 'system' or 'human'.")

    text = text.strip()
    if not text:
        return

    memory.setdefault(role, [])
    if text in memory[role]:
        return

    memory[role].append(text)
    if len(memory[role]) > MAX_MEMORY_ITEMS:
        memory[role] = memory[role][-MAX_MEMORY_ITEMS:]


def format_memory(memory: dict) -> str:
    parts = []
    if memory.get("system"):
        parts.append("System memory:")
        parts.extend(f"- {item}" for item in memory["system"])
    if memory.get("human"):
        parts.append("Human memory:")
        parts.extend(f"- {item}" for item in memory["human"])
    return "\n".join(parts) or "(no memory saved yet)"


def run_ollama(prompt: str) -> str:
    args = [OLLAMA_COMMAND, "run", MODEL_NAME, prompt]
    result = subprocess.run(
        args,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Ollama failed with code {result.returncode}: {result.stderr.strip()}"
        )
    return clean_model_output(result.stdout)


def clean_model_output(text: str) -> str:
    while True:
        match = re.search(r"\x1b\[(\d+)D\x1b\[K", text)
        if not match:
            break

        chars_to_remove = int(match.group(1))
        before = text[: match.start()]
        after = text[match.end() :]
        text = before[:-chars_to_remove] + after

    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    return text.strip()


def parse_json_response(text: str) -> dict:
    text = text.strip()
    if not text:
        raise ValueError("Model returned an empty response.")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return {"action": "reply", "reply": text}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            reply_match = re.search(r'"reply"\s*:\s*("(?:\\.|[^"\\])*")', text, re.DOTALL)
            if reply_match:
                try:
                    return {"action": "reply", "reply": json.loads(reply_match.group(1))}
                except json.JSONDecodeError:
                    return {"action": "reply", "reply": reply_match.group(1).strip('"')}
            return {"action": "reply", "reply": text}


def extract_reply_from_text(text: str) -> str:
    text = clean_display_text(text)

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and parsed.get("reply"):
            return clean_display_text(parsed["reply"])
    except json.JSONDecodeError:
        pass

    reply_match = re.search(r'"reply"\s*:\s*("(?:\\.|[^"\\])*")', text, re.DOTALL)
    if reply_match:
        try:
            return clean_display_text(json.loads(reply_match.group(1)))
        except json.JSONDecodeError:
            pass

    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped in {"{", "}", "[", "]"}:
            continue
        if re.match(r'"?(action|memory_entry|role|text)"?\s*:', stripped):
            continue
        if stripped.startswith(("```", "- action:", "- reply:", "- memory_entry:")):
            continue
        lines.append(stripped)

    return " ".join(lines).strip()


def clean_display_text(text: object) -> str:
    if text is None:
        return ""
    text = str(text).replace("\r\n", "\n").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    text = clean_typing_artifacts(text)
    return text.strip()


def clean_typing_artifacts(text: str) -> str:
    previous = None
    while previous != text:
        previous = text
        text = re.sub(r"\b(\w+)\s+\1\b", r"\1", text, flags=re.IGNORECASE)
        text = re.sub(r"\b(\w{1,8})\s+(\1\w+)\b", r"\2", text, flags=re.IGNORECASE)
    return text


def get_user_name(memory: dict) -> str | None:
    for item in reversed(memory.get("human", [])):
        match = re.search(r"user's name is ([^.]+)", item, re.IGNORECASE)
        if match:
            return match.group(1).strip().title()
    return None


def build_fallback_reply(user_message: str, memory: dict) -> str:
    name = get_user_name(memory)
    greeting = f"Hi {name}" if name else "Hi"

    if extract_memory_from_user_message(user_message):
        return f"{greeting}, I have saved that in memory. How can I help you next?"

    if user_message.lower() in {"hi", "hello", "hey", "hii"}:
        return f"{greeting}, how can I help you today?"

    return f"{greeting}, I am here with you. How can I help with that?"


def normalize_message(message: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", message.lower()).strip()


def small_talk_reply(user_message: str, memory: dict) -> str | None:
    message = normalize_message(user_message)
    name = get_user_name(memory)
    greeting = f"Hi {name}" if name else "Hi"

    if message in {"hi", "hello", "hey", "hii"}:
        return f"{greeting}, how can I help you today?"

    if message in {
        "how are you",
        "how r u",
        "how are u",
        "how you doing",
        "how are you doing",
    }:
        return f"{greeting}, I am doing well and ready to help. What are we working on today?"

    if message in {"thanks", "thank you", "thankyou"}:
        return "You are welcome. What would you like to do next?"

    return None


def extract_memory_from_user_message(user_message: str) -> str | None:
    message = user_message.strip()
    patterns = [
        r"^remember(?: that)? (?P<memory>.+)$",
        r"^please remember(?: that)? (?P<memory>.+)$",
        r"^save this(?: in memory)?:? (?P<memory>.+)$",
        r"^my name is (?P<memory>.+)$",
        r"^i like (?P<memory>.+)$",
        r"^i prefer (?P<memory>.+)$",
        r"^i am (?P<memory>.+)$",
        r"^i'm (?P<memory>.+)$",
        r"^i work (?P<memory>.+)$",
        r"^i study (?P<memory>.+)$",
        r"^i have (?P<memory>.+)$",
        r"^we are (?P<memory>.+)$",
        r"^we're (?P<memory>.+)$",
        r"^we like (?P<memory>.+)$",
        r"^we prefer (?P<memory>.+)$",
        r"^we study (?P<memory>.+)$",
        r"^we have (?P<memory>.+)$",
        r"^our (?P<memory>.+)$",
    ]

    for pattern in patterns:
        match = re.match(pattern, message, re.IGNORECASE)
        if not match:
            continue

        memory_text = clean_display_text(match.group("memory"))
        if not memory_text:
            return None

        if pattern.startswith("^my name is"):
            return f"User's name is {memory_text}."
        if pattern.startswith("^i like"):
            return f"User likes {memory_text}."
        if pattern.startswith("^i prefer"):
            return f"User prefers {memory_text}."
        if pattern.startswith("^i am") or pattern.startswith("^i'm"):
            return f"User is {memory_text}."
        if pattern.startswith("^i work"):
            return f"User works {memory_text}."
        if pattern.startswith("^i study"):
            return f"User studies {memory_text}."
        if pattern.startswith("^i have"):
            return f"User has {memory_text}."
        if pattern.startswith("^we are") or pattern.startswith("^we're"):
            return f"User and assistant are {memory_text}."
        if pattern.startswith("^we like"):
            return f"User and assistant like {memory_text}."
        if pattern.startswith("^we prefer"):
            return f"User and assistant prefer {memory_text}."
        if pattern.startswith("^we study"):
            return f"User and assistant study {memory_text}."
        if pattern.startswith("^we have"):
            return f"User and assistant have {memory_text}."
        if pattern.startswith("^our"):
            return f"Our {memory_text}."
        return memory_text

    flexible_memory_keywords = (
        "learning",
        "studying",
        "building",
        "working on",
        "practicing",
    )
    if re.match(r"^(i|we)\s+", message, re.IGNORECASE) and any(
        keyword in message.lower() for keyword in flexible_memory_keywords
    ):
        return message[0].upper() + message[1:]

    return None


def build_prompt(user_message: str, memory: dict) -> str:
    memory_text = format_memory(memory)
    return (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"Current memory:\n{memory_text}\n\n"
        f"User message:\n{user_message}\n\n"
        f"Assistant reply:"
    )


def handle_model_response(response: dict, memory: dict) -> str:
    action = response.get("action")
    reply = extract_reply_from_text(str(response.get("reply", "")))
    entry = response.get("memory_entry")

    if action in ("save_memory", "reply_and_save_memory") and entry:
        role = entry.get("role")
        text = entry.get("text")
        if role and text:
            add_memory(memory, role, text)
            save_memory(memory)

    if action not in ("reply", "save_memory", "reply_and_save_memory"):
        raise ValueError(f"Unknown action from model: {action}")

    return reply


def main() -> None:
    print("Memo chatbot using Ollama")
    print("Type 'exit' or 'quit' to stop.\n")
    memory = load_memory()

    while True:
        try:
            user_message = input("You: ").strip()
        except EOFError:
            print("\nNo input stream available. Run this script from an interactive terminal.")
            break
        if not user_message:
            continue
        if user_message.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        direct_reply = small_talk_reply(user_message, memory)
        if direct_reply:
            print(f"\nAssistant: {direct_reply}\n")
            continue

        user_memory = extract_memory_from_user_message(user_message)
        if user_memory:
            add_memory(memory, "human", user_memory)
            save_memory(memory)

        prompt = build_prompt(user_message, memory)
        raw_response = run_ollama(prompt)
        assistant_reply = extract_reply_from_text(raw_response)
        if not assistant_reply:
            assistant_reply = build_fallback_reply(user_message, memory)

        print(f"\nAssistant: {assistant_reply}\n")


if __name__ == "__main__":
    main()
