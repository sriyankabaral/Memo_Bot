# Memo Bot

Memo Bot is a simple command-line chatbot that uses Ollama for local AI responses and stores useful memories in a JSON file.

## Features

- Runs locally with Ollama
- Uses a configurable Ollama model
- Saves simple user memories to `memory.json`
- Reads saved memory back into future prompts
- Handles friendly small talk like `hi` and `how are you?`
- Cleans messy terminal/control output from Ollama responses

## Project Structure

```text
Memo_Bot/
+-- memo_bot.py          # Main chatbot program
+-- .env                 # Local configuration, ignored by git
+-- .env.example         # Example configuration
+-- memory.json          # Local saved memory, ignored by git
+-- memory.example.json  # Example memory file
+-- README.md
```

## Requirements

- Python 3.10 or newer
- Ollama installed
- An Ollama model installed locally

This project is currently configured for:

```text
llama3:8b
```

Check installed models:

```powershell
ollama list
```

Install the model if needed:

```powershell
ollama pull llama3:8b
```

## Setup

Create a `.env` file:

```env
OLLAMA_MODEL_NAME=llama3:8b
OLLAMA_COMMAND=ollama
MEMORY_FILE=memory.json
MAX_MEMORY_ITEMS=20
```

Or copy the example file:

```powershell
copy .env.example .env
```

## Run

From the project folder:

```powershell
py memo_bot.py
```

Or:

```powershell
python memo_bot.py
```

Stop the chatbot:

```text
exit
```

or:

```text
quit
```

## Memory Examples

The bot can save natural memory-style messages:

```text
my name is Rahul
we are learning LangChain
i like short answers
i prefer simple examples
our project is Memo Bot
```

Saved memories are stored locally in `memory.json`.

## Notes

- `.env` is ignored because it may contain local/private configuration.
- `memory.json` is ignored because it contains personal chat memory.
- The app creates `memory.json` automatically if it does not exist.
