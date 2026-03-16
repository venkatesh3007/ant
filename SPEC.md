# AutoCoder - Autonomous Coding Agent CLI

## What It Is
A simple, platform-independent CLI tool that takes a task, reads your codebase, writes code, runs it, fixes errors, and reports progress. Works with any LLM provider.

## Core Principles
- Single Python file to start. No framework dependencies.
- Model agnostic. Works with OpenAI, Anthropic, Google, local models via OpenAI-compatible APIs.
- Reports every step. The human always knows what is happening.
- Autonomous loop: plan > code > run > check > fix > repeat until done.
- Reads and writes files directly. No sandboxing for now.

## CLI Interface

```
autocoder "Build a REST API for todos with SQLite"
autocoder --model anthropic/claude-sonnet-4-20250514 "Refactor auth module"
autocoder --model openai/gpt-4o "Add tests for utils.py"
autocoder --model ollama/llama3 --base-url http://localhost:11434/v1 "Fix the login bug"
autocoder --max-steps 20 "Build a calculator app"
autocoder --report "Build a snake game"    # generates markdown report at end
```

## Default Model
- Default: `anthropic/claude-sonnet-4-20250514`
- Override with `--model provider/model-name`
- Supports: OpenAI, Anthropic, Google, any OpenAI-compatible endpoint

## Configuration
- API keys from environment: ANTHROPIC_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY
- Or pass --api-key directly
- --base-url for custom endpoints (Ollama, vLLM, LiteLLM, etc.)

## Agent Loop

```
1. READ: Scan project structure (ls, cat key files)
2. PLAN: Decide what files to create/modify
3. CODE: Write/edit files
4. RUN: Execute commands (tests, build, run)
5. CHECK: Look at output. Errors? Go to step 3.
6. REPORT: Print what was done
7. REPEAT: If task not complete, go to step 2.
```

Max steps default: 30. Override with --max-steps.

## Tool System
The agent gets these tools:
- `read_file(path)` - read a file
- `write_file(path, content)` - write/create a file
- `edit_file(path, old_text, new_text)` - surgical edit
- `run_command(command)` - execute shell command, get stdout+stderr
- `list_files(path)` - list directory contents
- `search_files(pattern, path)` - grep/search across files
- `task_complete(summary)` - signal task is done

## Reporting
Every tool call gets logged and printed in real time:
```
[Step 1/30] 🔍 Reading project structure...
  → list_files(".")
  → Found: 12 files, 3 directories

[Step 2/30] 📝 Planning approach...
  → Will create: src/api.py, src/models.py, tests/test_api.py

[Step 3/30] ✏️  Writing src/api.py...
  → write_file("src/api.py", ...) [45 lines]

[Step 4/30] ▶️  Running tests...
  → run_command("python -m pytest tests/")
  → FAIL: ImportError: No module named 'flask'

[Step 5/30] 🔧 Fixing: installing dependency...
  → run_command("pip install flask")
  → SUCCESS

[Step 6/30] ▶️  Re-running tests...
  → run_command("python -m pytest tests/")
  → PASS: 3/3 tests passed ✅

[Step 7/30] ✅ Task complete!
  Summary: Built REST API with 3 endpoints, SQLite storage, 3 passing tests.
```

## Report Generation (--report flag)
At the end, generate a markdown report:
- Task description
- Files created/modified
- Commands run
- Errors encountered and how they were fixed
- Final status
- Token usage and cost estimate

## Implementation
- Single file: autocoder.py
- Dependencies: litellm (for model routing), click (for CLI)
- pip installable: `pip install autocoder`
- Also works as: `python autocoder.py "your task"`

## What It Does NOT Do
- No git operations (user handles commits)
- No internet access beyond the LLM API
- No interactive mode (one task, runs to completion)
- No approval steps (fully autonomous within max-steps)
