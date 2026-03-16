#!/usr/bin/env python3
"""AutoCoder - Autonomous Coding Agent CLI"""

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import click
import litellm

litellm.suppress_debug_info = True

# ─── Tool Definitions ────────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to read"}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write or create a file with the given content",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to write the file"},
                    "content": {"type": "string", "description": "Content to write to the file"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Surgically edit a file by replacing old_text with new_text",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to edit"},
                    "old_text": {"type": "string", "description": "Exact text to find and replace"},
                    "new_text": {"type": "string", "description": "Text to replace it with"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a shell command and return stdout + stderr",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List directory contents",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path to list (default: current directory)"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search for a pattern across files using grep",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Pattern to search for"},
                    "path": {"type": "string", "description": "Directory or file to search in (default: current directory)"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "task_complete",
            "description": "Signal that the task is complete",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Summary of what was accomplished"},
                },
                "required": ["summary"],
            },
        },
    },
]

SYSTEM_PROMPT = """You are AutoCoder, an autonomous coding agent. Your job is to complete coding tasks by:
1. Reading the project structure and relevant files
2. Planning what needs to be created or modified
3. Writing/editing code files
4. Running commands to test, build, or execute
5. Checking output for errors and fixing them
6. Repeating until the task is complete

Always start by exploring the project structure with list_files. Then read relevant files before modifying them.
When you're done and the task is fully complete, call task_complete with a summary.

Be methodical: plan before coding, test after coding, fix errors when they occur.
Write clean, working code. Handle edge cases. Make sure commands actually succeed before declaring victory."""


# ─── Tool Implementations ─────────────────────────────────────────────────────

def tool_read_file(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        lines = content.splitlines()
        return f"[{len(lines)} lines]\n{content}"
    except FileNotFoundError:
        return f"ERROR: File not found: {path}"
    except Exception as e:
        return f"ERROR: {e}"


def tool_write_file(path: str, content: str) -> str:
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        lines = content.splitlines()
        return f"OK: wrote {len(lines)} lines to {path}"
    except Exception as e:
        return f"ERROR: {e}"


def tool_edit_file(path: str, old_text: str, new_text: str) -> str:
    try:
        content = Path(path).read_text(encoding="utf-8")
        if old_text not in content:
            return f"ERROR: old_text not found in {path}"
        new_content = content.replace(old_text, new_text, 1)
        Path(path).write_text(new_content, encoding="utf-8")
        return f"OK: edited {path}"
    except FileNotFoundError:
        return f"ERROR: File not found: {path}"
    except Exception as e:
        return f"ERROR: {e}"


def tool_run_command(command: str) -> str:
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        output = ""
        if result.stdout:
            output += result.stdout
        if result.stderr:
            output += result.stderr
        if not output:
            output = "(no output)"
        status = "SUCCESS" if result.returncode == 0 else f"FAILED (exit code {result.returncode})"
        # Truncate very long output
        if len(output) > 4000:
            output = output[:2000] + "\n...[truncated]...\n" + output[-1000:]
        return f"{status}\n{output}"
    except subprocess.TimeoutExpired:
        return "ERROR: Command timed out after 120s"
    except Exception as e:
        return f"ERROR: {e}"


def tool_list_files(path: str = ".") -> str:
    try:
        result = subprocess.run(
            ["find", path, "-maxdepth", "3", "-not", "-path", "*/.*", "-not", "-path", "*/__pycache__/*", "-not", "-path", "*/node_modules/*"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        lines = sorted(result.stdout.strip().splitlines())
        if not lines:
            return f"(empty directory: {path})"
        return "\n".join(lines)
    except Exception as e:
        return f"ERROR: {e}"


def tool_search_files(pattern: str, path: str = ".") -> str:
    try:
        result = subprocess.run(
            ["grep", "-r", "--include=*.py", "--include=*.js", "--include=*.ts",
             "--include=*.json", "--include=*.md", "--include=*.txt",
             "-n", pattern, path],
            capture_output=True,
            text=True,
            timeout=15,
        )
        output = result.stdout.strip()
        if not output:
            return f"No matches for '{pattern}' in {path}"
        lines = output.splitlines()
        if len(lines) > 50:
            lines = lines[:50]
            lines.append("...[truncated]...")
        return "\n".join(lines)
    except Exception as e:
        return f"ERROR: {e}"


def dispatch_tool(name: str, args: dict) -> str:
    if name == "read_file":
        return tool_read_file(args["path"])
    elif name == "write_file":
        return tool_write_file(args["path"], args["content"])
    elif name == "edit_file":
        return tool_edit_file(args["path"], args["old_text"], args["new_text"])
    elif name == "run_command":
        return tool_run_command(args["command"])
    elif name == "list_files":
        return tool_list_files(args.get("path", "."))
    elif name == "search_files":
        return tool_search_files(args["pattern"], args.get("path", "."))
    elif name == "task_complete":
        return f"COMPLETE: {args['summary']}"
    else:
        return f"ERROR: Unknown tool: {name}"


# ─── Step Emoji Mapping ───────────────────────────────────────────────────────

TOOL_EMOJIS = {
    "read_file": "📖",
    "write_file": "✏️ ",
    "edit_file": "✏️ ",
    "run_command": "▶️ ",
    "list_files": "🔍",
    "search_files": "🔍",
    "task_complete": "✅",
}

TOOL_VERBS = {
    "read_file": "Reading",
    "write_file": "Writing",
    "edit_file": "Editing",
    "run_command": "Running",
    "list_files": "Listing",
    "search_files": "Searching",
    "task_complete": "Task complete",
}


def step_label(tool_name: str, args: dict) -> str:
    verb = TOOL_VERBS.get(tool_name, tool_name)
    if tool_name in ("read_file", "write_file", "edit_file"):
        return f"{verb} {args.get('path', '')}"
    elif tool_name == "run_command":
        cmd = args.get("command", "")
        return f"{verb}: {cmd[:60]}{'...' if len(cmd) > 60 else ''}"
    elif tool_name == "list_files":
        return f"{verb} {args.get('path', '.')}"
    elif tool_name == "search_files":
        return f"{verb} for '{args.get('pattern', '')}'"
    elif tool_name == "task_complete":
        return "Task complete!"
    return verb


# ─── Report Builder ───────────────────────────────────────────────────────────

class ReportBuilder:
    def __init__(self, task: str):
        self.task = task
        self.start_time = datetime.now()
        self.files_created: list[str] = []
        self.files_modified: list[str] = []
        self.commands_run: list[tuple[str, str]] = []
        self.errors: list[str] = []
        self.summary = ""
        self.total_tokens = 0
        self.steps = 0

    def record_tool(self, name: str, args: dict, result: str):
        if name == "write_file":
            path = args.get("path", "")
            if "ERROR" not in result:
                if path not in self.files_created:
                    self.files_created.append(path)
        elif name == "edit_file":
            path = args.get("path", "")
            if "ERROR" not in result:
                if path not in self.files_modified:
                    self.files_modified.append(path)
        elif name == "run_command":
            cmd = args.get("command", "")
            self.commands_run.append((cmd, result[:200]))
            if "FAILED" in result or "ERROR" in result:
                self.errors.append(f"`{cmd}`: {result[:200]}")
        elif name == "task_complete":
            self.summary = args.get("summary", "")

    def generate(self) -> str:
        elapsed = datetime.now() - self.start_time
        lines = [
            f"# AutoCoder Report",
            f"",
            f"**Task:** {self.task}",
            f"**Date:** {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}",
            f"**Duration:** {int(elapsed.total_seconds())}s",
            f"**Steps used:** {self.steps}",
            f"",
            f"## Summary",
            f"",
            f"{self.summary or 'Task completed.'}",
            f"",
        ]
        if self.files_created:
            lines += ["## Files Created", ""]
            for f in self.files_created:
                lines.append(f"- `{f}`")
            lines.append("")
        if self.files_modified:
            lines += ["## Files Modified", ""]
            for f in self.files_modified:
                lines.append(f"- `{f}`")
            lines.append("")
        if self.commands_run:
            lines += ["## Commands Run", ""]
            for cmd, result in self.commands_run:
                lines.append(f"- `{cmd}`")
            lines.append("")
        if self.errors:
            lines += ["## Errors Encountered", ""]
            for err in self.errors:
                lines.append(f"- {err}")
            lines.append("")
        lines += [
            f"## Token Usage",
            f"",
            f"- Total tokens: {self.total_tokens}",
            f"",
        ]
        return "\n".join(lines)


# ─── Agent Loop ───────────────────────────────────────────────────────────────

def run_agent(
    task: str,
    model: str,
    base_url: str | None,
    api_key: str | None,
    max_steps: int,
    report: bool,
    verbose: bool,
) -> int:
    click.echo(f"\n🤖 AutoCoder — {model}")
    click.echo(f"📋 Task: {task}")
    click.echo(f"🔢 Max steps: {max_steps}")
    click.echo("─" * 60)

    reporter = ReportBuilder(task)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

    kwargs: dict = {"model": model, "tools": TOOLS, "tool_choice": "auto"}
    if base_url:
        kwargs["base_url"] = base_url
    if api_key:
        kwargs["api_key"] = api_key

    step = 0
    done = False
    total_tokens = 0

    while step < max_steps and not done:
        try:
            response = litellm.completion(messages=messages, **kwargs)
        except Exception as e:
            click.echo(f"\n❌ LLM error: {e}", err=True)
            return 1

        # Track tokens
        if hasattr(response, "usage") and response.usage:
            total_tokens += getattr(response.usage, "total_tokens", 0)

        msg = response.choices[0].message

        # Add assistant message to history
        assistant_msg = {"role": "assistant", "content": msg.content or ""}
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
        messages.append(assistant_msg)

        # Print any text content
        if msg.content and verbose:
            click.echo(f"\n💭 {msg.content[:200]}")

        # Process tool calls
        if not hasattr(msg, "tool_calls") or not msg.tool_calls:
            # No tool calls — model just responded with text
            if not msg.tool_calls:
                click.echo("\n⚠️  Agent stopped calling tools. Ending.")
                break
            continue

        tool_results = []
        for tc in msg.tool_calls:
            step += 1
            reporter.steps = step
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                args = {}

            emoji = TOOL_EMOJIS.get(name, "🔧")
            label = step_label(name, args)
            click.echo(f"\n[Step {step}/{max_steps}] {emoji} {label}")

            if name == "write_file":
                lines = args.get("content", "").splitlines()
                click.echo(f"  → write_file(\"{args.get('path', '')}\") [{len(lines)} lines]")
            elif name == "edit_file":
                click.echo(f"  → edit_file(\"{args.get('path', '')}\")")
            elif name == "run_command":
                click.echo(f"  → run_command(\"{args.get('command', '')[:80]}\")")
            elif name == "list_files":
                click.echo(f"  → list_files(\"{args.get('path', '.')}\")")
            elif name == "read_file":
                click.echo(f"  → read_file(\"{args.get('path', '')}\")")
            elif name == "search_files":
                click.echo(f"  → search_files(\"{args.get('pattern', '')}\", \"{args.get('path', '.')}\")")
            elif name == "task_complete":
                click.echo(f"  → Summary: {args.get('summary', '')}")

            result = dispatch_tool(name, args)
            reporter.record_tool(name, args, result)

            # Print result summary
            result_lines = result.splitlines()
            if name == "run_command":
                first_line = result_lines[0] if result_lines else ""
                click.echo(f"  → {first_line}")
                if len(result_lines) > 1 and verbose:
                    for l in result_lines[1:6]:
                        click.echo(f"     {l}")
            elif name == "list_files":
                count = len(result_lines)
                click.echo(f"  → Found: {count} entries")
            elif name == "read_file":
                click.echo(f"  → {result_lines[0] if result_lines else '(empty)'}")
            elif name in ("write_file", "edit_file"):
                click.echo(f"  → {result}")

            if name == "task_complete":
                done = True

            tool_results.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

            if step >= max_steps and not done:
                click.echo(f"\n⚠️  Reached max steps ({max_steps}). Stopping.")
                done = True
                break

        messages.extend(tool_results)

    reporter.total_tokens = total_tokens
    click.echo("\n" + "─" * 60)

    if done:
        click.echo(f"✅ Done! ({step} steps, {total_tokens} tokens)")
    else:
        click.echo(f"⏹️  Stopped after {step} steps ({total_tokens} tokens)")

    if report:
        report_path = f"autocoder_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        report_content = reporter.generate()
        Path(report_path).write_text(report_content)
        click.echo(f"📄 Report saved to: {report_path}")

    return 0


# ─── CLI ──────────────────────────────────────────────────────────────────────

@click.command()
@click.argument("task")
@click.option("--model", "-m", default="anthropic/claude-sonnet-4-20250514", show_default=True,
              help="Model to use (provider/model-name)")
@click.option("--base-url", default=None, help="Custom base URL for OpenAI-compatible APIs")
@click.option("--api-key", default=None, help="API key (overrides environment variable)")
@click.option("--max-steps", default=30, show_default=True, help="Maximum number of agent steps")
@click.option("--report", is_flag=True, default=False, help="Generate a markdown report at the end")
@click.option("--verbose", "-v", is_flag=True, default=False, help="Show more output (LLM reasoning, full command output)")
def main(task: str, model: str, base_url: str, api_key: str, max_steps: int, report: bool, verbose: bool):
    """AutoCoder - Autonomous coding agent that reads, writes, runs, and fixes code."""
    sys.exit(run_agent(
        task=task,
        model=model,
        base_url=base_url,
        api_key=api_key,
        max_steps=max_steps,
        report=report,
        verbose=verbose,
    ))


if __name__ == "__main__":
    main()
