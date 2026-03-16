use std::fs;
use std::path::Path;
use std::process::Command;

use anyhow::{anyhow, Result};
use clap::Parser;
use reqwest::Client;
use serde_json::{json, Value};
use chrono::Local;

const SYSTEM_PROMPT: &str = "You are AutoCoder, an autonomous coding agent. Your job is to complete coding tasks by:\n\
1. Reading the project structure and relevant files\n\
2. Planning what needs to be created or modified\n\
3. Writing/editing code files\n\
4. Running commands to test, build, or execute\n\
5. Checking output for errors and fixing them\n\
6. Repeating until the task is complete\n\
\n\
Always start by exploring the project structure with list_files. Then read relevant files before modifying them.\n\
When you're done and the task is fully complete, call task_complete with a summary.\n\
\n\
Be methodical: plan before coding, test after coding, fix errors when they occur.\n\
Write clean, working code. Handle edge cases. Make sure commands actually succeed before declaring victory.";

// ─── CLI ─────────────────────────────────────────────────────────────────────

#[derive(Parser)]
#[command(about = "AutoCoder - Autonomous coding agent that reads, writes, runs, and fixes code.")]
struct Cli {
    /// The task to complete
    task: String,

    #[arg(
        short = 'm',
        long,
        default_value = "anthropic/claude-sonnet-4-20250514",
        help = "Model to use (provider/model-name)"
    )]
    model: String,

    #[arg(long, help = "Custom base URL for OpenAI-compatible APIs")]
    base_url: Option<String>,

    #[arg(long, help = "API key (overrides environment variable)")]
    api_key: Option<String>,

    #[arg(long, default_value_t = 30, help = "Maximum number of agent steps")]
    max_steps: usize,

    #[arg(long, help = "Generate a markdown report at the end")]
    report: bool,

    #[arg(short = 'v', long, help = "Show more output (LLM reasoning, full command output)")]
    verbose: bool,
}

// ─── Provider ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
enum Provider {
    Anthropic,
    OpenAI,
}

fn parse_model(model_str: &str) -> (Provider, String) {
    if let Some(name) = model_str.strip_prefix("anthropic/") {
        (Provider::Anthropic, name.to_string())
    } else if let Some(name) = model_str.strip_prefix("openai/") {
        (Provider::OpenAI, name.to_string())
    } else {
        (Provider::OpenAI, model_str.to_string())
    }
}

// ─── Message Types ────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
struct ToolCall {
    id: String,
    name: String,
    input: Value,
}

#[derive(Debug, Clone)]
struct ToolResult {
    tool_call_id: String,
    content: String,
}

#[derive(Debug, Clone)]
enum Msg {
    User(String),
    Assistant {
        text: Option<String>,
        tool_calls: Vec<ToolCall>,
    },
    ToolResults(Vec<ToolResult>),
}

struct LLMResponse {
    text: Option<String>,
    tool_calls: Vec<ToolCall>,
    total_tokens: u64,
}

// ─── Message Conversion ───────────────────────────────────────────────────────

fn to_anthropic_messages(messages: &[Msg]) -> Vec<Value> {
    let mut result = Vec::new();
    for msg in messages {
        match msg {
            Msg::User(text) => {
                result.push(json!({ "role": "user", "content": text }));
            }
            Msg::Assistant { text, tool_calls } => {
                let mut content: Vec<Value> = Vec::new();
                if let Some(t) = text {
                    if !t.is_empty() {
                        content.push(json!({ "type": "text", "text": t }));
                    }
                }
                for tc in tool_calls {
                    content.push(json!({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.input
                    }));
                }
                if content.is_empty() {
                    content.push(json!({ "type": "text", "text": "" }));
                }
                result.push(json!({ "role": "assistant", "content": content }));
            }
            Msg::ToolResults(results) => {
                let content: Vec<Value> = results
                    .iter()
                    .map(|r| {
                        json!({
                            "type": "tool_result",
                            "tool_use_id": r.tool_call_id,
                            "content": r.content
                        })
                    })
                    .collect();
                result.push(json!({ "role": "user", "content": content }));
            }
        }
    }
    result
}

fn to_openai_messages(system_prompt: &str, messages: &[Msg]) -> Vec<Value> {
    let mut result = vec![json!({ "role": "system", "content": system_prompt })];
    for msg in messages {
        match msg {
            Msg::User(text) => {
                result.push(json!({ "role": "user", "content": text }));
            }
            Msg::Assistant { text, tool_calls } => {
                let content = text.clone().unwrap_or_default();
                if tool_calls.is_empty() {
                    result.push(json!({ "role": "assistant", "content": content }));
                } else {
                    let tcs: Vec<Value> = tool_calls
                        .iter()
                        .map(|tc| {
                            json!({
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": serde_json::to_string(&tc.input).unwrap_or_default()
                                }
                            })
                        })
                        .collect();
                    let content_val = if content.is_empty() {
                        Value::Null
                    } else {
                        Value::String(content)
                    };
                    result.push(json!({
                        "role": "assistant",
                        "content": content_val,
                        "tool_calls": tcs
                    }));
                }
            }
            Msg::ToolResults(results) => {
                for r in results {
                    result.push(json!({
                        "role": "tool",
                        "tool_call_id": r.tool_call_id,
                        "content": r.content
                    }));
                }
            }
        }
    }
    result
}

// ─── Tool Definitions ─────────────────────────────────────────────────────────

fn anthropic_tools() -> Vec<Value> {
    vec![
        json!({
            "name": "read_file",
            "description": "Read the contents of a file",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to read"}
                },
                "required": ["path"]
            }
        }),
        json!({
            "name": "write_file",
            "description": "Write or create a file with the given content",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to write the file"},
                    "content": {"type": "string", "description": "Content to write to the file"}
                },
                "required": ["path", "content"]
            }
        }),
        json!({
            "name": "edit_file",
            "description": "Surgically edit a file by replacing old_text with new_text",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to edit"},
                    "old_text": {"type": "string", "description": "Exact text to find and replace"},
                    "new_text": {"type": "string", "description": "Text to replace it with"}
                },
                "required": ["path", "old_text", "new_text"]
            }
        }),
        json!({
            "name": "run_command",
            "description": "Execute a shell command and return stdout + stderr",
            "input_schema": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"}
                },
                "required": ["command"]
            }
        }),
        json!({
            "name": "list_files",
            "description": "List directory contents",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path to list (default: current directory)"}
                },
                "required": []
            }
        }),
        json!({
            "name": "search_files",
            "description": "Search for a pattern across files using grep",
            "input_schema": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Pattern to search for"},
                    "path": {"type": "string", "description": "Directory or file to search in (default: current directory)"}
                },
                "required": ["pattern"]
            }
        }),
        json!({
            "name": "task_complete",
            "description": "Signal that the task is complete",
            "input_schema": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Summary of what was accomplished"}
                },
                "required": ["summary"]
            }
        }),
    ]
}

fn openai_tools() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read the contents of a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to the file to read"}
                    },
                    "required": ["path"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write or create a file with the given content",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to write the file"},
                        "content": {"type": "string", "description": "Content to write to the file"}
                    },
                    "required": ["path", "content"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Surgically edit a file by replacing old_text with new_text",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to the file to edit"},
                        "old_text": {"type": "string", "description": "Exact text to find and replace"},
                        "new_text": {"type": "string", "description": "Text to replace it with"}
                    },
                    "required": ["path", "old_text", "new_text"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Execute a shell command and return stdout + stderr",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Shell command to execute"}
                    },
                    "required": ["command"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "list_files",
                "description": "List directory contents",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Directory path to list (default: current directory)"}
                    },
                    "required": []
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "search_files",
                "description": "Search for a pattern across files using grep",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Pattern to search for"},
                        "path": {"type": "string", "description": "Directory or file to search in (default: current directory)"}
                    },
                    "required": ["pattern"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "task_complete",
                "description": "Signal that the task is complete",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string", "description": "Summary of what was accomplished"}
                    },
                    "required": ["summary"]
                }
            }
        }),
    ]
}

// ─── Tool Implementations ─────────────────────────────────────────────────────

fn tool_read_file(path: &str) -> String {
    match fs::read_to_string(path) {
        Ok(content) => {
            let lines = content.lines().count();
            format!("[{} lines]\n{}", lines, content)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            format!("ERROR: File not found: {}", path)
        }
        Err(e) => format!("ERROR: {}", e),
    }
}

fn tool_write_file(path: &str, content: &str) -> String {
    let p = Path::new(path);
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = fs::create_dir_all(parent) {
                return format!("ERROR: {}", e);
            }
        }
    }
    match fs::write(path, content) {
        Ok(_) => {
            let lines = content.lines().count();
            format!("OK: wrote {} lines to {}", lines, path)
        }
        Err(e) => format!("ERROR: {}", e),
    }
}

fn tool_edit_file(path: &str, old_text: &str, new_text: &str) -> String {
    match fs::read_to_string(path) {
        Ok(content) => {
            if !content.contains(old_text) {
                return format!("ERROR: old_text not found in {}", path);
            }
            let new_content = content.replacen(old_text, new_text, 1);
            match fs::write(path, new_content) {
                Ok(_) => format!("OK: edited {}", path),
                Err(e) => format!("ERROR: {}", e),
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            format!("ERROR: File not found: {}", path)
        }
        Err(e) => format!("ERROR: {}", e),
    }
}

async fn tool_run_command(command: &str) -> String {
    use tokio::time::{timeout, Duration};
    let cmd = command.to_string();

    let result = timeout(Duration::from_secs(120), tokio::task::spawn_blocking(move || {
        Command::new("sh").arg("-c").arg(&cmd).output()
    }))
    .await;

    match result {
        Err(_) => "ERROR: Command timed out after 120s".to_string(),
        Ok(Err(e)) => format!("ERROR: join error: {}", e),
        Ok(Ok(Err(e))) => format!("ERROR: {}", e),
        Ok(Ok(Ok(output))) => {
            let mut out = String::new();
            out.push_str(&String::from_utf8_lossy(&output.stdout));
            out.push_str(&String::from_utf8_lossy(&output.stderr));
            if out.is_empty() {
                out = "(no output)".to_string();
            }
            let status = if output.status.success() {
                "SUCCESS".to_string()
            } else {
                format!("FAILED (exit code {})", output.status.code().unwrap_or(-1))
            };
            // Truncate very long output
            if out.len() > 4000 {
                let head: String = out.chars().take(2000).collect();
                let tail_chars: Vec<char> = out.chars().collect();
                let tail_start = tail_chars.len().saturating_sub(1000);
                let tail: String = tail_chars[tail_start..].iter().collect();
                out = format!("{}\n...[truncated]...\n{}", head, tail);
            }
            format!("{}\n{}", status, out)
        }
    }
}

fn tool_list_files(path: &str) -> String {
    let output = Command::new("find")
        .args([
            path,
            "-maxdepth",
            "3",
            "-not",
            "-path",
            "*/.*",
            "-not",
            "-path",
            "*/__pycache__/*",
            "-not",
            "-path",
            "*/node_modules/*",
        ])
        .output();

    match output {
        Ok(out) => {
            let text = String::from_utf8_lossy(&out.stdout);
            let mut lines: Vec<&str> = text.trim().lines().collect();
            lines.sort();
            if lines.is_empty() {
                format!("(empty directory: {})", path)
            } else {
                lines.join("\n")
            }
        }
        Err(e) => format!("ERROR: {}", e),
    }
}

fn tool_search_files(pattern: &str, path: &str) -> String {
    let output = Command::new("grep")
        .args([
            "-r",
            "--include=*.py",
            "--include=*.js",
            "--include=*.ts",
            "--include=*.json",
            "--include=*.md",
            "--include=*.txt",
            "-n",
            pattern,
            path,
        ])
        .output();

    match output {
        Ok(out) => {
            let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if text.is_empty() {
                return format!("No matches for '{}' in {}", pattern, path);
            }
            let mut lines: Vec<&str> = text.lines().collect();
            let truncated = lines.len() > 50;
            if truncated {
                lines.truncate(50);
            }
            let mut result = lines.join("\n");
            if truncated {
                result.push_str("\n...[truncated]...");
            }
            result
        }
        Err(e) => format!("ERROR: {}", e),
    }
}

async fn dispatch_tool(name: &str, args: &Value) -> String {
    match name {
        "read_file" => tool_read_file(args["path"].as_str().unwrap_or("")),
        "write_file" => tool_write_file(
            args["path"].as_str().unwrap_or(""),
            args["content"].as_str().unwrap_or(""),
        ),
        "edit_file" => tool_edit_file(
            args["path"].as_str().unwrap_or(""),
            args["old_text"].as_str().unwrap_or(""),
            args["new_text"].as_str().unwrap_or(""),
        ),
        "run_command" => tool_run_command(args["command"].as_str().unwrap_or("")).await,
        "list_files" => tool_list_files(args["path"].as_str().unwrap_or(".")),
        "search_files" => tool_search_files(
            args["pattern"].as_str().unwrap_or(""),
            args["path"].as_str().unwrap_or("."),
        ),
        "task_complete" => {
            format!("COMPLETE: {}", args["summary"].as_str().unwrap_or(""))
        }
        _ => format!("ERROR: Unknown tool: {}", name),
    }
}

// ─── Step Display ─────────────────────────────────────────────────────────────

fn tool_emoji(name: &str) -> &'static str {
    match name {
        "read_file" => "📖",
        "write_file" => "✏️ ",
        "edit_file" => "✏️ ",
        "run_command" => "▶️ ",
        "list_files" => "🔍",
        "search_files" => "🔍",
        "task_complete" => "✅",
        _ => "🔧",
    }
}

fn step_label(name: &str, args: &Value) -> String {
    match name {
        "read_file" => format!("Reading {}", args["path"].as_str().unwrap_or("")),
        "write_file" => format!("Writing {}", args["path"].as_str().unwrap_or("")),
        "edit_file" => format!("Editing {}", args["path"].as_str().unwrap_or("")),
        "run_command" => {
            let cmd = args["command"].as_str().unwrap_or("");
            if cmd.len() > 60 {
                format!("Running: {}...", &cmd[..60])
            } else {
                format!("Running: {}", cmd)
            }
        }
        "list_files" => format!("Listing {}", args["path"].as_str().unwrap_or(".")),
        "search_files" => {
            format!("Searching for '{}'", args["pattern"].as_str().unwrap_or(""))
        }
        "task_complete" => "Task complete!".to_string(),
        _ => name.to_string(),
    }
}

// ─── Report Builder ───────────────────────────────────────────────────────────

struct ReportBuilder {
    task: String,
    start_time: chrono::DateTime<Local>,
    files_created: Vec<String>,
    files_modified: Vec<String>,
    commands_run: Vec<(String, String)>,
    errors: Vec<String>,
    summary: String,
    total_tokens: u64,
    steps: usize,
}

impl ReportBuilder {
    fn new(task: &str) -> Self {
        Self {
            task: task.to_string(),
            start_time: Local::now(),
            files_created: Vec::new(),
            files_modified: Vec::new(),
            commands_run: Vec::new(),
            errors: Vec::new(),
            summary: String::new(),
            total_tokens: 0,
            steps: 0,
        }
    }

    fn record_tool(&mut self, name: &str, args: &Value, result: &str) {
        match name {
            "write_file" => {
                let path = args["path"].as_str().unwrap_or("").to_string();
                if !result.contains("ERROR") && !self.files_created.contains(&path) {
                    self.files_created.push(path);
                }
            }
            "edit_file" => {
                let path = args["path"].as_str().unwrap_or("").to_string();
                if !result.contains("ERROR") && !self.files_modified.contains(&path) {
                    self.files_modified.push(path);
                }
            }
            "run_command" => {
                let cmd = args["command"].as_str().unwrap_or("").to_string();
                let result_short: String = result.chars().take(200).collect();
                self.commands_run.push((cmd.clone(), result_short.clone()));
                if result.contains("FAILED") || result.contains("ERROR") {
                    self.errors.push(format!("`{}`: {}", cmd, result_short));
                }
            }
            "task_complete" => {
                self.summary = args["summary"].as_str().unwrap_or("").to_string();
            }
            _ => {}
        }
    }

    fn generate(&self) -> String {
        let now = Local::now();
        let elapsed_secs = (now - self.start_time).num_seconds();

        let mut lines = vec![
            "# AutoCoder Report".to_string(),
            String::new(),
            format!("**Task:** {}", self.task),
            format!("**Date:** {}", self.start_time.format("%Y-%m-%d %H:%M:%S")),
            format!("**Duration:** {}s", elapsed_secs),
            format!("**Steps used:** {}", self.steps),
            String::new(),
            "## Summary".to_string(),
            String::new(),
            if self.summary.is_empty() {
                "Task completed.".to_string()
            } else {
                self.summary.clone()
            },
            String::new(),
        ];

        if !self.files_created.is_empty() {
            lines.push("## Files Created".to_string());
            lines.push(String::new());
            for f in &self.files_created {
                lines.push(format!("- `{}`", f));
            }
            lines.push(String::new());
        }

        if !self.files_modified.is_empty() {
            lines.push("## Files Modified".to_string());
            lines.push(String::new());
            for f in &self.files_modified {
                lines.push(format!("- `{}`", f));
            }
            lines.push(String::new());
        }

        if !self.commands_run.is_empty() {
            lines.push("## Commands Run".to_string());
            lines.push(String::new());
            for (cmd, _) in &self.commands_run {
                lines.push(format!("- `{}`", cmd));
            }
            lines.push(String::new());
        }

        if !self.errors.is_empty() {
            lines.push("## Errors Encountered".to_string());
            lines.push(String::new());
            for err in &self.errors {
                lines.push(format!("- {}", err));
            }
            lines.push(String::new());
        }

        lines.push("## Token Usage".to_string());
        lines.push(String::new());
        lines.push(format!("- Total tokens: {}", self.total_tokens));
        lines.push(String::new());

        lines.join("\n")
    }
}

// ─── API Calls ────────────────────────────────────────────────────────────────

async fn call_anthropic(
    client: &Client,
    model: &str,
    api_key: &str,
    messages: &[Msg],
) -> Result<LLMResponse> {
    let body = json!({
        "model": model,
        "max_tokens": 8096,
        "system": SYSTEM_PROMPT,
        "messages": to_anthropic_messages(messages),
        "tools": anthropic_tools(),
        "tool_choice": {"type": "auto"}
    });

    let resp = client
        .post("https://api.anthropic.com/v1/messages")
        .header("content-type", "application/json")
        .header("x-api-key", api_key)
        .header("anthropic-version", "2023-06-01")
        .json(&body)
        .send()
        .await?;

    let status = resp.status();
    let json: Value = resp.json().await?;

    if !status.is_success() {
        let err_msg = json["error"]["message"]
            .as_str()
            .unwrap_or("Unknown error")
            .to_string();
        return Err(anyhow!("Anthropic API error {}: {}", status, err_msg));
    }

    let mut text: Option<String> = None;
    let mut tool_calls: Vec<ToolCall> = Vec::new();

    if let Some(content) = json["content"].as_array() {
        for item in content {
            match item["type"].as_str() {
                Some("text") => {
                    text = item["text"].as_str().map(|s| s.to_string());
                }
                Some("tool_use") => {
                    let id = item["id"].as_str().unwrap_or("").to_string();
                    let name = item["name"].as_str().unwrap_or("").to_string();
                    let input = item["input"].clone();
                    tool_calls.push(ToolCall { id, name, input });
                }
                _ => {}
            }
        }
    }

    let input_tokens = json["usage"]["input_tokens"].as_u64().unwrap_or(0);
    let output_tokens = json["usage"]["output_tokens"].as_u64().unwrap_or(0);
    let total_tokens = input_tokens + output_tokens;

    Ok(LLMResponse { text, tool_calls, total_tokens })
}

async fn call_openai(
    client: &Client,
    model: &str,
    api_key: &str,
    base_url: &str,
    messages: &[Msg],
) -> Result<LLMResponse> {
    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));

    let body = json!({
        "model": model,
        "messages": to_openai_messages(SYSTEM_PROMPT, messages),
        "tools": openai_tools(),
        "tool_choice": "auto"
    });

    let resp = client
        .post(&url)
        .header("content-type", "application/json")
        .header("Authorization", format!("Bearer {}", api_key))
        .json(&body)
        .send()
        .await?;

    let status = resp.status();
    let json: Value = resp.json().await?;

    if !status.is_success() {
        let err_msg = json["error"]["message"]
            .as_str()
            .unwrap_or("Unknown error")
            .to_string();
        return Err(anyhow!("OpenAI API error {}: {}", status, err_msg));
    }

    let msg = &json["choices"][0]["message"];
    let text = msg["content"].as_str().map(|s| s.to_string());

    let mut tool_calls: Vec<ToolCall> = Vec::new();
    if let Some(tcs) = msg["tool_calls"].as_array() {
        for tc in tcs {
            let id = tc["id"].as_str().unwrap_or("").to_string();
            let name = tc["function"]["name"].as_str().unwrap_or("").to_string();
            let args_str = tc["function"]["arguments"].as_str().unwrap_or("{}");
            let input: Value = serde_json::from_str(args_str).unwrap_or(json!({}));
            tool_calls.push(ToolCall { id, name, input });
        }
    }

    let total_tokens = json["usage"]["total_tokens"].as_u64().unwrap_or(0);

    Ok(LLMResponse { text, tool_calls, total_tokens })
}

// ─── Agent Loop ───────────────────────────────────────────────────────────────

async fn run_agent(
    task: &str,
    model_str: &str,
    base_url: Option<&str>,
    api_key: Option<&str>,
    max_steps: usize,
    report: bool,
    verbose: bool,
) -> i32 {
    println!("\n🤖 AutoCoder — {}", model_str);
    println!("📋 Task: {}", task);
    println!("🔢 Max steps: {}", max_steps);
    println!("{}", "─".repeat(60));

    // If base_url is set, force OpenAI-compatible format
    let (provider, model_name) = if base_url.is_some() {
        let name = model_str
            .strip_prefix("anthropic/")
            .or_else(|| model_str.strip_prefix("openai/"))
            .unwrap_or(model_str);
        (Provider::OpenAI, name.to_string())
    } else {
        parse_model(model_str)
    };

    // Resolve API key from arg or environment
    let resolved_key = api_key
        .map(|s| s.to_string())
        .or_else(|| match provider {
            Provider::Anthropic => std::env::var("ANTHROPIC_API_KEY").ok(),
            Provider::OpenAI => std::env::var("OPENAI_API_KEY").ok(),
        })
        .unwrap_or_default();

    let openai_base = base_url.unwrap_or("https://api.openai.com/v1").to_string();

    let client = Client::new();
    let mut reporter = ReportBuilder::new(task);
    let mut messages: Vec<Msg> = vec![Msg::User(task.to_string())];

    let mut step: usize = 0;
    let mut done = false;
    let mut total_tokens: u64 = 0;

    while step < max_steps && !done {
        // Call LLM
        let llm_result = match provider {
            Provider::Anthropic => {
                call_anthropic(&client, &model_name, &resolved_key, &messages).await
            }
            Provider::OpenAI => {
                call_openai(&client, &model_name, &resolved_key, &openai_base, &messages).await
            }
        };

        let llm_resp = match llm_result {
            Ok(r) => r,
            Err(e) => {
                eprintln!("\n❌ LLM error: {}", e);
                return 1;
            }
        };

        total_tokens += llm_resp.total_tokens;

        // Print text content if verbose
        if verbose {
            if let Some(ref text) = llm_resp.text {
                if !text.is_empty() {
                    let preview: String = text.chars().take(200).collect();
                    println!("\n💭 {}", preview);
                }
            }
        }

        // Add assistant message to history
        messages.push(Msg::Assistant {
            text: llm_resp.text.clone(),
            tool_calls: llm_resp.tool_calls.clone(),
        });

        // If no tool calls, agent stopped responding
        if llm_resp.tool_calls.is_empty() {
            println!("\n⚠️  Agent stopped calling tools. Ending.");
            break;
        }

        // Process each tool call
        let mut tool_results: Vec<ToolResult> = Vec::new();

        for tc in &llm_resp.tool_calls {
            step += 1;
            reporter.steps = step;

            let emoji = tool_emoji(&tc.name);
            let label = step_label(&tc.name, &tc.input);
            println!("\n[Step {}/{}] {} {}", step, max_steps, emoji, label);

            // Print detail line
            match tc.name.as_str() {
                "write_file" => {
                    let path = tc.input["path"].as_str().unwrap_or("");
                    let content = tc.input["content"].as_str().unwrap_or("");
                    let n_lines = content.lines().count();
                    println!("  → write_file(\"{}\") [{} lines]", path, n_lines);
                }
                "edit_file" => {
                    let path = tc.input["path"].as_str().unwrap_or("");
                    println!("  → edit_file(\"{}\")", path);
                }
                "run_command" => {
                    let cmd = tc.input["command"].as_str().unwrap_or("");
                    let truncated: String = cmd.chars().take(80).collect();
                    println!("  → run_command(\"{}\")", truncated);
                }
                "list_files" => {
                    let path = tc.input["path"].as_str().unwrap_or(".");
                    println!("  → list_files(\"{}\")", path);
                }
                "read_file" => {
                    let path = tc.input["path"].as_str().unwrap_or("");
                    println!("  → read_file(\"{}\")", path);
                }
                "search_files" => {
                    let pattern = tc.input["pattern"].as_str().unwrap_or("");
                    let path = tc.input["path"].as_str().unwrap_or(".");
                    println!("  → search_files(\"{}\", \"{}\")", pattern, path);
                }
                "task_complete" => {
                    let summary = tc.input["summary"].as_str().unwrap_or("");
                    println!("  → Summary: {}", summary);
                }
                _ => {}
            }

            let result = dispatch_tool(&tc.name, &tc.input).await;
            reporter.record_tool(&tc.name, &tc.input, &result);

            // Print result summary
            let result_lines: Vec<&str> = result.lines().collect();
            match tc.name.as_str() {
                "run_command" => {
                    let first = result_lines.first().copied().unwrap_or("");
                    println!("  → {}", first);
                    if verbose {
                        for line in result_lines.iter().skip(1).take(5) {
                            println!("     {}", line);
                        }
                    }
                }
                "list_files" => {
                    println!("  → Found: {} entries", result_lines.len());
                }
                "read_file" => {
                    let first = result_lines.first().copied().unwrap_or("(empty)");
                    println!("  → {}", first);
                }
                "write_file" | "edit_file" => {
                    println!("  → {}", result);
                }
                _ => {}
            }

            if tc.name == "task_complete" {
                done = true;
            }

            tool_results.push(ToolResult {
                tool_call_id: tc.id.clone(),
                content: result,
            });

            if step >= max_steps && !done {
                println!("\n⚠️  Reached max steps ({}). Stopping.", max_steps);
                done = true;
                break;
            }
        }

        messages.push(Msg::ToolResults(tool_results));
    }

    reporter.total_tokens = total_tokens;
    println!("\n{}", "─".repeat(60));

    if done {
        println!("✅ Done! ({} steps, {} tokens)", step, total_tokens);
    } else {
        println!("⏹️  Stopped after {} steps ({} tokens)", step, total_tokens);
    }

    if report {
        let timestamp = Local::now().format("%Y%m%d_%H%M%S");
        let report_path = format!("autocoder_report_{}.md", timestamp);
        let content = reporter.generate();
        match fs::write(&report_path, &content) {
            Ok(_) => println!("📄 Report saved to: {}", report_path),
            Err(e) => eprintln!("Failed to write report: {}", e),
        }
    }

    0
}

// ─── Main ─────────────────────────────────────────────────────────────────────

#[tokio::main]
async fn main() {
    let cli = Cli::parse();

    let exit_code = run_agent(
        &cli.task,
        &cli.model,
        cli.base_url.as_deref(),
        cli.api_key.as_deref(),
        cli.max_steps,
        cli.report,
        cli.verbose,
    )
    .await;

    std::process::exit(exit_code);
}
