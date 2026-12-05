"""My Coding Harness - Phases 0-5

Phase 0: LLM API connection and environment configuration
Phase 1: read_file tool and tool execution
Phase 2: agent loop, chat history, and slash commands
Phase 3: write_file, run_command, and permission checks
Phase 4: skill discovery, skill slash commands, and use_skill
Phase 5: subagents, AGENTS.md, and conversation compaction
"""

import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import urllib.error
import urllib.request


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

MAX_STEPS = 20
DEFAULT_COMMAND_TIMEOUT = 30
MAX_OUTPUT_LENGTH = 10000
DEFAULT_CONTEXT_LIMIT = 100000

# Populated by main(). run_subagent uses this configuration because the
# model-facing tool schema intentionally exposes only the "task" argument.
RUNTIME_CONFIG = None


# --------------------------------------------------
# 2. SKILL DISCOVERY AND LOADING (PHASE 4)
# --------------------------------------------------

def get_skill_directories():
    """Return supported skill directories, if they exist."""
    candidates = [
        os.path.join(os.getcwd(), "skills"),
        os.path.join(os.getcwd(), "examples", "skills"),
    ]
    return [path for path in candidates if os.path.isdir(path)]


def read_skill_file(skill_folder):
    """Read SKILL.md and extract its optional description and instructions."""
    skill_file = os.path.join(skill_folder, "SKILL.md")

    try:
        with open(skill_file, "r", encoding="utf-8") as file:
            content = file.read()
    except OSError:
        return None

    description = ""
    body = content.strip()

    # Support simple YAML frontmatter without requiring a YAML dependency.
    if body.startswith("---"):
        parts = body.split("---", 2)
        if len(parts) == 3:
            metadata = parts[1]
            body = parts[2].strip()
            for line in metadata.splitlines():
                match = re.match(r"^\s*description\s*:\s*(.*?)\s*$", line)
                if match:
                    description = match.group(1).strip().strip('"').strip("'")
                    break

    if not description:
        for line in body.splitlines():
            line = line.strip().lstrip("#").strip()
            if line:
                description = line[:160]
                break

    return {
        "description": description or "No description provided.",
        "body": body,
    }


def discover_skills():
    """Discover skill folders containing a SKILL.md file."""
    skills = {}

    # Search examples first, then skills/, so skills/ takes priority on a name clash.
    for directory in reversed(get_skill_directories()):
        try:
            entries = os.listdir(directory)
        except OSError:
            continue

        for entry in entries:
            skill_folder = os.path.join(directory, entry)
            skill_file = os.path.join(skill_folder, "SKILL.md")
            if not os.path.isdir(skill_folder) or not os.path.isfile(skill_file):
                continue

            skill_data = read_skill_file(skill_folder)
            if skill_data is not None:
                skills[entry] = {**skill_data, "folder": skill_folder}

    return skills


def use_skill(name):
    """Load a skill's full instructions for the model."""
    skills = discover_skills()
    if name not in skills:
        return f"Error: Unknown skill '{name}'."

    skill = skills[name]
    return (
        f"Skill folder: {skill['folder']}\n\n"
        f"Instructions for skill '{name}':\n"
        f"{skill['body']}"
    )


# --------------------------------------------------
# 3. PROJECT INSTRUCTIONS (PHASE 5B)
# --------------------------------------------------

def read_project_instructions():
    """Read AGENTS.md from the current working directory, if present."""
    path = os.path.join(os.getcwd(), "AGENTS.md")
    if not os.path.isfile(path):
        return ""

    try:
        with open(path, "r", encoding="utf-8") as file:
            instructions = file.read().strip()
    except OSError as error:
        return f"Could not read AGENTS.md: {error}"

    if not instructions:
        return ""
    return "\n\nProject instructions (from AGENTS.md):\n" + instructions


# --------------------------------------------------
# 4. TOOL DEFINITIONS
# --------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file and return its contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file"}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file with the provided content, after asking permission.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path of the file to write"},
                    "content": {"type": "string", "description": "Complete content to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a terminal command in the current project folder, after asking permission.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Terminal command to execute"}
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "use_skill",
            "description": "Load a skill's SKILL.md instructions by its name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Name of the skill folder"}
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_subagent",
            "description": (
                "Delegate a substantial independent search or subtask to a separate agent. "
                "The subagent has its own temporary conversation and returns only a concise result."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "A complete, self-contained description of what the subagent should do",
                    }
                },
                "required": ["task"],
            },
        },
    },
]

# A subagent receives every tool except run_subagent. This prevents recursion.
SUBAGENT_TOOLS = [
    tool for tool in TOOLS if tool["function"]["name"] != "run_subagent"
]


# --------------------------------------------------
# 5. LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

def load_dotenv(path):
    """Load KEY=VALUE lines without overwriting existing environment variables."""
    if not os.path.exists(path):
        return

    try:
        with open(path, "r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                os.environ.setdefault(
                    key.strip(), value.strip().strip('"').strip("'")
                )
    except OSError as error:
        print(f"Warning: Could not read {path}: {error}", file=sys.stderr)


# --------------------------------------------------
# 6. SYSTEM PROMPT
# --------------------------------------------------

def build_system_prompt():
    """Build the main agent prompt, including available skills and AGENTS.md."""
    skills = discover_skills()
    if skills:
        skill_list = "\n".join(
            f"- {name}: {skill['description']}"
            for name, skill in sorted(skills.items())
        )
    else:
        skill_list = "No skills are currently available."

    prompt = f"""You are a coding assistant running in the user's terminal.

The current working directory is: {os.getcwd()}
The operating system is: {platform.system()}

You can use read_file to read files.
To create or change a file, use write_file with its complete new content.
After writing code, use run_command to run it or run tests when appropriate.
Commands run in the current working directory. Use commands that work on the operating system shown above.
The write_file and run_command tools will ask the user for permission.
If permission is denied, do not try to bypass it.

Available skills:
{skill_list}

Use use_skill(name) to load the full instructions for a skill.
Skill folders may contain supporting scripts. When a skill is loaded, follow its instructions.

Subagents:
Use run_subagent(task) for substantial searches that require reading many files but produce a short answer,
or for independent parts of a task that can be investigated separately. Give the subagent a complete,
self-contained task. A subagent has its own temporary history and returns only its final answer.
Do not delegate tiny tasks that are quicker to do directly. Subagents cannot create further subagents.

Keep your answers short and helpful.
"""
    return prompt + read_project_instructions()


# --------------------------------------------------
# 7. CALL THE LLM
# --------------------------------------------------

def call_llm(base_url, api_key, model, messages, tools=None):
    """Send a Chat Completions request and return parsed JSON.

    When tools is None, the tools field is omitted. Compaction uses this so
    the model produces a plain-text summary rather than requesting a tool.
    """
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
    }
    if tools is not None:
        body["tools"] = tools

    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api_key,
            "User-Agent": "my-coding-harness/0.1",
        },
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


# --------------------------------------------------
# 8. PERMISSION HANDLING
# --------------------------------------------------

def ask_permission(question):
    """Ask the user before performing a potentially destructive action."""
    if "--yes" in sys.argv:
        return True

    print(question + " [y/N] ", end="", flush=True)
    try:
        answer = input()
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


# --------------------------------------------------
# 9. TOOL IMPLEMENTATIONS (PHASES 1 AND 3)
# --------------------------------------------------

def read_file(path):
    """Read a text file and return its contents."""
    try:
        with open(path, "r", encoding="utf-8") as file:
            return file.read()
    except OSError as error:
        return f"Error reading file: {error}"


def write_file(path, content):
    """Create or overwrite a file after obtaining permission."""
    if not ask_permission(f"Allow writing to {path}?"):
        return "Denied: the user did not allow this write."

    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            file.write(content)
        return f"Wrote {len(content)} characters to {path}"
    except Exception as error:
        return f"Error writing file: {error}"


def run_command(command):
    """Run a shell command with permission, timeout, and output-size protection."""
    if not ask_permission(f"Allow running command: {command}?"):
        return "Denied: the user did not allow this command."

    try:
        timeout = int(os.environ.get("LLM_COMMAND_TIMEOUT", DEFAULT_COMMAND_TIMEOUT))
        if timeout <= 0:
            timeout = DEFAULT_COMMAND_TIMEOUT
    except (TypeError, ValueError):
        timeout = DEFAULT_COMMAND_TIMEOUT

    try:
        process = subprocess.Popen(
            command,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0),
            start_new_session=(os.name != "nt"),
        )

        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                # Kill the shell and its child processes; otherwise a child can
                # keep stdout/stderr pipes open and make communicate() hang.
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                    capture_output=True,
                    text=True,
                )
            else:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            try:
                process.kill()
            except OSError:
                pass
            process.communicate()
            return f"Error: command timed out after {timeout} seconds"

        output = f"Exit code: {process.returncode}\n" + (stdout or "") + (stderr or "")
        if len(output) > MAX_OUTPUT_LENGTH:
            extra = len(output) - MAX_OUTPUT_LENGTH
            output = output[:MAX_OUTPUT_LENGTH]
            output += f"\n[output truncated: {extra} more characters]"
        return output
    except Exception as error:
        return f"Error running command: {error}"


# --------------------------------------------------
# 10. SUBAGENTS (PHASE 5A)
# --------------------------------------------------

def run_subagent(task):
    """Run an independent agent with fresh history and return only its answer."""
    if not isinstance(task, str) or not task.strip():
        return "Error: The subagent task must be a non-empty string."

    if not RUNTIME_CONFIG:
        return "Error: Subagent runtime is not configured."

    base_url = RUNTIME_CONFIG["base_url"]
    api_key = RUNTIME_CONFIG["api_key"]
    model = RUNTIME_CONFIG["model"]

    subagent_system_prompt = (
        RUNTIME_CONFIG["system_prompt"]
        + "\n\nYou are a subagent. Complete only the task you were given. "
        "Use the available tools as needed, then reply with a concise, useful summary. "
        "You cannot start other subagents."
    )
    sub_messages = [
        {"role": "system", "content": subagent_system_prompt},
        {"role": "user", "content": task.strip()},
    ]

    answer, success = agent_loop(
        sub_messages,
        base_url,
        api_key,
        model,
        tools=SUBAGENT_TOOLS,
    )
    if not success:
        return f"Subagent stopped before completing the task. Partial result: {answer}"
    return answer or "The subagent completed the task but returned no text."


# --------------------------------------------------
# 11. TOOL REGISTRY AND EXECUTION
# --------------------------------------------------

TOOL_FUNCTIONS = {
    "read_file": read_file,
    "write_file": write_file,
    "run_command": run_command,
    "use_skill": use_skill,
    "run_subagent": run_subagent,
}


def execute_tool(name, arguments_json, tool_functions=None):
    """Parse tool arguments, find the implementation, and execute it."""
    try:
        args = json.loads(arguments_json)
        if not isinstance(args, dict):
            return "Error: Tool arguments must be a JSON object."
        registry = TOOL_FUNCTIONS if tool_functions is None else tool_functions
        if name not in registry:
            return f"Error: Unknown tool '{name}'."
        return str(registry[name](**args))
    except Exception as error:
        return f"Error: {error}"


# --------------------------------------------------
# 12. CONTEXT ESTIMATION AND COMPACTION (PHASE 5C)
# --------------------------------------------------

def estimate_tokens(messages):
    """Roughly estimate tokens as serialized JSON character count divided by four."""
    serialized = json.dumps(messages, ensure_ascii=False)
    return len(serialized) // 4


def get_context_limit():
    """Read LLM_CONTEXT_LIMIT, falling back to a generous default."""
    try:
        limit = int(os.environ.get("LLM_CONTEXT_LIMIT", DEFAULT_CONTEXT_LIMIT))
        return limit if limit > 0 else DEFAULT_CONTEXT_LIMIT
    except (TypeError, ValueError):
        return DEFAULT_CONTEXT_LIMIT


def compact_history(messages, base_url, api_key, model, preserve_latest_user=True):
    """Summarise older history and replace it with a compact conversation summary.

    When preserve_latest_user is true, the newest user message is kept verbatim.
    This means compaction cuts at a user-message boundary and never separates an
    assistant tool_calls message from the tool messages that answer it.
    """
    if len(messages) <= 1:
        return False

    system_message = messages[0]
    latest_user = None
    if preserve_latest_user and messages[-1].get("role") == "user":
        latest_user = messages[-1]
        old_messages = messages[1:-1]
    else:
        old_messages = messages[1:]

    if not old_messages:
        return False

    summary_request = [
        {
            "role": "system",
            "content": "You summarise coding-assistant conversations accurately and concisely.",
        },
        {
            "role": "user",
            "content": (
                "Summarise this conversation. Keep the important facts, decisions, "
                "file names, commands, unfinished tasks, and user preferences. "
                "Do not claim that unfinished work was completed.\n\n"
                "Conversation messages (JSON):\n"
                + json.dumps(old_messages, ensure_ascii=False)
            ),
        },
    ]

    data = call_llm(base_url, api_key, model, summary_request, tools=None)
    summary = data["choices"][0]["message"].get("content") or ""
    if not summary.strip():
        return False

    compacted = [
        system_message,
        {
            "role": "user",
            "content": "Summary of the earlier conversation:\n\n" + summary.strip(),
        },
        {"role": "assistant", "content": "Understood. I will use this summary as context."},
    ]
    if latest_user is not None:
        compacted.append(latest_user)

    messages[:] = compacted
    return True


def maybe_compact_history(messages, base_url, api_key, model):
    """Compact automatically when the estimated history exceeds its limit."""
    limit = get_context_limit()
    current = estimate_tokens(messages)
    if current <= limit:
        return False

    print(
        f"[context] Estimated {current} tokens; limit is {limit}. Compacting history...",
        file=sys.stderr,
    )
    compacted = compact_history(
        messages,
        base_url,
        api_key,
        model,
        preserve_latest_user=True,
    )
    if compacted:
        print(
            f"[context] Compacted history to approximately {estimate_tokens(messages)} tokens.",
            file=sys.stderr,
        )
    else:
        print("[context] Could not compact the conversation history.", file=sys.stderr)
    return compacted


# --------------------------------------------------
# 13. AGENT LOOP (PHASE 2)
# --------------------------------------------------

def agent_loop(messages, base_url, api_key, model, tools=None):
    """Call the model repeatedly, execute tools, and stop at a final answer."""
    available_tools = TOOLS if tools is None else tools
    allowed_names = {tool["function"]["name"] for tool in available_tools}
    available_functions = {
        name: function
        for name, function in TOOL_FUNCTIONS.items()
        if name in allowed_names
    }

    for _step in range(MAX_STEPS):
        data = call_llm(base_url, api_key, model, messages, available_tools)
        assistant_message = data["choices"][0]["message"]
        tool_calls = assistant_message.get("tool_calls") or []

        saved_message = {
            "role": assistant_message.get("role", "assistant"),
            "content": assistant_message.get("content"),
        }
        if tool_calls:
            saved_message["tool_calls"] = tool_calls
        messages.append(saved_message)

        if not tool_calls:
            return assistant_message.get("content") or "", True

        for tool_call in tool_calls:
            function_data = tool_call.get("function", {})
            tool_name = function_data.get("name", "")
            tool_arguments = function_data.get("arguments", "{}")
            print(
                f"  -> Executing {tool_name}({tool_arguments})",
                file=sys.stderr,
            )
            result = execute_tool(
                tool_name,
                tool_arguments,
                tool_functions=available_functions,
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.get("id", ""),
                    "content": str(result),
                }
            )

        # The assistant tool-call message and all its tool results have now
        # been appended together. Compaction, if needed, is safe at this point.
        if estimate_tokens(messages) > get_context_limit():
            compact_history(
                messages,
                base_url,
                api_key,
                model,
                preserve_latest_user=False,
            )

    return "Stopped: reached the step limit.", False


# --------------------------------------------------
# 14. INPUT HANDLING AND SLASH COMMANDS
# --------------------------------------------------

def print_help():
    """Print built-in commands and discovered skill commands."""
    print("Available commands:")
    print("/help     - Show available commands")
    print("/clear    - Clear conversation history")
    print("/tokens   - Show estimated context usage")
    print("/compact  - Summarise the conversation history now")
    print("/exit     - Exit the harness")

    skills = discover_skills()
    if skills:
        print("\nAvailable skills:")
        for name, skill in sorted(skills.items()):
            print(f"/{name} - {skill['description']}")


def handle_input(line, messages, base_url, api_key, model):
    """Handle a normal user message, built-in command, or skill command."""
    line = line.strip()
    if not line:
        return False

    if line.startswith("/"):
        command_parts = line.split(maxsplit=1)
        command = command_parts[0]
        arguments = command_parts[1] if len(command_parts) > 1 else ""

        if command == "/exit":
            return True

        if command == "/clear":
            del messages[1:]
            print("Conversation cleared.")
            return False

        if command == "/help":
            print_help()
            return False

        if command == "/tokens":
            print(
                f"Estimated context usage: {estimate_tokens(messages)} tokens "
                f"(limit: {get_context_limit()})."
            )
            return False

        if command == "/compact":
            before = estimate_tokens(messages)
            compacted = compact_history(
                messages,
                base_url,
                api_key,
                model,
                preserve_latest_user=False,
            )
            if compacted:
                print(
                    f"Conversation compacted: approximately {before} -> "
                    f"{estimate_tokens(messages)} tokens."
                )
            else:
                print("There is not enough conversation history to compact.")
            return False

        # Any other slash command may be a discovered skill.
        skills = discover_skills()
        skill_name = command[1:]
        if skill_name not in skills:
            print(f"Unknown command: {command}")
            return False

        skill = skills[skill_name]
        instructions = skill["body"]
        if "$ARGUMENTS" in instructions:
            instructions = instructions.replace("$ARGUMENTS", arguments)
        elif arguments:
            instructions += f"\n\nUser arguments:\n{arguments}"

        messages.append(
            {
                "role": "user",
                "content": (
                    f"Use the '{skill_name}' skill and follow these instructions:\n\n"
                    f"Skill folder: {skill['folder']}\n\n{instructions}"
                ),
            }
        )
        maybe_compact_history(messages, base_url, api_key, model)
        answer, _success = agent_loop(messages, base_url, api_key, model)
        print(answer)
        return False

    messages.append({"role": "user", "content": line})
    maybe_compact_history(messages, base_url, api_key, model)
    answer, _success = agent_loop(messages, base_url, api_key, model)
    print(answer)
    return False


# --------------------------------------------------
# 15. MAIN FUNCTION
# --------------------------------------------------

def main():
    """Load configuration and start one-shot or interactive chat mode."""
    global RUNTIME_CONFIG

    # Look in the current directory and beside the harness package.
    load_dotenv(os.path.join(os.getcwd(), ".env"))
    script_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    load_dotenv(os.path.join(script_root, ".env"))

    base_url = os.environ.get("LLM_BASE_URL", "")
    api_key = os.environ.get("LLM_API_KEY", "")
    model = os.environ.get("LLM_MODEL", "")

    if not base_url or not api_key or not model:
        print(
            "Error: Please set LLM_BASE_URL, LLM_API_KEY and LLM_MODEL.",
            file=sys.stderr,
        )
        return 1

    system_prompt = build_system_prompt()
    RUNTIME_CONFIG = {
        "base_url": base_url,
        "api_key": api_key,
        "model": model,
        "system_prompt": system_prompt,
    }

    messages = [{"role": "system", "content": system_prompt}]

    try:
        # ONE-SHOT MODE: python harness/main.py -p "your prompt"
        if "-p" in sys.argv:
            prompt_index = sys.argv.index("-p") + 1
            if prompt_index >= len(sys.argv):
                print("Error: Please provide a prompt after -p.", file=sys.stderr)
                return 1
            handle_input(
                sys.argv[prompt_index], messages, base_url, api_key, model
            )
            return 0

        # INTERACTIVE CHAT MODE
        while True:
            try:
                line = input("> ")
            except EOFError:
                break

            if not line.strip():
                continue

            should_exit = handle_input(
                line, messages, base_url, api_key, model
            )
            if should_exit:
                break

        return 0

    except urllib.error.HTTPError as error:
        if error.code == 401:
            message = "Invalid API key. Please check your LLM_API_KEY."
        elif error.code == 429:
            message = "Rate limit exceeded. Please wait and try again."
        elif error.code == 404:
            message = "Endpoint or model not found. Check LLM_BASE_URL and LLM_MODEL."
        else:
            message = f"The API returned HTTP {error.code}."

        try:
            details = error.read().decode("utf-8", errors="replace")
        except Exception:
            details = ""
        if details:
            message += f" Details: {details[:1000]}"
        print(f"Error: {message}", file=sys.stderr)
        return 1

    except urllib.error.URLError as error:
        print(
            f"Error: Could not connect to the LLM server. {error.reason}",
            file=sys.stderr,
        )
        return 1

    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    finally:
        RUNTIME_CONFIG = None


# --------------------------------------------------
# 16. RUN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":
    sys.exit(main())
