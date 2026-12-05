
"""
My Coding Harness - Phase 4
===========================

Phase 0: LLM API connection and environment configuration
Phase 1: read_file tool and tool execution
Phase 2: agent loop, chat history, and slash commands
Phase 3: write_file, run_command, and permission checks
Phase 4: skill discovery, skill slash commands, and use_skill tool
"""

import json
import os
import platform
import re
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


# --------------------------------------------------
# 2. SKILL DISCOVERY AND LOADING
# --------------------------------------------------

def get_skill_directories():
    """Return supported skill directories."""
    return [
        path for path in [
            os.path.join(os.getcwd(), "skills"),
            os.path.join(os.getcwd(), "examples", "skills"),
        ]
        if os.path.isdir(path)
    ]


def read_skill_file(skill_folder):
    """Read SKILL.md and extract its description and instructions."""
    skill_file = os.path.join(skill_folder, "SKILL.md")

    try:
        with open(skill_file, "r", encoding="utf-8") as file:
            content = file.read()
    except OSError:
        return None

    description = ""
    body = content.strip()

    # Read optional YAML frontmatter.
    if body.startswith("---"):
        parts = body.split("---", 2)

        if len(parts) == 3:
            metadata = parts[1]
            body = parts[2].strip()

            for line in metadata.splitlines():
                match = re.match(
                    r"^\s*description\s*:\s*(.*?)\s*$",
                    line
                )

                if match:
                    description = (
                        match.group(1).strip().strip('"').strip("'")
                    )
                    break

    # Fallback: use the first non-empty heading or line.
    if not description:
        for line in body.splitlines():
            line = line.strip().lstrip("#").strip()

            if line:
                description = line[:160]
                break

    return {
        "description": description or "No description provided.",
        "body": body
    }


def discover_skills():
    """Discover skills from supported skill directories."""
    skills = {}

    # The normal skills/ directory takes priority.
    for directory in reversed(get_skill_directories()):
        try:
            entries = os.listdir(directory)
        except OSError:
            continue

        for entry in entries:
            skill_folder = os.path.join(directory, entry)
            skill_file = os.path.join(skill_folder, "SKILL.md")

            if not os.path.isdir(skill_folder):
                continue

            if not os.path.isfile(skill_file):
                continue

            skill_data = read_skill_file(skill_folder)

            if skill_data is not None:
                skills[entry] = {
                    **skill_data,
                    "folder": skill_folder
                }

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
# 3. TOOL DEFINITIONS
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
                    "path": {
                        "type": "string",
                        "description": "Path to the file"
                    }
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file with the provided content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path of the file to write"
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete content to write"
                    }
                },
                "required": ["path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a terminal command in the current project folder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Terminal command to execute"
                    }
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "use_skill",
            "description": "Load a skill's SKILL.md instructions by its name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Name of the skill folder"
                    }
                },
                "required": ["name"]
            }
        }
    }
]


# --------------------------------------------------
# 4. LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

def load_dotenv(path):
    """Load KEY=VALUE lines without overwriting existing variables."""

    if not os.path.exists(path):
        return

    with open(path, encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)

            os.environ.setdefault(
                key.strip(),
                value.strip().strip('"').strip("'")
            )


# --------------------------------------------------
# 5. SYSTEM PROMPT
# --------------------------------------------------

def build_system_prompt():
    """Create instructions and advertise available skills."""

    skills = discover_skills()

    if skills:
        skill_list = "\n".join(
            f"- {name}: {skill['description']}"
            for name, skill in sorted(skills.items())
        )
    else:
        skill_list = "No skills are currently available."

    return f"""You are a coding assistant running in the user's terminal.

The current working directory is: {os.getcwd()}
The operating system is: {platform.system()}

You can use read_file to read files.

To create or change a file, use write_file
with its complete new content.

After writing code, use run_command to run it
or run tests when appropriate.

Commands run in the current working directory.
Use commands that work on the operating system shown above.

The write_file and run_command tools will ask
the user for permission.

If permission is denied, do not try to bypass it.

Available skills:
{skill_list}

Use use_skill(name) to load the full instructions for a skill.
Skill folders may contain supporting scripts.

When a skill is loaded, follow its instructions.

Keep your answers short and helpful.
"""


# --------------------------------------------------
# 6. CALL THE LLM
# --------------------------------------------------

def call_llm(base_url, api_key, model, messages, tools):
    """Send a Chat Completions request and return parsed JSON."""

    url = base_url.rstrip("/") + "/chat/completions"

    body = {
        "model": model,
        "messages": messages,
        "tools": tools
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api_key,
            "User-Agent": "my-coding-harness/0.1"
        },
        method="POST"
    )

    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


# --------------------------------------------------
# 7. PERMISSION HANDLING
# --------------------------------------------------

def ask_permission(question):
    """Ask the user before performing an action."""

    if "--yes" in sys.argv:
        return True

    print(question + " [y/N] ", end="", flush=True)

    try:
        answer = input()
    except EOFError:
        return False

    return answer.strip().lower() in ("y", "yes")


# --------------------------------------------------
# 8. TOOL IMPLEMENTATIONS
# --------------------------------------------------

def read_file(path):
    """Read a text file and return its contents."""

    try:
        with open(path, "r", encoding="utf-8") as file:
            return file.read()

    except OSError as error:
        return f"Error reading file: {error}"


def write_file(path, content):
    """Create or overwrite a file after permission."""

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
    """Run a terminal command with permission and timeout protection."""

    if not ask_permission(f"Allow running command: {command}?"):
        return "Denied: the user did not allow this command."

    try:
        timeout = int(
            os.environ.get(
                "LLM_COMMAND_TIMEOUT",
                DEFAULT_COMMAND_TIMEOUT
            )
        )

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
            creationflags=(
                subprocess.CREATE_NEW_PROCESS_GROUP
                if os.name == "nt" else 0
            ),
            start_new_session=(os.name != "nt")
        )

        try:
            stdout, stderr = process.communicate(timeout=timeout)

        except subprocess.TimeoutExpired:

            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                    capture_output=True,
                    text=True
                )
            else:
                import signal
                os.killpg(process.pid, signal.SIGKILL)

            process.kill()
            process.communicate()

            return f"Error: command timed out after {timeout} seconds"

        output = f"Exit code: {process.returncode}\n"
        output += stdout or ""
        output += stderr or ""

        if len(output) > MAX_OUTPUT_LENGTH:
            extra = len(output) - MAX_OUTPUT_LENGTH
            output = output[:MAX_OUTPUT_LENGTH]
            output += f"\n[output truncated: {extra} more characters]"

        return output

    except Exception as error:
        return f"Error running command: {error}"


# --------------------------------------------------
# 9. TOOL REGISTRY
# --------------------------------------------------

TOOL_FUNCTIONS = {
    "read_file": read_file,
    "write_file": write_file,
    "run_command": run_command,
    "use_skill": use_skill
}


# --------------------------------------------------
# 10. EXECUTE REQUESTED TOOL
# --------------------------------------------------

def execute_tool(name, arguments_json):
    """Find the requested tool and execute it."""

    try:
        args = json.loads(arguments_json)

        if not isinstance(args, dict):
            return "Error: Tool arguments must be a JSON object."

        if name not in TOOL_FUNCTIONS:
            return f"Error: Unknown tool '{name}'."

        return str(TOOL_FUNCTIONS[name](**args))

    except Exception as error:
        return f"Error: {error}"


# --------------------------------------------------
# 11. AGENT LOOP
# --------------------------------------------------

def agent_loop(messages, base_url, api_key, model):
    """Repeatedly call the LLM and execute requested tools."""

    for step in range(MAX_STEPS):

        data = call_llm(
            base_url,
            api_key,
            model,
            messages,
            TOOLS
        )

        assistant_message = data["choices"][0]["message"]
        tool_calls = assistant_message.get("tool_calls")

        saved_message = {
            "role": assistant_message["role"],
            "content": assistant_message.get("content")
        }

        if tool_calls:
            saved_message["tool_calls"] = tool_calls

        messages.append(saved_message)

        if not tool_calls:
            return assistant_message.get("content") or "", True

        for tool_call in tool_calls:

            tool_name = tool_call["function"]["name"]
            tool_arguments = tool_call["function"]["arguments"]

            print(
                f"  -> Executing {tool_name}({tool_arguments})",
                file=sys.stderr
            )

            result = execute_tool(
                tool_name,
                tool_arguments
            )

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "content": str(result)
            })

    return "Stopped: reached the step limit.", False


# --------------------------------------------------
# 12. HANDLE USER INPUT AND SLASH COMMANDS
# --------------------------------------------------

def handle_input(line, messages, base_url, api_key, model):
    """Handle normal messages and slash commands."""

    line = line.strip()

    if not line:
        return False

    if line.startswith("/"):

        command_parts = line.split(maxsplit=1)
        command = command_parts[0]
        arguments = command_parts[1] if len(command_parts) > 1 else ""

        if command == "/exit":
            return True

        elif command == "/clear":
            del messages[1:]
            print("Conversation cleared.")
            return False

        elif command == "/help":
            print("Available commands:")
            print("/help  - Show available commands")
            print("/clear - Clear conversation history")
            print("/exit  - Exit the harness")

            skills = discover_skills()

            if skills:
                print("\nAvailable skills:")

                for name, skill in sorted(skills.items()):
                    print(f"/{name} - {skill['description']}")

            return False

        else:
            skills = discover_skills()
            skill_name = command[1:]

            if skill_name not in skills:
                print(f"Unknown command: {command}")
                return False

            skill = skills[skill_name]
            instructions = skill["body"]

            # Replace $ARGUMENTS if present.
            if "$ARGUMENTS" in instructions:
                instructions = instructions.replace(
                    "$ARGUMENTS",
                    arguments
                )

            # Otherwise append the arguments.
            elif arguments:
                instructions += f"\n\nUser arguments:\n{arguments}"

            messages.append({
                "role": "user",
                "content": (
                    f"Use the '{skill_name}' skill and follow these instructions:\n\n"
                    f"Skill folder: {skill['folder']}\n\n"
                    f"{instructions}"
                )
            })

            answer, success = agent_loop(
                messages,
                base_url,
                api_key,
                model
            )

            print(answer)
            return False

    # Normal user message.
    messages.append({
        "role": "user",
        "content": line
    })

    answer, success = agent_loop(
        messages,
        base_url,
        api_key,
        model
    )

    print(answer)

    return False


# --------------------------------------------------
# 13. MAIN FUNCTION
# --------------------------------------------------

def main():

    load_dotenv(".env")

    load_dotenv(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            ".env"
        )
    )

    base_url = os.environ.get("LLM_BASE_URL", "")
    api_key = os.environ.get("LLM_API_KEY", "")
    model = os.environ.get("LLM_MODEL", "")

    if not base_url or not model or not api_key:

        print(
            "Error: Please set LLM_BASE_URL, LLM_API_KEY and LLM_MODEL.",
            file=sys.stderr
        )

        return 1

    messages = [
        {
            "role": "system",
            "content": build_system_prompt()
        }
    ]

    try:

        # ONE-SHOT MODE
        if "-p" in sys.argv:

            prompt_index = sys.argv.index("-p") + 1

            if prompt_index >= len(sys.argv):

                print(
                    "Error: Please provide a prompt after -p.",
                    file=sys.stderr
                )

                return 1

            prompt = sys.argv[prompt_index]

            handle_input(
                prompt,
                messages,
                base_url,
                api_key,
                model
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
                line,
                messages,
                base_url,
                api_key,
                model
            )

            if should_exit:
                break

        return 0

    except urllib.error.HTTPError as error:

        if error.code == 401:
            message = "Invalid API key. Please check your LLM_API_KEY."

        elif error.code == 429:
            message = "Rate limit exceeded. Please wait and try again."

        else:
            message = f"The API returned HTTP {error.code}."

        print(f"Error: {message}", file=sys.stderr)

        return 1

    except urllib.error.URLError as error:

        print(
            f"Error: Could not connect to the LLM server. {error.reason}",
            file=sys.stderr
        )

        return 1

    except Exception as error:

        print(f"Error: {error}", file=sys.stderr)

        return 1


# --------------------------------------------------
# 14. RUN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":
    sys.exit(main())
