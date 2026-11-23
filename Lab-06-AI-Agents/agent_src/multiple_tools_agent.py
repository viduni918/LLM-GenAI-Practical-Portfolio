
import re
import ast
import operator
import platform
import subprocess
import tempfile
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import psutil

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)


# ==========================================
# 1. INITIALIZE LOCAL LLM
# ==========================================

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# ==========================================
# 2. CALCULATOR TOOL
# ==========================================

@tool
def calculator(expression: str) -> str:
    """Perform a mathematical calculation, for example '25 * 4'."""

    # Accept the symbols people actually type
    expression = (
        expression.replace("×", "*")
        .replace("÷", "/")
        .replace("^", "**")
    )
    expression = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", expression)

    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos
    }

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in operations:
            return operations[type(node.op)](evaluate(node.operand))
        raise ValueError("Unsupported expression")

    try:
        result = evaluate(ast.parse(expression, mode="eval").body)

        if isinstance(result, float) and result.is_integer():
            result = int(result)

        return f"{expression} = {result}"

    except Exception as e:
        return f"Calculation error: {e}"


# ==========================================
# 3. DATE AND TIME TOOL
# ==========================================

@tool
def get_date_time() -> str:
    """Get the current date, day and time (Sri Lanka)."""

    now = datetime.now(ZoneInfo("Asia/Colombo"))

    return now.strftime("Date: %A, %d %B %Y\nTime: %I:%M %p")


# ==========================================
# 4. NOTEPAD TOOL
# ==========================================

@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad showing the given text."""

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".txt",
            encoding="utf-8",
            delete=False
        ) as file:
            file.write(text)
            file_path = file.name

        print("\n[EXECUTING] Opening Notepad...")

        subprocess.Popen(["notepad.exe", file_path])

        return f"Notepad opened with the text: {text}"

    except Exception as e:
        return f"Notepad error: {e}"


# ==========================================
# 5. FILE SEARCH TOOL
# ==========================================

@tool
def search_files(directory: str, pattern: str) -> str:
    """Search a folder (and its sub-folders) for files.
    pattern can be an extension like 'pdf' or '.pdf',
    or part of a file name like 'report'."""

    try:
        folder = Path(directory.strip().strip('"')).expanduser()

        if not folder.is_dir():
            return f"The directory '{directory}' does not exist."

        pattern = pattern.strip().lower()

        # 'pdf', '.pdf', '*.pdf' or 'PDF files' -> extension search
        ext_match = re.fullmatch(r"\*?\.?([a-z0-9]{1,5})(?: files?)?", pattern)

        if ext_match:
            ext = "." + ext_match.group(1)
            files = [
                p for p in folder.rglob("*")
                if p.is_file() and p.suffix.lower() == ext
            ]
        else:
            files = [
                p for p in folder.rglob("*")
                if p.is_file() and pattern in p.name.lower()
            ]

        if not files:
            return "No matching files found."

        listing = "\n".join(str(p) for p in files[:50])

        return f"Found {len(files)} file(s):\n{listing}"

    except Exception as e:
        return f"File search error: {e}"


# ==========================================
# 6. FILE CREATION TOOL
# ==========================================

@tool
def create_file(directory: str, filename: str, content: str) -> str:
    """Create a new .txt file in a folder with the given content."""

    try:
        folder = Path(directory.strip().strip('"')).expanduser().resolve()

        if not folder.is_dir():
            return f"The directory '{directory}' does not exist."

        filename = filename.strip()

        if Path(filename).name != filename:
            return "Please provide a filename without a directory path."

        if not filename.lower().endswith(".txt"):
            filename += ".txt"

        file_path = folder / filename

        # "x" mode prevents overwriting an existing file
        with file_path.open("x", encoding="utf-8") as file:
            file.write(content)

        return f"File created successfully: {file_path}"

    except FileExistsError:
        return "A file with this name already exists."

    except Exception as e:
        return f"File creation error: {e}"


# ==========================================
# 7. SYSTEM INFORMATION TOOL
# ==========================================

@tool
def get_system_information() -> str:
    """Get the computer specifications: OS, processor and memory (RAM)."""

    try:
        memory = psutil.virtual_memory()

        return (
            f"Operating System: {platform.system()} {platform.release()}\n"
            f"OS Version: {platform.version()}\n"
            f"Computer Name: {platform.node()}\n"
            f"Processor: {platform.processor()}\n"
            f"CPU Cores: {psutil.cpu_count(logical=False)} physical, "
            f"{psutil.cpu_count()} logical\n"
            f"Architecture: {platform.machine()}\n"
            f"Total RAM: {memory.total / (1024 ** 3):.2f} GB\n"
            f"Available RAM: {memory.available / (1024 ** 3):.2f} GB\n"
            f"RAM Usage: {memory.percent}%"
        )

    except Exception as e:
        return f"System information error: {e}"


# ==========================================
# 8. REGISTER ALL TOOLS
# ==========================================

tools = [
    calculator,
    get_date_time,
    open_notepad,
    search_files,
    create_file,
    get_system_information
]

tool_map = {t.name: t for t in tools}

agent = llm.bind_tools(tools)


# ==========================================
# 9. AGENT EXECUTION LOOP
# ==========================================

SYSTEM_PROMPT = """
You are a helpful Windows desktop AI agent.

TOOLS - choose the ONE tool that matches the request:

1. calculator: any arithmetic. Use * for multiply. Never calculate yourself.
2. get_date_time: today's date or the current time.
3. open_notepad: open Notepad and write text. Pass only the text to write.
4. search_files: find files in a folder. directory = the folder path,
   pattern = the extension (e.g. 'pdf') or part of the file name.
5. create_file: create a text file. directory = folder path,
   filename = e.g. 'test.txt', content = the text to put in the file.
6. get_system_information: computer specifications.

RULES:
- Copy folder paths exactly as the user typed them.
- Base your answer ONLY on the tool result. Never invent results.
- If required information is missing, ask the user.
- Reply briefly. For file lists and specifications, show the tool result.
"""


def run_agent(question):

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=question)
    ]

    used_calls = set()

    for _ in range(5):

        response = agent.invoke(messages)

        if not response.tool_calls:
            return response.content

        # Stop the small model from repeating the same tool call
        new_calls = [
            c for c in response.tool_calls
            if (c["name"], str(c["args"])) not in used_calls
        ]

        if not new_calls:
            return llm.invoke(messages).content

        messages.append(response)

        for call in response.tool_calls:

            used_calls.add((call["name"], str(call["args"])))

            print("\n[TOOL SELECTED]", call["name"])
            print("[TOOL ARGUMENTS]", call["args"])

            selected_tool = tool_map.get(call["name"])

            if selected_tool:
                try:
                    result = selected_tool.invoke(call["args"])
                except Exception as e:
                    result = f"Tool error: {e}"
            else:
                result = "Unknown tool selected."

            print("[TOOL RESULT]", result)

            messages.append(
                ToolMessage(content=str(result), tool_call_id=call["id"])
            )

    return llm.invoke(messages).content


# ==========================================
# 10. CHAT INTERFACE
# ==========================================

if __name__ == "__main__":

    print("\n======================================")
    print("       MULTIPLE TOOLS AI AGENT")
    print("======================================")
    print("Available tools:")
    print("1. Calculator")
    print("2. Date and Time")
    print("3. Notepad")
    print("4. File Search")
    print("5. File Creation")
    print("6. System Information")
    print("\nType 'exit' to stop the agent.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Agent stopped.")
            break

        if not question:
            continue

        print("\nAgent:", run_agent(question))
