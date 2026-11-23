
import subprocess
import time
import re
import ast
import operator

import pyautogui
import pygetwindow as gw

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)

# ==========================================
# 1. INITIALIZE LLM
# ==========================================

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# ==========================================
# 2. HELPERS
# ==========================================

def normalize_expression(expression):
    """Convert symbols people type (×, ÷, x) into * and /."""

    expression = expression.replace("×", "*").replace("÷", "/")
    expression = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", expression)
    return expression.strip()


def safe_eval(expression):
    """Safely calculate the answer (used to report the result)."""

    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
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

    result = evaluate(ast.parse(expression, mode="eval").body)

    if isinstance(result, float) and result.is_integer():
        result = int(result)

    return result


def find_calculator_window():
    """Find the real Calculator window (exact title, not e.g. VS Code)."""

    for window in gw.getAllWindows():
        if window.title.strip() == "Calculator":
            return window
    return None


# ==========================================
# 3. CALCULATOR TOOL
# ==========================================

@tool
def open_calculator(expression: str) -> str:
    """Open Windows Calculator and enter a mathematical expression,
    for example '7 * 4'."""

    expression = normalize_expression(expression)

    allowed = set("0123456789+-*/(). ")

    if not expression or not all(c in allowed for c in expression):
        return "Invalid mathematical expression."

    try:
        result = safe_eval(expression)
    except Exception:
        return "Invalid mathematical expression."

    print("\n[EXECUTING] Opening Windows Calculator...")

    window = find_calculator_window()

    if window is None:
        subprocess.Popen("calc.exe")

        # Wait up to 10 seconds for the window to appear
        for _ in range(20):
            time.sleep(0.5)
            window = find_calculator_window()
            if window:
                break

    if window is None:
        return "Calculator window not found."

    try:
        if window.isMinimized:
            window.restore()
        window.activate()
    except Exception:
        # activate() sometimes raises on Windows even when it works
        pass

    time.sleep(1.5)

    # Click inside the window to give it keyboard focus
    pyautogui.click(window.left + window.width // 2, window.top + 15)

    # Clear any previous calculation
    pyautogui.press("esc")

    pyautogui.write(expression.replace(" ", ""), interval=0.3)
    pyautogui.press("enter")

    time.sleep(1)

    print("[SUCCESS] Expression entered into Calculator.")

    return f"Entered {expression} into Windows Calculator. Result: {result}"


# ==========================================
# 4. REGISTER TOOL
# ==========================================

tools = [open_calculator]

tool_map = {t.name: t for t in tools}

agent = llm.bind_tools(tools)


# ==========================================
# 5. AGENT EXECUTION LOOP
# ==========================================

SYSTEM_PROMPT = """
You are a desktop AI agent.

When the user asks for a calculation, you MUST call the
open_calculator tool ONCE with the full expression using
* for multiply and / for divide.

Do not calculate the answer yourself.
After the tool runs, reply with one short sentence giving the result.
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

        # Stop the small model from opening Calculator again and again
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

            result = (
                selected_tool.invoke(call["args"])
                if selected_tool else "Unknown tool selected."
            )

            print("[TOOL RESULT]", result)

            messages.append(
                ToolMessage(content=str(result), tool_call_id=call["id"])
            )

    return llm.invoke(messages).content


# ==========================================
# 6. RUN AGENT
# ==========================================

if __name__ == "__main__":

    print("\n======================================")
    print("        CALCULATOR AI AGENT")
    print("======================================")
    print("Example: Calculate 7 * 4")
    print("Type 'exit' to stop the agent.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Agent stopped.")
            break

        if not question:
            continue

        print("\nAgent:", run_agent(question))
