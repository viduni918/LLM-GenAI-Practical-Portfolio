
import sqlite3
import ast
import operator
import re
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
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
# 2. CREATE SQLITE DATABASE (LONG-TERM MEMORY)
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATABASE_PATH = BASE_DIR / "agent_memory.db"

conn = sqlite3.connect(DATABASE_PATH)

cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS memory_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT UNIQUE NOT NULL,
    information TEXT NOT NULL
)
""")

conn.commit()

print("[DATABASE] SQLite connected successfully.")
print("[DATABASE]", DATABASE_PATH)


# ==========================================
# 3. SAVE INFORMATION TO LONG-TERM MEMORY
# ==========================================

def save_memory(category, information):

    # Update existing category instead of inserting duplicates
    cursor.execute("""
        INSERT INTO memory_items (category, information)
        VALUES (?, ?)
        ON CONFLICT(category)
        DO UPDATE SET information = excluded.information
    """, (category, information))

    conn.commit()

    print(f"[SAVED] {category}: {information}")


# ==========================================
# 4. DETECT AND EXTRACT PERSONAL INFORMATION
# ==========================================

# Words that follow "I am" but are not names
NOT_NAMES = {
    "a", "an", "the", "fine", "good", "ok", "okay", "from", "in",
    "at", "here", "not", "so", "very", "doing", "feeling", "studying",
    "learning", "working", "living", "going", "trying", "happy", "sad",
    "tired", "student", "interested", "looking"
}


def extract_personal_information(question):

    extracted = []

    # Name: "My name is Viduni" / "call me Viduni"
    name_match = re.search(
        r"\b(?:my name is|call me)\s+([A-Za-z][A-Za-z'-]*)",
        question,
        re.IGNORECASE
    )

    if not name_match:
        # Name: "I am Viduni" / "I'm Viduni" / "Hi Im Viduni"
        # (name must start with a capital letter)
        name_match = re.search(
            r"\b(?i:i am|i'm|im)\s+([A-Z][A-Za-z'-]*)\b",
            question
        )

    if name_match and name_match.group(1).lower() not in NOT_NAMES:
        extracted.append(("name", name_match.group(1).strip()))

    # Education: "I am a Data Science student"
    education_match = re.search(
        r"\b(?:i am|i'm|im)\s+(?:a|an)\s+(.+?)\s+student\b",
        question,
        re.IGNORECASE
    )

    if education_match:
        extracted.append((
            "education",
            education_match.group(1).strip().title() + " student"
        ))

    # Education: "I study Data Science"
    study_match = re.search(
        r"\bi (?:study|am studying|'m studying)\s+(.+?)(?:[.!?,]|$)",
        question,
        re.IGNORECASE
    )

    if study_match:
        extracted.append((
            "education",
            study_match.group(1).strip().title()
        ))

    # Location: "I live in Kandy" / "I am from Kandy"
    location_match = re.search(
        r"\b(?:i live in|i am from|i'm from|im from)\s+(.+?)(?:[.!?,]|$)",
        question,
        re.IGNORECASE
    )

    if location_match:
        extracted.append((
            "location",
            location_match.group(1).strip()
        ))

    return extracted


# ==========================================
# 5. CALCULATOR TOOL
# ==========================================

def safe_eval(expression):
    """Safely evaluate a basic arithmetic expression."""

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
            return operations[type(node.op)](
                evaluate(node.left),
                evaluate(node.right)
            )

        if isinstance(node, ast.UnaryOp) and type(node.op) in operations:
            return operations[type(node.op)](evaluate(node.operand))

        raise ValueError("Unsupported expression")

    result = evaluate(ast.parse(expression, mode="eval").body)

    # Show 100.0 as 100
    if isinstance(result, float) and result.is_integer():
        result = int(result)

    return result


@tool
def calculator(expression: str) -> str:
    """Perform a mathematical calculation.
    Pass only the arithmetic expression, for example '25 * 4'."""

    try:
        return f"{expression} = {safe_eval(expression)}"

    except Exception as e:
        return f"Calculation error: {e}"


# ==========================================
# 6. MEMORY SEARCH TOOL
# ==========================================

@tool
def search_memory(query: str) -> str:
    """Retrieve personal information the USER told you earlier
    (their name, studies/education, or location).
    Use query 'all' when the user asks what you remember about them.
    Do NOT use this for dates, times, maths or university questions."""

    print("\n[MEMORY SEARCH] Query:", query)

    query_lower = query.lower()

    if any(w in query_lower for w in ["all", "everything", "remember", "about me"]):
        category = "all"

    elif any(w in query_lower for w in ["name", "called", "who am i"]):
        category = "name"

    elif any(w in query_lower for w in [
        "study", "student", "education", "degree", "course"
    ]):
        category = "education"

    elif any(w in query_lower for w in [
        "live", "location", "city", "from", "home"
    ]):
        category = "location"

    else:
        # Unknown topic: do NOT dump the whole memory
        print("[MEMORY SEARCH] No matching category.")
        return "No matching memory found."

    if category == "all":
        cursor.execute(
            "SELECT category, information FROM memory_items ORDER BY id"
        )
    else:
        cursor.execute(
            "SELECT category, information FROM memory_items WHERE category = ?",
            (category,)
        )

    results = cursor.fetchall()

    if not results:
        print("[MEMORY SEARCH] No matching information.")
        return f"No stored information about the user's {category}."

    output = "\n".join(
        f"User's {item[0]}: {item[1]}" for item in results
    )

    print("[MEMORY SEARCH] Retrieved:", output.replace("\n", " | "))

    return output


# ==========================================
# 7. DATE AND TIME TOOL
# ==========================================

@tool
def get_date_time() -> str:
    """Get the current date, day and time in Sri Lanka."""

    now = datetime.now(ZoneInfo("Asia/Colombo"))

    return now.strftime(
        "Date: %A, %d %B %Y\nTime: %I:%M %p (Sri Lanka time)"
    )


# ==========================================
# 8. RAG SEARCH TOOL (University knowledge base - Lab 5)
# ==========================================

@tool
def search_university_knowledge(query: str) -> str:
    """Search the university knowledge base (lecture notes, handbooks,
    courses, modules, policies) and return an answer with sources.
    Use this for any question about university or course content."""

    print(f"\n[EXECUTING] Searching university knowledge for: '{query}'...")

    try:
        # Imported here so the agent starts quickly
        from rag_pipeline import ask_university

        result = ask_university(query)

    except Exception as e:
        return f"University knowledge search error: {e}"

    sources = "\n".join(
        f"- {s['document']}, Page {s['page']}" for s in result["sources"]
    )

    return f"{result['answer']}\n\nSources:\n{sources}"


# ==========================================
# 9. REGISTER TOOLS
# ==========================================

tools = [
    calculator,
    search_memory,
    get_date_time,
    search_university_knowledge
]

tool_map = {t.name: t for t in tools}

agent = llm.bind_tools(tools)


# ==========================================
# 10. SHORT-TERM CONVERSATION MEMORY
# ==========================================

conversation_history = []

MAX_HISTORY_MESSAGES = 10   # keep the last 5 exchanges


SYSTEM_PROMPT = """
You are a helpful university student assistant with memory.

TOOLS - choose the ONE tool that matches the question:

1. calculator: any arithmetic. Never calculate yourself.
2. search_memory: ONLY for personal facts the user told you
   (their name, studies, location, or "what do you remember about me").
3. get_date_time: today's date, day or the current time.
4. search_university_knowledge: questions about university subjects,
   courses, modules, lecture content or policies.

RULES:
- Greetings and small talk ("Hi", "Thanks") need no tool.
- Never use search_memory for dates, times, maths or university topics.
- Base your answer ONLY on the tool result. Never invent information.
- If a tool says nothing was found, say you don't know.
- Answer in 1-3 short sentences. Do not describe which tool you used.
- For university answers, keep the source document names and pages.
"""


# ==========================================
# 11. AGENT EXECUTION LOOP
# ==========================================

def run_agent(question):

    # Working memory: detect and save personal information
    extracted = extract_personal_information(question)

    if extracted:
        print("\n[NEW MEMORIES DETECTED]")
        for category, information in extracted:
            save_memory(category, information)

    messages = [SystemMessage(content=SYSTEM_PROMPT)]

    # Short-term memory: previous turns of this conversation
    messages.extend(conversation_history[-MAX_HISTORY_MESSAGES:])

    messages.append(HumanMessage(content=question))

    used_calls = set()
    answer = None

    for _ in range(5):

        response = agent.invoke(messages)

        if not response.tool_calls:
            answer = response.content
            break

        # Small models sometimes repeat the same tool call forever.
        # If every call was already made, ask for a final answer instead.
        new_calls = [
            c for c in response.tool_calls
            if (c["name"], str(c["args"])) not in used_calls
        ]

        if not new_calls:
            answer = llm.invoke(messages).content
            break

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

    if answer is None:
        answer = llm.invoke(messages).content

    # Update short-term memory
    conversation_history.append(HumanMessage(content=question))
    conversation_history.append(AIMessage(content=answer))

    print("\n[SHORT-TERM MEMORY] Conversation updated.")

    return answer


# ==========================================
# 12. TERMINAL CHAT INTERFACE
# ==========================================

if __name__ == "__main__":

    print("\n======================================")
    print(" INTELLIGENT STUDENT AI AGENT")
    print(" SHORT-TERM MEMORY")
    print(" LONG-TERM SQLITE MEMORY")
    print(" WORKING MEMORY")
    print(" RAG UNIVERSITY KNOWLEDGE")
    print("======================================")

    print("Tools: calculator, search_memory, get_date_time,")
    print("       search_university_knowledge")
    print("\nType 'exit' to stop the agent.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("\nAgent stopped.")
            break

        if not question:
            continue

        answer = run_agent(question)

        print("\nAgent:", answer)

    conn.close()

    print("\n[DATABASE] Connection closed.")
