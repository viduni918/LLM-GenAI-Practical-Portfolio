
"""
Part D - AI Agent with Google Calendar tools.

Tools:
  calculator, search_memory, get_date_time, search_university_knowledge
  (from memory_rag_agent.py)
  + check_schedule          - list events for today (or another date)
  + create_calendar_event   - create an event (asks you to approve first)

Setup (one time):
  1. Google Cloud -> enable "Google Calendar API"
  2. Google Auth Platform -> create OAuth client (Desktop app)
     -> Download JSON -> save it here as credentials.json
  3. Add your Gmail address under Audience -> Test users
  4. Run:  python calendar_agent.py
     A browser opens the first time; sign in and allow access.
     The login is saved to token.json.
"""

import re
import socket
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage
)

# Reuse the LLM, memory and tools from Part B / Part C
from memory_rag_agent import (
    llm,
    calculator,
    search_memory,
    get_date_time,
    search_university_knowledge,
    extract_personal_information,
    save_memory,
    conn
)


# ==========================================
# 1. GOOGLE CALENDAR AUTHENTICATION (OAuth)
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
CREDENTIALS_FILE = BASE_DIR / "credentials.json"
TOKEN_FILE = BASE_DIR / "token.json"

SCOPES = ["https://www.googleapis.com/auth/calendar.events"]

TIMEZONE = "Asia/Colombo"
TZ = ZoneInfo(TIMEZONE)

_calendar_service = None

# This environment can resolve Google hosts to IPv6 addresses that are unreachable.
# Restrict DNS results to IPv4 for the Google API connections.
_original_getaddrinfo = socket.getaddrinfo
socket.getaddrinfo = lambda host, port, *args, **kwargs: [
    address
    for address in _original_getaddrinfo(host, port, *args, **kwargs)
    if address[0] == socket.AF_INET
]


def get_calendar_service():
    """Log in to Google once and reuse the Calendar API client."""

    global _calendar_service

    if _calendar_service:
        return _calendar_service

    creds = None

    if TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)

    if not creds or not creds.valid:

        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception:
                creds = None

        if not creds:
            if not CREDENTIALS_FILE.exists():
                raise FileNotFoundError(
                    "credentials.json not found. Download the OAuth client "
                    "JSON from Google Cloud and save it next to this file."
                )

            flow = InstalledAppFlow.from_client_secrets_file(
                str(CREDENTIALS_FILE), SCOPES
            )
            creds = flow.run_local_server(port=0)

        TOKEN_FILE.write_text(creds.to_json())

    _calendar_service = build("calendar", "v3", credentials=creds)

    print("[GOOGLE] Calendar connected.")

    return _calendar_service


# ==========================================
# 2. DATE / TIME PARSING HELPERS
# ==========================================
# Small models send dates and times in many formats
# ("tomorrow", "3pm", "15:30", "11:30 PM"), so parse them here.

def parse_date(text):

    text = (text or "today").strip().lower()
    today = datetime.now(TZ).date()

    if text in ("", "today", "now"):
        return today

    if text == "tomorrow":
        return today + timedelta(days=1)

    if text == "yesterday":
        return today - timedelta(days=1)

    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d",
                "%d %B %Y", "%d %b %Y", "%B %d %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            pass

    raise ValueError(f"Could not understand the date '{text}'. Use YYYY-MM-DD.")


def parse_time(text):

    text = text.strip().lower().replace(".", ":").replace(" ", "")

    match = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?(?::\d{2})?(am|pm)?", text)

    if not match:
        raise ValueError(f"Could not understand the time '{text}'. Use HH:MM.")

    hour = int(match.group(1))
    minute = int(match.group(2) or 0)
    period = match.group(3)

    if period == "pm" and hour != 12:
        hour += 12
    elif period == "am" and hour == 12:
        hour = 0

    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid time '{text}'.")

    return hour, minute


def format_event(event):

    start = event["start"].get("dateTime", event["start"].get("date"))
    end = event["end"].get("dateTime", event["end"].get("date"))
    title = event.get("summary", "(no title)")

    if "T" in start:
        start = datetime.fromisoformat(start).astimezone(TZ).strftime("%I:%M %p")
        end = datetime.fromisoformat(end).astimezone(TZ).strftime("%I:%M %p")
        return f"- {start} to {end}: {title}"

    return f"- All day: {title}"


# ==========================================
# 3. TOOL: CHECK SCHEDULE
# ==========================================

@tool
def check_schedule(date: str = "today") -> str:
    """List the events in the user's Google Calendar for a day.
    date: 'today', 'tomorrow' or YYYY-MM-DD. Default is today."""

    try:
        day = parse_date(date)

        start = datetime(day.year, day.month, day.day, tzinfo=TZ)
        end = start + timedelta(days=1)

        print(f"\n[EXECUTING] Reading Google Calendar for {day}...")

        result = get_calendar_service().events().list(
            calendarId="primary",
            timeMin=start.isoformat(),
            timeMax=end.isoformat(),
            singleEvents=True,
            orderBy="startTime",
            maxResults=50
        ).execute()

        events = result.get("items", [])

        heading = f"Schedule for {day.strftime('%A, %d %B %Y')}:"

        if not events:
            return f"{heading}\nNo events scheduled."

        return heading + "\n" + "\n".join(format_event(e) for e in events)

    except Exception as e:
        return f"Calendar error: {e}"


# ==========================================
# 4. TOOL: CREATE EVENT (with user approval)
# ==========================================

@tool
def create_calendar_event(
    title: str,
    date: str,
    start_time: str,
    end_time: str = "",
    description: str = ""
) -> str:
    """Create a new event in the user's Google Calendar.
    title: event name. date: 'today', 'tomorrow' or YYYY-MM-DD.
    start_time / end_time: e.g. '14:00' or '2pm'.
    If end_time is empty the event lasts 1 hour."""

    try:
        day = parse_date(date)

        sh, sm = parse_time(start_time)
        start = datetime(day.year, day.month, day.day, sh, sm, tzinfo=TZ)

        if end_time:
            eh, em = parse_time(end_time)
            end = datetime(day.year, day.month, day.day, eh, em, tzinfo=TZ)
            if end <= start:
                end += timedelta(days=1)   # e.g. 11pm -> 1am
        else:
            end = start + timedelta(hours=1)

        # Human approval before changing the calendar
        print("\n[APPROVAL REQUIRED] Create this event?")
        print(f"   Title : {title}")
        print(f"   Start : {start.strftime('%A %d %B %Y, %I:%M %p')}")
        print(f"   End   : {end.strftime('%A %d %B %Y, %I:%M %p')}")

        if input("   Create it? (y/n): ").strip().lower() not in ("y", "yes"):
            return "The user cancelled. The event was NOT created."

        event = {
            "summary": title,
            "description": description,
            "start": {"dateTime": start.isoformat(), "timeZone": TIMEZONE},
            "end": {"dateTime": end.isoformat(), "timeZone": TIMEZONE},
        }

        created = get_calendar_service().events().insert(
            calendarId="primary",
            body=event
        ).execute()

        return (
            f"Event created: '{title}' on {start.strftime('%d %B %Y')} "
            f"from {start.strftime('%I:%M %p')} to {end.strftime('%I:%M %p')}.\n"
            f"Link: {created.get('htmlLink')}"
        )

    except Exception as e:
        return f"Calendar error: {e}"


# ==========================================
# 5. REGISTER TOOLS
# ==========================================

tools = [
    calculator,
    search_memory,
    get_date_time,
    search_university_knowledge,
    check_schedule,
    create_calendar_event
]

tool_map = {t.name: t for t in tools}

agent = llm.bind_tools(tools)


def build_system_prompt():

    now = datetime.now(TZ)

    return f"""
You are a helpful university student assistant with memory
and access to the user's Google Calendar.

Today is {now.strftime('%A, %Y-%m-%d')} and the time is
{now.strftime('%H:%M')} (Sri Lanka). Use this to work out
dates like "tomorrow" or "next Monday" as YYYY-MM-DD.

TOOLS - choose the ONE tool that matches the question:

1. calculator: any arithmetic. Never calculate yourself.
2. search_memory: ONLY personal facts the user told you
   (their name, studies, location).
3. get_date_time: current date or time.
4. search_university_knowledge: university subjects, courses,
   modules, lecture content or policies.
5. check_schedule: what is on the calendar / today's schedule /
   am I free. Use date 'today' unless another day is asked.
6. create_calendar_event: add, book or schedule an event.
   Needs title, date and start_time. The title is only the event
   name - do not put the date or time in it. If the title or start time
   is missing, ask the user instead of guessing.

RULES:
- Greetings and small talk need no tool.
- Base your answer ONLY on tool results. Never invent events.
- If the user cancelled an event, say it was not created.
- Answer in 1-3 short sentences, or a short list of events.
"""


# ==========================================
# 6. AGENT EXECUTION LOOP
# ==========================================

conversation_history = []
MAX_HISTORY_MESSAGES = 10


def run_agent(question):

    extracted = extract_personal_information(question)

    if extracted:
        print("\n[NEW MEMORIES DETECTED]")
        for category, information in extracted:
            save_memory(category, information)

    messages = [SystemMessage(content=build_system_prompt())]
    messages.extend(conversation_history[-MAX_HISTORY_MESSAGES:])
    messages.append(HumanMessage(content=question))

    used_calls = set()
    answer = None

    for _ in range(5):

        response = agent.invoke(messages)

        if not response.tool_calls:
            answer = response.content
            break

        # Stop the model from repeating the same tool call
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

    conversation_history.append(HumanMessage(content=question))
    conversation_history.append(AIMessage(content=answer))

    return answer


# ==========================================
# 7. CHAT INTERFACE
# ==========================================

if __name__ == "__main__":

    print("\n======================================")
    print(" UNIVERSITY AI AGENT + GOOGLE CALENDAR")
    print("======================================")
    print("Tools: calculator, search_memory, get_date_time,")
    print("       search_university_knowledge,")
    print("       check_schedule, create_calendar_event")
    print("\nTry: What is my schedule today?")
    print("     Create an event called Study group tomorrow at 3pm")
    print("\nType 'exit' to stop the agent.")

    # Log in at startup so the browser prompt doesn't appear mid-chat
    try:
        get_calendar_service()
    except Exception as e:
        print(f"[GOOGLE] Not connected yet: {e}")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("\nAgent stopped.")
            break

        if not question:
            continue

        print("\nAgent:", run_agent(question))

    conn.close()
