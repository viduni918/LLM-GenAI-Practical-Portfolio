# **Lab 06 – Building a Tool-Using AI Agent with Ollama**

## **1. Laboratory Session**
- **Language Model:** `llama3.2:3b` through Ollama
- **Embedding Model:** `qwen3-embedding:0.6b`
- **Scope:** Parts **A–D** (calculator and multiple tools, memory, RAG agent, Google Calendar)
- **Tools:** LangChain, LangChain-Ollama, ChromaDB, SQLite, PyAutoGUI, PyGetWindow, Google Calendar API

#### Screenshot Evidence
Screenshots and short explanations are provided in
[the screenshot evidence document](lab6_screenshots_explanations.docx).

## **2. Objective**
To build a **local tool-using AI agent** that selects and runs tools, stores and retrieves memory using **SQLite**, retrieves university knowledge using **RAG**, and reads **Google Calendar** schedules.

## **3. Tasks and Implementation**

### **Part A – Calculator Agent and Multiple Tools**
- **Checked** that `llama3.2:3b` was available using `ollama list`.
- **Built a calculator agent** that opens Windows Calculator and enters the expression.
- **Added tools** for date/time, Notepad, file search, file creation, and system information.
- **Tested** the tools with natural-language requests.

### **Part B – Agent Memory**
- **Connected** the agent to an **SQLite database** (`agent_memory.db`).
- **Stored** user information such as the user's name.
- **Retrieved** stored information using a `search_memory` tool.

### **Part C – RAG-Powered Agent**
- **Added** a `search_university_knowledge` tool using the Lab 5 knowledge base.
- **Tested** it with a question about embeddings.

### **Part D – Google Calendar**
- **Created** a Google Cloud **Desktop OAuth client**.
- **Connected** the agent to Google Calendar.
- **Added** a `check_schedule` tool for reading events.
- **Added** a tool for creating events. *(Include this only after testing it and capturing evidence.)*

## **4. Results and Evidence**

| **Part** | **Test** | **Result** |
|---|---|---|
| A | Calculator | `562 / 2` returned **281**; `19 * 20` returned **380**, shown in Windows Calculator |
| A | Date and time | Returned **Sunday, 22 November 2026** and the current time |
| A | Notepad | Opened Notepad with the text **“Hello Viduni”** |
| A | File creation | Created **`test.txt`** in `C:\Users\USER\rag_env` |
| A | System information | Returned Windows 11, **10 physical / 16 logical CPU cores**, and **15.71 GB RAM** |
| B | Memory storage | Saved the user's name as **Viduni** |
| B | Memory retrieval | `search_memory` retrieved **Viduni** and the stored education detail |
| C | RAG tool | `search_university_knowledge` returned an explanation of **embeddings** |
| D | OAuth client | Desktop client **“university AI agent”** was created |
| D | Schedule check | Today's and tomorrow's Google Calendar events were retrieved |

### **Example Tool Calls**

| **User Request** | **Tool Selected** | **Result** |
|---|---|---|
| calculate 562 / 2 | `open_calculator` | Calculator opened; result **281** |
| What is the date today? | `get_date_time` | Current date and time returned |
| Open Notepad and write Hello Viduni | `open_notepad` | Notepad opened with the text |
| Show my computer specifications | `get_system_information` | System details returned |
| What is my name? | `search_memory` | Stored name retrieved |
| what are embeddings? | `search_university_knowledge` | Embedding explanation returned |
| what is my schedule today? | `check_schedule` | Calendar event retrieved |

## **5. Observations**
- The agent **selected different tools** depending on the request, and passed the required **tool arguments**.
- **Tool logs** (`[TOOL SELECTED]`, `[TOOL ARGUMENTS]`, `[TOOL RESULT]`) made the agent's actions easy to follow.
- **SQLite memory** allowed the agent to retrieve saved user information.
- The **RAG tool** returned relevant lecture content, but source filenames and page numbers were **not visible** in the screenshot.
- The **Google Calendar tool** retrieved real events from the user's calendar.
- The tests show **individual working examples**, not a full accuracy evaluation.

**Challenges:**
- The agent depends on **screen position and timing** to control Calculator, so it may fail if the window layout changes.
- The system-information output showed **high RAM usage (90.9%)**, which may slow local model responses.
- The Calendar and terminal screenshots showed **different displayed times**, so **timezone handling** should be checked.
- The OAuth setup requires **careful protection of credential files**.

**Improvements:**
- Capture **file-search** and **calendar event-creation** tests.
- Add a **restart-and-recall test** for SQLite memory.
- Show **source names and page numbers** for RAG answers.
- Add **confirmation before creating calendar events**.
- Keep `credentials.json`, `client_secret*.json`, and `token.json` out of GitHub using `.gitignore`.

## **6. Learning Outcomes**
- Understood how an **LLM agent selects tools** and uses their results.
- Built **LangChain tools** for desktop actions, files, date/time, and system information.
- Applied **SQLite** to give an agent persistent memory.
- Connected an agent to a **RAG knowledge base**.
- Configured **Google OAuth** and used the **Google Calendar API**.
- Recognised the **security, reliability, and privacy** issues in agents that access local files and personal accounts.

## **Files**
- **[agent_src/calculator_agent.py](agent_src/calculator_agent.py)** – Agent that performs calculations using Windows Calculator.
- **[agent_src/memory_rag_agent.py](agent_src/memory_rag_agent.py)** – Agent that stores and recalls information in SQLite and answers course questions.
- **[agent_src/multiple_tools_agent.py](agent_src/multiple_tools_agent.py)** – Agent that chooses between several tools for each request.
- **[agent_src/calendar_agent.py](agent_src/calendar_agent.py)** – Agent that reads upcoming events from Google Calendar.
- **[agent_src/requirements.txt](agent_src/requirements.txt)** – Python dependencies.
- **[lab6_screenshots_explanations.docx](lab6_screenshots_explanations.docx)** – Practical evidence screenshots with explanations.


