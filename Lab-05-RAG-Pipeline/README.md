# **Lab 05 – Building a University AI Assistant using RAG**

## **1. Laboratory Session**
- **Language Model:** `llama3.2:3b` through Ollama.
- **Embedding Model:** `qwen3-embedding:0.6b`.
- **Tools:** LangChain, ChromaDB, Ollama and Streamlit

#### Screenshot Evidence
Screenshots and short explanations are provided in
[the screenshot evidence document](lab5_screenshots_explanations.docx).

## **2. Objective**
To build a university question-answering assistant using **Retrieval-Augmented Generation (RAG)**, support **multiple PDF documents**, and display answers with **supporting document references**.

## **3. Tasks and Implementation**
- **Checked the Python environment** and installed libraries.
- **Verified ChromaDB** and saved dependencies in `requirements.txt`.
- **Checked the local models:** `llama3.2:3b` and `qwen3-embedding:0.6b`.
- **Used `ingest.py`** to index additional PDF documents into chunks.
- **Tested the RAG pipeline** through terminal questions and answers.
- **Built a Streamlit chat interface** with PDF-upload and processing controls.
- **Displayed stored documents** in the sidebar.
- **Displayed retrieved sources** with document names and page numbers.

## **4. Results and Evidence**

| **Item** | **Result** |
|---|---|
| ChromaDB installation | Successfully imported; version **1.5.9** |
| Local models | `llama3.2:3b` and `qwen3-embedding:0.6b` available |
| Additional PDFs indexed | **Two documents** |
| `AIML-Lecture-2.pdf` | **88 chunks** |
| `AIMLLecture-1.pdf` | **70 chunks** |
| Stored documents | **Seven PDFs** displayed in the application |
| Source display | Document names and page numbers shown |

### **Example Answers**

| **Question** | **Generated Answer Summary** | **Observation** |
|---|---|---|
| What is LLM? | Identified LLM as Large Language Model and described text input and generation. | Included source references, but also unnecessary uncertainty. |
| What are embeddings? | Described embeddings as dense vectors representing semantic meaning. | Displayed references from Week 1 and Week 5 PDFs. |

These examples demonstrate question answering, but are **not a formal accuracy evaluation**.

## **5. Observations**
- The application displayed **multiple stored PDFs** and retrieved references from different documents.
- **Document names and page numbers** made the generated answers easier to check.
- The terminal answer to **“What is LLM?”** was unnecessarily long and uncertain.
- The browser interface displayed the **question, answer, and retrieved sources** together.
- Displaying sources does **not automatically guarantee** that every statement in an answer is supported.

### **Challenges**
- An initial ingestion run reported **“No new PDFs found”**; a later run successfully indexed two additional documents.
- A **`langchain-community` deprecation warning** appeared, although ingestion continued successfully.

### **Improvements**
- Test more questions against **manually checked reference answers**.
- Check whether each answer is **supported by its cited document pages**.
- Test **out-of-scope questions** and **duplicate uploads**.
- Improve answer conciseness and handling of **missing information**.
- Measure **response time** and **retrieval quality**.

## **6. Learning Outcomes**
- Set up a **Python environment** for a document-based AI assistant.
- Worked with **local language and embedding models** through Ollama.
- Ran **PDF ingestion** and inspected document chunk counts.
- Tested question answering through **terminal and browser interfaces**.
- Inspected **retrieved document names and page references**.
- Recognised the need to evaluate **answer reliability**, rather than assuming that a displayed source guarantees correctness.

## **Files**
- **[rag_src/app.py](rag_src/app.py)** – Streamlit application.
- **[rag_src/ingest.py](rag_src/ingest.py)** – PDF ingestion script.
- **[rag_src/rag_pipeline.py](rag_src/rag_pipeline.py)** – RAG pipeline and terminal question answering.
- **[requirements.txt](requirements.txt)** – Python dependencies.
- **[lab5_screenshots_explanations.docx](lab5_screenshots_explanations.docx)** – Practical evidence screenshots with explanations.
