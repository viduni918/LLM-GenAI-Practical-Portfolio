# **LLM Practical Portfolio – PUSL3205 Large Language Models and Generative AI**

## **1. Student Details**
- **Name:** Y.G. Viduni Nethkni
- **Student Number:** 10965284 ( NSBM ID-34723)
- **Module:** PUSL3205 – Large Language Models and Generative AI
- **Assessment:** P1 – Practical Portfolio
- **GitHub Repository:** https://github.com/viduni918/LLM-GenAI-Practical-Portfolio

## **2. Portfolio Overview**
This repository documents my **individual practical work** from the module laboratory sessions. Each lab folder has its own `README.md` with the **objective, implementation, results, observations and learning outcomes**. The evidence (screenshots, notebooks, code) is stored in the same folder.

## **3. Laboratory Summary**

| **Lab** | **Topic** | **Main Tools** | **Folder** |
|---|---|---|---|
| 1 | Sentiment analysis using traditional machine learning | Pandas, NLTK, Scikit-learn, TF-IDF/BOW | `Lab-01-Machine-Learning/` |
| 2 | Using LLMs for everyday student challenges (group activity) | LLM chat tools | `Lab-02-LLM-Everyday-Life/` |
| 3 | Developing a tiny Transformer language model | PyTorch, TinyStories dataset | `Lab-03-Tiny-Transformer/` |
| 4 | Fine-tuning an LLM using LoRA/QLoRA | Transformers, PEFT, TRL, Qwen2.5-0.5B-Instruct | `Lab-04-Fine-Tune/` |
| 5 | Retrieval-Augmented Generation (RAG) pipeline | LangChain, ChromaDB, Ollama, Streamlit | `Lab-05-RAG-Pipeline/` |
| 6 | Tool-using AI agents (Parts A–D) | LangChain, Ollama, SQLite, Google Calendar API | `Lab-05-AI-Agents/` |

> **Note:** The AI agents lab folder is named `Lab-05-AI-Agents` to follow the structure suggested in the assessment brief. It documents **Lab Sheet 6**.

## **4. Key Results**
- **Lab 1:** [Best model and accuracy/F1 score]
- **Lab 2:** [Product concept developed by your group]
- **Lab 3:** [Final loss/perplexity and a short note on generated text]
- **Lab 4:** Trained **0.88%** of the parameters with LoRA. Training loss fell from **0.789 to 0.088**. The fine-tuned model learned the **shop's answer style** but **not the correct facts**.
- **Lab 5:** Indexed multiple lecture PDFs and answered questions with **document names and page numbers** through a Streamlit interface.
- **Lab 6:** Built local agents that **select tools**, store memory in **SQLite**, search the **university knowledge base**, and read **Google Calendar** events.

## **5. Repository Structure**

```text
LLM-Practical-Portfolio/
│
├── README.md
├── Lab-01-Machine-Learning/
├── Lab-02-LLM-Everyday-Life/
├── Lab-03-Tiny-Transformer/
├── Lab-04-Fine-Tune/
├── Lab-05-RAG-Pipeline/
├── Lab-05-AI-Agents/
└── Final-Reflection.md
```

## **6. How to Use This Repository**
1. Open the `README.md` inside each lab folder.
2. Check the `screenshots/` or `results/` folder for evidence.
3. Open the `notebook/` or `notebooks/` folder for Jupyter notebooks (Labs 1, 3, 4).
4. Labs 5 and 6 contain Python source files and need **Ollama** with `llama3.2:3b` and `qwen3-embedding:0.6b`.
5. Lab 6 (RAG agent) uses the knowledge base built in **Lab 5**, so set up Lab 5 first.

## **7. Security Note**
Credential files are **not uploaded** to this repository, including `credentials.json`, `client_secret*.json` and `token.json`. Local memory data such as `agent_memory.db` is also excluded. They are listed in `.gitignore`.

## **8. Generative AI Declaration**
Generative AI was used in an **assistive role**, as allowed for this assessment:
- **A2 – Planning and structuring** the documentation.
- **A4 – Research assistance.**
- **A5 – Language refinement** of the documentation.
- **A8 – Technical guidance and debugging support.**

I reviewed the outputs and checked that the documentation matches my own implementation and results. The signed Generative AI Declaration form is submitted with this portfolio.
