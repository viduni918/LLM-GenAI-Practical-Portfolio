# **LLM Practical Portfolio – PUSL3205 Large Language Models and Generative AI**

## **1. Student Details**
- **Name:** Y.G. Viduni Nethkini
- **Student Number:** 10965284 (NSBM ID: 34723)
- **Module:** PUSL3205 – Large Language Models and Generative AI
- **Assessment:** Practical Portfolio
- **GitHub Repository:** [LLM-GenAI-Practical-Portfolio](https://github.com/viduni918/LLM-GenAI-Practical-Portfolio)

## **2. Portfolio Overview**
This repository documents my individual practical work from the module laboratory sessions, including my contribution to the group activity.

Each lab folder contains a `README.md` describing the objective, implementation, results, observations and learning outcomes. Supporting notebooks, source code and screenshot documents are included where applicable.

## **3. Laboratory Summary**

Click a folder name to open it.

| **Lab** | **Topic** | **Main Tools** | **Folder** |
|---|---|---|---|
| 1 | Sentiment analysis using traditional machine learning | Python, Pandas, Scikit-learn, Bag of Words, Logistic Regression, Linear SVM | [Lab-01-Sentiment-Analysis-Using-Traditional-ML](Lab-01-Sentiment-Analysis-Using-Traditional-ML/) |
| 2 | Using LLMs for everyday student challenges (group activity) | LLM chat tools | [Lab-02-AI-in-Everyday-Challenges](Lab-02-AI-in-Everyday-Challenges/) |
| 3 | Developing a tiny Transformer language model | Python, PyTorch, Hugging Face Datasets, Gradio | [Lab-03-Tiny-Transformer-Language-Model](Lab-03-Tiny-Transformer-Language-Model/) |
| 4 | Fine-tuning an LLM using LoRA | Transformers, PEFT, TRL, Qwen2.5-0.5B-Instruct, SacreBLEU | [Lab-04-Fine-Tuning](Lab-04-Fine-Tuning/) |
| 5 | Retrieval-Augmented Generation (RAG) pipeline | LangChain, ChromaDB, Ollama, Streamlit, PyMuPDF | [Lab-05-RAG-Pipeline](Lab-05-RAG-Pipeline/) |
| 6 | Tool-using AI agents (Parts A–D) | LangChain, Ollama, SQLite, PyAutoGUI, PyGetWindow, Google Calendar API | [Lab-06-AI-Agents](Lab-06-AI-Agents/) |

## **4. Key Results**
- **Lab 1:** Used 3,000 labelled reviews with an 80/20 train–test split. Logistic Regression achieved 82.8% test accuracy using Bag of Words, while Linear SVM achieved similar performance (about 82–83%). The model correctly classified 6 of 7 new sentences but misclassified a sarcastic example, highlighting limitations in capturing context.
- **Lab 2:** For the "Forgetful Student" challenge, our group designed PackWise, an app that builds a daily packing checklist from the student's timetable and habits and reminds them about missing items when they leave home. I contributed to the analysis, solution ideas, flow diagram and presentation.
- **Lab 3:** Built a tiny Transformer with 80,715 parameters and trained it on TinyStories for 15 epochs. The final validation loss was 1.5744 and perplexity was 4.83, compared with a uniform random-guess baseline of 75. The generated text showed story-like structures but contained misspelled words.
- **Lab 4:** Trained approximately 0.88% of the parameters with LoRA. Training loss fell from 0.789 to 0.088. The fine-tuned model adopted the shop-assistant answer style but answered none of the six reworded factual test questions correctly.
- **Lab 5:** Indexed multiple lecture PDFs and answered questions with document names and page numbers through a Streamlit interface.
- **Lab 6:** Built local agents that select tools, store and retrieve information using SQLite, search the university knowledge base and read Google Calendar events.

## **5. How to Use This Repository**
1. Open the `README.md` inside each lab folder for the objective, implementation, results and observations.
2. Open the `lab*_screenshots_explanations.docx` files, where provided, for screenshot evidence and short explanations.
3. Open `lab1_notebook.ipynb`, `lab3_notebook.ipynb` and `lab4_notebook.ipynb` in their respective lab folders for the Jupyter notebook implementations.
4. Labs 5 and 6 contain Python source files in `rag_src/` and `agent_src/`. These applications use Ollama with `llama3.2:3b` and `qwen3-embedding:0.6b`.
5. Refer to each lab's setup instructions. Lab 5 dependencies are recorded in `Lab-05-RAG-Pipeline/requirements.txt`.
6. The Lab 6 RAG agent uses the knowledge base built in Lab 5, so set up the Lab 5 knowledge base first.
7. Read [Final-Reflection.md](Final-Reflection.md) for a summary of the practical knowledge, skills and lessons gained throughout the module.

## **6. Security Note**
Authentication files such as `credentials.json`, `client_secret*.json` and `token.json` should not be uploaded to this repository. Local memory data such as `agent_memory.db` should also remain private.

These files should be excluded using `.gitignore`. Users running the calendar integration must configure their own Google OAuth credentials.

## **7. Overall Summary**
This portfolio brings together my practical learning in traditional NLP, Transformer language models, fine-tuning, RAG and AI agents. It shows my progress from sentiment classification to building applications that answer questions from documents, retrieve stored information and use external tools.

The notebooks, source code, screenshot documents and observations record both the working results and the limitations encountered during implementation. Overall, these activities strengthened my understanding of how to build, test and critically evaluate LLM-based applications.
