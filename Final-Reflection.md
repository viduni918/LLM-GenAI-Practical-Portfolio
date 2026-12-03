# **Final Reflection – Large Language Models and Generative AI**

**Name:** Y.G. Viduni Nethkini  **Student Number:** 10965284 (NSBM ID: 34723)  

## **1. Practical Knowledge and Skills Gained**

### 1.1 Machine Learning and Transformers (Labs 1 and 3)
- Built Bag of Words text classifiers reaching 82.8% accuracy, and saw that a sarcastic sentence could still fool them
- Built a tiny Transformer in PyTorch and understood how tokenisation, embeddings and self-attention predict the next word
- Evaluated models with accuracy, loss and perplexity (4.83, compared with 75 for random guessing)

### 1.2 AI for Problem Solving (Lab 2)
- Used an LLM with my team to turn a real student problem into the PackWise app concept, from idea to presentation

### 1.3 Fine-Tuning (Lab 4)
- Fine-tuned a model with LoRA using Hugging Face Transformers, PEFT and TRL, training less than 1% of its parameters
- Found that BLEU increased from 0.41 to 6.29, yet 0 of 6 factual answers were correct: fine-tuning changed the style, not the knowledge

### 1.4 RAG and AI Agents (Labs 5 and 6)
- Built a RAG chatbot with LangChain, ChromaDB, Ollama and Streamlit that answers from lecture PDFs and cites page numbers
- Built agents that choose the right tool for calculations, SQLite memory, course questions and Google Calendar

### 1.5 General Skills
- **Problem solving:** Traced errors to their source, whether setup, code or model output, and fixed issues such as training precision and time zones
- **Critical evaluation:** Compared automatic metrics with real outputs to find hidden weaknesses
- **Environment management:** Set up Python environments, dependencies and local LLMs with Ollama
- **Security:** Configured Google OAuth safely and kept credentials and personal data out of GitHub
- **Teamwork and communication:** Collaborated on a group design and presented our solution
- **Documentation:** Organised code, results and screenshots into a clear, structured GitHub portfolio

## **2. Responsible AI Awareness**
- **Accuracy:** My fine-tuned model gave fluent but wrong answers, so outputs must always be verified.
- **Privacy:** Memory and calendar tools store personal data that must be protected.
- **Security:** OAuth credentials and tokens must never be shared or uploaded.
- **Control:** Agents that act on a computer should ask the user before important actions.

## **3. Future Development**
- **Evaluation:** Use larger test sets, exact-word fact checks and human review
- **Models:** Fine-tune with more varied data and compare fine-tuning with RAG on the same questions
- **RAG:** Check automatically that each cited source truly supports the answer
- **Agents:** Handle time zones correctly, keep memory after restarts and confirm important actions

## **4. Overall Reflection**
This module changed how I see AI. I started by asking whether a model *works*, and finished by asking whether its answers are *correct, grounded and safe*. I can now build complete LLM applications, from training and fine-tuning to retrieval and tool use, and I have the critical mindset to test them properly. This gives me a strong foundation for developing reliable and responsible AI systems.
