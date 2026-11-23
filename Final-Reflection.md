# **Final Reflection – Large Language Models and Generative AI**

## **1. Practical Knowledge Gained**
Throughout this module, I developed my understanding of how language-based AI systems are built, tested and applied. The practical activities progressed from traditional sentiment classification to Transformer models, fine-tuning, document based question answering and tool using agents.

In the sentiment-analysis lab, I learned how to clean text, create Bag of Words features, train classifiers and evaluate their predictions. Testing a sarcastic sentence showed me that good overall accuracy does not mean a model understands every example.

Building a tiny Transformer helped me connect tokenisation, embeddings, attention and next-token prediction with an actual implementation. Comparing generated text and loss values showed me why numerical results and output quality should be examined together.

The fine-tuning lab taught me how to apply LoRA and compare a base model with an adapted model. Although training loss decreased, the model still produced incorrect facts. This was an important lesson that learning an answer style is not the same as learning accurate information.

Through RAG and AI agents, I learned how to connect language models to documents, stored information and external tools. I also gained a clearer understanding of the differences between fine tuning, retrieval and tool use.

## **2. Practical Skills Developed**
During the laboratory activities, I gained experience in:
- Preparing text datasets and evaluating machine-learning models.
- Building, training, saving and reloading a small Transformer.
- Applying LoRA and testing models with unseen questions.
- Running local models through Ollama.
- Building a PDF question-answering application using LangChain, ChromaDB and Streamlit.
- Creating tools for desktop actions and information retrieval.
- Storing and retrieving user information using SQLite.
- Configuring Google OAuth and retrieving Google Calendar events.
- Organising code, screenshots and explanations in a GitHub portfolio.

## **3. Challenges and Lessons Learned**
I encountered issues involving training precision, CPU training time, document ingestion, library warnings and calendar timezones. These helped me become more careful when reading terminal output and checking whether a problem came from configuration, execution or the generated answer.

My most important lesson was that a working application is not automatically a reliable application. Lower training loss, higher BLEU scores and displayed source references must still be supported by careful testing and manual checks.

I also learned to document limitations honestly rather than presenting only successful outputs.

## **4. Responsible AI Awareness**
The practical work increased my awareness of hallucination, privacy and security. Incorrect model answers showed the importance of verification, while memory and calendar integration highlighted the need to protect personal data and authentication files.

I recognised the importance of user confirmation before an agent performs actions that change files or calendar information.

## **5. Future Development**
I would improve these projects by using larger test sets, manually checked reference answers and more varied fine-tuning examples. I would also test memory after restarting, verify calendar timezone handling and improve the consistency of source references in RAG answers.

## **6. Overall Reflection**
This module strengthened both my technical skills and my ability to evaluate AI systems critically. I now have a clearer understanding of how data preparation, model training, retrieval, tools and evaluation work together.

The experience provided a practical foundation for developing more reliable and responsible LLM-based applications in future projects.
