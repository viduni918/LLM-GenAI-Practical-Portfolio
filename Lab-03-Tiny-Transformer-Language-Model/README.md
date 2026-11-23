# **Lab 03 – Developing a Tiny Transformer Language Model**

## **1. Laboratory Session**
- **Environment:** Google Colab (CPU runtime)
- **Dataset:** [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) 
- **Tools:** Python, PyTorch, Hugging Face Datasets, Pandas, Matplotlib, Gradio

#### Screenshot Evidence
Screenshots and short explanations are provided in
[the screenshot evidence document](lab3_screenshots_explanations.docx).

## **2. Objective**
To **build, train, evaluate and save a character-level Transformer language model from scratch** on the TinyStories dataset, and to test how **layers, attention heads and training length** affect performance.

## **3. Tasks and Implementation**
- **Explored the dataset:** **1,000** stories, average **941.6 characters (183.8 words)**, with a length histogram.
- **Preprocessed the text:** **900/100** train/validation split and a **character-level tokenizer** (`stoi`/`itos`) with **75** characters.
- **Prepared the training data:** random **64-character** sequences in batches of **32**, with the **target shifted by one character** for next-character prediction.
- **Built the Transformer:**
  - **Token and positional embeddings**
  - **2 encoder layers** with **masked multi-head self-attention (2 heads)** and a **feed-forward network (128 units, GELU)**
  - **Residual connections**, **layer normalization** and a **causal mask**
  - A **linear output head**
- **Trained** for **15 epochs × 100 steps** with **AdamW** (learning rate **0.001**) and **cross-entropy loss**. The model has **80,715** parameters.
- **Evaluated** with **validation loss** and **perplexity** (`e^loss`).
- **Generated stories** character by character, and compared temperatures **0.5, 1.0 and 1.5**.
- **Experimented** with **5 model settings** (layers, heads, epochs).
- **Saved and reloaded** the model as `tiny_transformer.pt`.
- **Built a Gradio chat window** with temperature and top-k sliders.

## **4. Results and Evidence**

| **Item** | **Result** |
|---|---|
| Training loss | **2.893 → 1.567** |
| Validation loss | **2.526 → 1.546** |
| Final validation loss | **1.5744** |
| Validation perplexity | **4.83** (random guess = **75**) |
| Training time | **89.2 s** on CPU |

### **Generated Text**
| **Temperature** | **Generated text (shortened)** |
|---|---|
| 0.5 | *"Once upon a time, there was and your and lear but to his see and the spent..."* |
| 1.0 | *"Once upon a time, be the blots winked is shis was toocth com it was peck..."* |
| 1.5 | *"Once upon a time! Lilk is, donju fixKd!" Batcione ast?"As, Grend. Maxted..."* |

### **Experiment Results**
| **Experiment** | **Parameters** | **Epochs** | **Time** | **Val. loss** | **Perplexity** |
|---|---|---|---|---|---|
| Baseline (2 layers, 2 heads) | 80,715 | 10 | 65.1 s | 1.722 | 5.60 |
| 1 layer, 2 heads | 47,243 | 10 | 35.7 s | 1.879 | 6.54 |
| 4 layers, 2 heads | 147,659 | 10 | 120.3 s | 1.629 | 5.10 |
| 2 layers, 4 heads | 80,715 | 10 | 73.5 s | 1.793 | 6.01 |
| **2 layers, 2 heads, 25 epochs** | 80,715 | **25** | 169.8 s | **1.472** | **4.36** |


## **5. Observations**
- Training and validation loss **decreased steadily and stayed close together**, so the model **did not overfit**.
- A perplexity of **4.83** compared with **75** for random guessing means the model narrows each next character down to about **5 choices**.
- The generated text **looks like a children's story**, with names, punctuation and dialogue, but it has **many misspelled words and no clear meaning**.
- **Low temperature (0.5)** gave repetitive text, and **high temperature (1.5)** gave random words and symbols.
- **Training longer gave the biggest improvement** (25 epochs: **1.472**). **More layers also helped** (4 layers: **1.629**), but doubled the training time.
- **4 heads performed slightly worse than 2**, because each head had only **16 dimensions**. The difference is small and may be random variation.

**Mechanisms used to improve performance:**
- **Positional embeddings** give the model information about character order.
- **Multi-head self-attention** and the **causal mask** let each character use only earlier characters.
- **Residual connections** and **layer normalization** keep training stable.
- **GELU** and **AdamW** support smoother and more efficient training.
- **Temperature and top-k sampling** control how creative the output is.

**Challenges:**
- The Gradio chat **does not follow instructions** and only **continues text**.
- **CPU training** made the experiments slow.
- Validation loss on **random batches** makes small differences between experiments unreliable.

## **6. Learning Outcomes**
- **Character-level tokenization** and preparing data for **next-token prediction**.
- Building a **Transformer** in PyTorch with **self-attention, a causal mask, residual connections and layer normalization**.
- Training and evaluating a language model using **loss and perplexity**.
- **Autoregressive generation** and the effect of **temperature and top-k sampling**.
- How **depth, attention heads and training length** affect performance.
- **Saving and reloading** a model and building a **Gradio** interface.
- Why real LLMs need **more data, more parameters, subword tokenizers and instruction fine-tuning**.

## **Files**
- **`notebook/lab3_notebook.ipynb`** – Implementation and outputs.
- **`model/tiny_transformer.pt`** – Saved model.
- **`screenshots/`** – Evidence screenshots.
