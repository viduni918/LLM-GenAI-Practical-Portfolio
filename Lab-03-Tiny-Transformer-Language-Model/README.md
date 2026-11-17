# **Lab 03 – Developing a Tiny Transformer Language Model**

## **1. Laboratory Session**
- Lab: 03 – Developing a Tiny Transformer Language Model
- Environment: Google Colab (CPU runtime)
- Dataset: TinyStories on Hugging Face – first 1,000 stories
- Dataset link: https://huggingface.co/datasets/roneneldan/TinyStories
- Tools and Libraries: Python, PyTorch, Hugging Face Datasets, Pandas, Matplotlib, Gradio

## **2. Objective**
To build, train, evaluate and save a Transformer language model from scratch. A small character-level Transformer was trained on the TinyStories dataset to predict the next character, evaluated using loss and perplexity, used to generate new stories, and tested with different model settings to understand how layers, attention heads and training length affect performance.

## **3. Tasks and Implementation**

### **Task 1 – Load and Explore the Dataset**
- Loaded the first 1,000 stories from TinyStories using `load_dataset()`.
- Displayed sample stories and calculated length statistics: average 941.6 characters (183.8 words), shortest 274 characters and longest 4,123 characters.
- Plotted a histogram of story lengths.

### **Task 2 – Preprocess the Text**
- Split the data into 900 training and 100 validation stories (90/10).
- Built a character-level tokenizer, where each unique character is mapped to an integer ID using `stoi` and `itos` dictionaries.
- Vocabulary size: 75 characters.
- Example: `"Once upon a time"` → `[31, 56, 45, 47, 1, 63, ...]` → decoded back to `"Once upon a time"`.

### **Task 3 – Prepare Training Data**
- Created a `get_batch()` function that takes random 64-character sequences (`block_size = 64`) in batches of 32.
- The target is the input shifted by one character, so the model learns next-character prediction.
  - Input: `'little girl thanked him and to'`
  - Target: `'ittle girl thanked him and too'`

### **Task 4 – Build the Transformer Architecture**
- Token embeddings (`nn.Embedding(75, 64)`) and positional embeddings (`nn.Embedding(64, 64)`).
- 2 Transformer encoder layers (`nn.TransformerEncoder`), each with masked multi-head self-attention (2 heads), a feed-forward network (128 units, GELU), residual connections and layer normalization.
- A causal mask (`torch.triu`) so each position cannot see future characters.
- A linear language-modelling head that outputs scores for all 75 characters.

### **Task 5 – Initialize the Model**
| Setting | Value |
|---|---|
| Embedding size | 64 |
| Layers / Heads | 2 / 2 |
| Feed-forward size | 128 |
| Dropout | 0.0 |
| Context length | 64 |
| Optimizer | AdamW (learning rate 0.001) |
| Loss function | Cross-entropy |
| Total parameters | 80,715 |

### **Task 6 – Train the Model**
- Trained for 15 epochs × 100 steps using a loop of forward pass, cross-entropy loss, backpropagation (`loss.backward()`) and parameter update (`optimizer.step()`).
- Training time: 89.2 seconds on CPU.

### **Task 7 – Monitor Training**
- Recorded the training and validation loss after every epoch and plotted the learning curve.

### **Task 8 – Evaluate the Model**
- Calculated the final validation loss and perplexity (`perplexity = e^loss`) over 50 random batches.

### **Task 9 – Generate Stories**
- Created a `generate()` function that predicts one character at a time (autoregressive generation), using softmax and sampling.
- Tested three prompts and compared temperature values of 0.5, 1.0 and 1.5.

### **Task 10 – Experiment with Model Settings**
- Trained five models with different numbers of layers, attention heads and epochs, using the same random seed for a fair comparison.

### **Task 11 – Save the Trained Model**
- Saved the model weights, vocabulary and configuration to `tiny_transformer.pt` using `torch.save()`.
- Reloaded the file into a new model and generated text to confirm it works.

### **Optional – Gradio Chat Window**
- Built a chat interface with `gr.ChatInterface`, with sliders for temperature and top-k sampling.
- Generated text is cut at the last full stop to make the output cleaner.

## **4. Results and Evidence**

### **Training Progress**
| Epoch | Training loss | Validation loss |
|---|---|---|
| 1 | 2.893 | 2.526 |
| 5 | 2.058 | 2.027 |
| 10 | 1.727 | 1.694 |
| 15 | 1.567 | 1.546 |

![Training log](./screenshots/lab03-training-log.png)

![Loss curve](./screenshots/lab03-loss-curve.png)

*Figure 1: Training and validation loss across 15 epochs.*

### **Model Evaluation**
| Metric | Value |
|---|---|
| Final training loss | 1.5626 |
| Final validation loss | 1.5744 |
| Validation perplexity | 4.83 |
| Random-guess perplexity (vocabulary size) | 75 |

![Evaluation](./screenshots/lab03-evaluation.png)

### **Generated Stories (temperature 0.8)**
| Prompt | Generated text (shortened) |
|---|---|
| Once upon a time | *"Once upon a time was a like a little be lof. She was prined and her to thight..."* |
| The little dog | *"The little dog up and her for the sunnowe was and Timmy and flow the with them..."* |
| One day, Lily | *"One day, Lily. Say and runnimad any somethe that dold and dreathink. He said..."* |

### **Effect of Temperature**
| Temperature | Generated text (shortened) |
|---|---|
| 0.5 | *"Once upon a time, there was and your and lear but to his see and the spent..."* |
| 1.0 | *"Once upon a time, be the blots winked is shis was toocth com it was peck..."* |
| 1.5 | *"Once upon a time! Lilk is, donju fixKd!" Batcione ast?"As, Grend. Maxted..."* |

![Generated stories](./screenshots/lab03-generated-stories.png)

### **Experiment Results**
| Experiment | Parameters | Epochs | Training time | Val. loss | Perplexity |
|---|---|---|---|---|---|
| Baseline (2 layers, 2 heads) | 80,715 | 10 | 65.1 s | 1.722 | 5.60 |
| 1 layer, 2 heads | 47,243 | 10 | 35.7 s | 1.879 | 6.54 |
| 4 layers, 2 heads | 147,659 | 10 | 120.3 s | 1.629 | 5.10 |
| 2 layers, 4 heads | 80,715 | 10 | 73.5 s | 1.793 | 6.01 |
| 2 layers, 2 heads, 25 epochs | 80,715 | 25 | 169.8 s | 1.472 | 4.36 |

![Experiment comparison](./screenshots/lab03-experiments.png)

*Figure 2: Validation loss for each experiment.*

### **Saved Model and Chat Window**
![Model saved and reloaded](./screenshots/lab03-save-reload.png)

![Gradio chat window](./screenshots/lab03-gradio-chat.png)

*Figure 3: Gradio chat window continuing a story opening.*

## **5. Observations**

### **Results**
- Both training and validation loss decreased steadily, from 2.893 to 1.567 and from 2.526 to 1.546. The two curves stayed close together, so the model did not overfit.
- The validation perplexity of 4.83 is far lower than the random-guess perplexity of 75. On average, the model narrows the next character down to about 5 choices instead of 75, which shows it learned real patterns.
- The generated text looks like a children's story. It uses real words ("little", "Timmy", "Tom", "happy"), capital letters, punctuation and dialogue quotes, but it contains many misspelled or invented words ("thight", "sunnowe") and has no clear meaning.
- Temperature changed the output clearly. At 0.5, the text was safe but repetitive ("and the the wanted to the..."). At 1.5, it became random, with strange words and symbols ("fixKd", "Batcione").

### **Experiments**
- Training longer gave the biggest improvement. 25 epochs reached the lowest validation loss (1.472) without increasing model size.
- More layers helped. 4 layers (1.629) beat 2 layers (1.722) and 1 layer (1.879), but nearly doubled the training time and parameters.
- More attention heads did not help here. 4 heads (1.793) performed slightly worse than 2 heads (1.722) with the same number of parameters. With an embedding size of only 64, each of the 4 heads has just 16 dimensions, which may be too small to learn useful patterns. The difference is small, so it may also be due to random variation.

### **Challenges**
- The chat window does not follow instructions. Typing "Generate a story about friendship" produced random text, because the model was only trained to continue stories, not to answer requests.
- Training ran on CPU, which made the experiments slow (over 7 minutes in total).
- Validation loss is measured on random batches, so small differences between experiments may not be reliable.

### **Mechanisms Used to Improve Performance**
- Positional embeddings give the model information about character order.
- Multi-head self-attention lets each character use information from earlier characters.
- The causal mask prevents the model from seeing future characters during training.
- Residual connections help gradients flow through layers and reduce vanishing gradients.
- Layer normalization keeps training stable.
- GELU activation is a smooth activation, also used in BERT and GPT.
- The AdamW optimizer adapts the learning rate for each parameter.
- Temperature and top-k sampling control the balance between safe and creative output during generation.

## **6. Learning Outcomes**
Through this practical, I gained hands-on experience in:
- Character-level tokenization and preparing input and target sequences for next-token prediction.
- Building a Transformer language model in PyTorch with embeddings, masked multi-head self-attention, feed-forward layers, residual connections and layer normalization.
- Running a training loop (forward pass, loss, backpropagation, parameter update) and monitoring training and validation loss.
- Evaluating a language model using loss and perplexity.
- Autoregressive text generation and the effect of temperature and top-k sampling.
- Understanding how model depth, attention heads and training length affect performance.
- Saving and reloading a trained model and building a Gradio interface.
- Understanding why real LLMs need far more parameters, data, subword tokenizers and instruction fine-tuning to produce meaningful and helpful responses.

## **Files**
- `notebook/lab3_notebook.ipynb` – Complete implementation and outputs.
- `model/tiny_transformer.pt` – Saved model (weights, vocabulary and configuration).
- `screenshots/` – Evidence of training, evaluation, generation and the chat window.
