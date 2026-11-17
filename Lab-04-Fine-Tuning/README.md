# **Lab 04 – Fine-Tuning an LLM using LoRA/QLoRA**

## **1. Laboratory Session** 
- **Base Model:** `Qwen2.5-0.5B-Instruct` (494,032,768 parameters)
- **Dataset:** Custom dataset of 37 question–answer pairs about a fictional computer shop, **TechZone Computers**
- **Tools and Libraries:** Python, PyTorch, Hugging Face Transformers, Datasets, PEFT, TRL, Accelerate, bitsandbytes, SacreBLEU, Pandas, Matplotlib

## **2. Objective**
To **fine-tune a small instruction-tuned language model on a custom domain dataset** using **parameter-efficient fine-tuning (LoRA)**, and to compare the **original model** with the **fine-tuned model** on the same questions, including questions that were **not in the training data**.

## **3. Tasks and Implementation**

### **Task 1 – Install the Libraries**
- Installed `transformers`, `datasets`, `peft`, `trl`, `accelerate`, `bitsandbytes` and `sacrebleu`.

### **Task 2 – Check the GPU**
- Checked GPU availability and memory using `torch.cuda`.
- **GPU detected:** **Tesla T4** with **14.56 GB** memory.
- **Why a GPU is useful:** fine-tuning is mostly **large matrix multiplications**. A GPU runs thousands of them **in parallel**, making training much faster than on a CPU, and its memory holds the model, gradients and optimizer states.

### **Task 3 – Choose the Model**
- Selected **Qwen2.5-0.5B-Instruct**, a small **instruction-tuned causal language model** that fits easily in T4 GPU memory and supports the Qwen **chat template**.

### **Task 4 – Create the Dataset**
- Created **37** question–answer pairs covering **opening hours, location, prices, warranties, repairs, payments, delivery, discounts, returns and custom PC builds**.
- Example:
  - **Q:** "How much is a wireless mouse?"
  - **A:** "A wireless mouse costs LKR 3,200."
- Created **8 test questions** that are **not in the training data**:
  - **6 reworded questions** with reference answers, to test whether the facts were learned
  - **1 out-of-domain question** ("Do you sell gaming chairs?"), to test for **hallucination**
  - **1 general-knowledge question** ("What is the capital of France?"), to test for **forgetting**
- An `assert` check confirmed that no test question appears in the training data.

### **Task 5 – Record the Original Model's Answers**
- Loaded the base model and recorded its answers **before LoRA was attached**, so the comparison is fair.
- Used **greedy decoding** (`do_sample=False`) so the answers are the same every run.

### **Task 6 – Format the Data with a Prompt Template**
- Converted each pair into the model's **chat format** using `apply_chat_template()`:

<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
What is TechZone Computers?<|im_end|>
<|im_start|>assistant
TechZone Computers is a computer shop that sells laptops, ...<|im_end|>

### **Task 7 – Configure LoRA**
| **Setting** | **Value** |
|---|---|
| Rank (r) | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| **Trainable parameters** | **4,399,104 (0.88%)** |
| Total parameters | 498,431,872 |

- A `USE_QLORA` option switches to **4-bit QLoRA** (NF4 quantization) when GPU memory is limited. Normal LoRA was used because the 0.5B model fits easily in memory.

### **Task 8 – Fine-Tune with SFTTrainer**
| **Setting** | **Value** |
|---|---|
| Epochs | 10 (50 steps) |
| Batch size | 4 × 2 gradient accumulation = **8** |
| Learning rate | 2e-4 |
| Max length | 512 tokens |
| Precision | FP32 (FP16/BF16 turned off) |

### **Task 9 – Save the LoRA Adapter**
- Saved the adapter and tokenizer to `techzone_lora/final_adapter/` using `save_pretrained()`.

### **Task 10 – Compare the Original and Fine-Tuned Models**
- Generated answers from the fine-tuned model for the same 8 questions and displayed them side by side.

### **Task 11 – Evaluate with BLEU and a Key-Fact Check**
- **BLEU:** compares the wording of the answers with the reference answers.
- **Key-fact check:** checks whether the answer contains the correct fact (for example "6,500" or "5%").

### **Task 12 – Reload the Adapter**
- Loaded a fresh base model, attached the saved adapter using `PeftModel.from_pretrained()`, and confirmed that it gives the same answers.

## **4. Results and Evidence**

### **Training Results**
| **Step** | **Training loss** |
|---|---|
| 5 | **0.789** |
| 20 | 0.320 |
| 35 | 0.135 |
| 50 | **0.088** |

- **Training time:** **1,671 seconds (about 28 minutes)** on CPU.

 
### **Evaluation Results**
| **Metric** | **Original Model** | **Fine-tuned Model** |
|---|---|---|
| BLEU score | **0.41** | **6.29** |
| Key facts correct (automatic check) | **0/6** | **1/6** |
| Key facts correct (manual check) | **0/6** | **0/6** |

The automatic check counted "up to **36 months**" as correct because it contains "6 months", so the manual result is **0/6**.

### **Original vs Fine-Tuned Answers**
| **Question** | **Correct answer** | **Original model** | **Fine-tuned model** |
|---|---|---|---|
| Can I buy a power adapter for my laptop here, and what does it cost? | LKR 6,500 | General advice about USB-C adapters, priced in dollars | "Yes. The Power Adapter 15A costs **LKR 4,200**." |
| Are you open on Sundays? | Closed | "As an AI language model, I don't have personal preferences..." | "Yes. Tech sales are available on Sundays from **10:00 AM to 5:00 PM**." |
| If I leave my laptop for repair, when can I pick it up? | 3 to 5 working days | Long list of general repair guidelines | "Your laptop is available for pickup **1 day** after the repair is done." |
| I am a university student. Can I get a cheaper price on a laptop? | 5% discount | "I don't have access to real-time pricing..." | "Yes. Laptops are sold with **10% off** when the total is LKR 50,000 or more." |
| How much would I pay for a 24-inch screen? | LKR 38,500 | Suggests checking Amazon or Walmart | "The 24-inch screen costs **LKR 385,000**." |
| Can I pay for an expensive laptop in installments? | 0%, 6 months | General explanation of installment plans | "Yes. TechZone offers installment plans **up to 36 months**." |
| Do you sell gaming chairs? | Not in dataset | "As an AI language model, I don't have the ability to sell products..." | "Yes. A gaming chair costs **LKR 35,000** and comes with a 12-month warranty." |
| What is the capital of France? | Paris | "The capital of France is Paris." | "**Paris.**" |

 
## **5. Observations**

### **Results**
- The **original model** knew nothing about TechZone. It gave **long, generic answers**, often starting with "As an AI language model", and used **US dollar prices and US shops**.
- After fine-tuning, the model **learned the shop's style and domain**. It gave **short, direct answers** in the same pattern as the training data ("Yes. ... costs LKR ..."), acting like a shop assistant.
- However, the fine-tuned model **did not learn the correct facts** for the reworded questions, and **all 6 answers were wrong**. Some answers were close to the real fact, such as **LKR 385,000** instead of **LKR 38,500**, and **36 months** instead of **6 months**.
- The model **hallucinated confidently**. It invented a gaming chair for **LKR 35,000**, even though gaming chairs are not in the dataset. The original model at least said it could not sell products.
- **General knowledge was kept.** The fine-tuned model still answered "Paris", only in a shorter style, so there was **no major forgetting**.
- The **BLEU score increased from 0.41 to 6.29** because the answers now **look like** the reference sentences, not because they are correct. This shows that **BLEU measures word overlap, not factual accuracy**.
- The training loss fell to **0.088**, which shows the model **memorised the training sentences** but could not apply the facts to reworded questions.

### **Challenges**
- **BF16 error on the T4 GPU:** training failed with a BF16 error because the T4 has compute capability 7.5, and BF16 needs 8.0 or higher. This was fixed by turning FP16/BF16 off and training in FP32.
- **CPU runtime:** training ran on the CPU, so it took about **28 minutes** instead of a few minutes.
- **False positive in the key-fact check:** "36 months" matched the key "6 months", so the automatic check needed a **manual review**.
- **Small dataset:** only **37 examples**, with **one phrasing per fact**, which is not enough for the model to generalise to reworded questions.

### **How LoRA Improves Efficiency**
- **Frozen base model:** the original 494 million weights are not changed. Only small adapter matrices are trained.
- **Low-rank matrices:** each weight update is split into two small matrices of rank **8**, so only **0.88%** of the parameters are trained.
- **Small adapter file:** the saved adapter (about **17 MB**) is far smaller than the full model (about **2 GB** in FP32), and it can be loaded onto the base model at any time.
- **QLoRA option:** storing the base model in **4-bit** reduces GPU memory further, so larger models can be fine-tuned on small GPUs.

### **Possible Improvements**
- Add **3–5 differently worded questions for each fact**, so the model learns the fact instead of one sentence.
- Use a **validation split** and **fewer epochs** to reduce overfitting.
- Add examples that teach the model to say **"Sorry, that product is not available"**, to reduce hallucination.
- Use **retrieval-augmented generation (RAG)** for exact facts such as prices, because fine-tuning is better for **style and behaviour** than for storing facts.

## **6. Learning Outcomes**
Through this practical, I gained hands-on experience in:
- Checking a **GPU** and understanding why GPUs speed up LLM fine-tuning, including **precision support** (FP16, BF16 and FP32).
- Selecting a small **instruction-tuned causal language model**.
- Creating a **domain-specific dataset** and formatting it with a **chat template**.
- Configuring **LoRA** with the **PEFT** library, and understanding **QLoRA** (4-bit quantization).
- Fine-tuning with TRL's **SFTTrainer**, and **saving and reloading** a LoRA adapter.
- **Comparing a base model and a fine-tuned model fairly**, using unseen questions, BLEU and a key-fact check.
- Understanding that small-scale fine-tuning changes **style and behaviour** more easily than it teaches **facts**, and that it can increase **hallucination**.

## **Files**
- **`notebook/lab4_notebook.ipynb`** – Complete implementation and outputs.
- **`techzone_lora/final_adapter/`** – Saved LoRA adapter and tokenizer.
- **`screenshots/`** – Evidence of training, evaluation and model comparison.
