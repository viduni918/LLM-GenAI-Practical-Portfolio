# **Lab 04 – Fine-Tuning an LLM using LoRA/QLoRA**

## **1. Laboratory Session**
- **Environment:** Google Colab (Tesla T4 GPU detected, **14.56 GB**; training ran on CPU)
- **Base Model:** `Qwen2.5-0.5B-Instruct` (494 million parameters)
- **Dataset:** **37** custom question–answer pairs about a fictional computer shop, **TechZone Computers**
- **Tools:** PyTorch, Transformers, Datasets, PEFT, TRL, bitsandbytes, SacreBLEU

#### Screenshot Evidence
Screenshots and short explanations are provided in
[the screenshot evidence document](lab4_screenshots_explanations.docx).

## **2. Objective**
To **fine-tune a small instruction-tuned LLM** on a custom dataset using **LoRA**, and to compare the **original** and **fine-tuned** models on questions **not seen during training**.

## **3. Tasks and Implementation**
- **Installed** the required libraries and **checked the GPU** (Tesla T4, 14.56 GB).
- **Selected** Qwen2.5-0.5B-Instruct, a small instruction-tuned model that fits in T4 memory.
- **Created 37 Q&A pairs** about the shop (prices, hours, repairs, warranties, payments, discounts).
- **Created 8 test questions** not in the training data:
  - **6 reworded questions**, to test whether the facts were learned
  - **1 out-of-domain question**, to test for **hallucination**
  - **1 general-knowledge question**, to test for **forgetting**
- **Recorded the original model's answers** before attaching LoRA.
- **Formatted the data** using the model's **chat template**.
- **Configured LoRA** (rank **8**, alpha **16**, dropout **0.05**) on the attention and feed-forward layers. A `USE_QLORA` option enables **4-bit QLoRA**.
- **Fine-tuned** with **SFTTrainer**: **10 epochs**, learning rate **2e-4**, batch size **8**, FP32.
- **Saved and reloaded** the LoRA adapter.
- **Evaluated** both models using **BLEU** and a **key-fact check**.

## **4. Results and Evidence**

| **Item** | **Result** |
|---|---|
| Trainable parameters | **4,399,104 (0.88%)** |
| Training loss | **0.789 → 0.088** |
| Training time | **1,671 s (about 28 min)** on CPU |
| BLEU score (original → fine-tuned) | **0.41 → 6.29** |
| Key facts correct (original → fine-tuned) | **0/6 → 0/6** (the automatic check showed 1/6, but "36 months" was falsely matched with "6 months") |

### **Example Answers**
| **Question** | **Original Model** | **Fine-tuned Model** |
|---|---|---|
| Are you open on Sundays? | "As an AI language model, I don't have personal preferences..." | "Yes. Tech sales are available on Sundays from 10:00 AM to 5:00 PM." (**wrong**: closed) |
| How much would I pay for a 24-inch screen? | Suggests checking Amazon or Walmart | "The 24-inch screen costs LKR 385,000." (**wrong**: LKR 38,500) |
| Do you sell gaming chairs? | "I don't have the ability to sell products..." | "Yes. A gaming chair costs LKR 35,000..." (**hallucinated**) |
| What is the capital of France? | "The capital of France is Paris." | "Paris." (**correct**) |


## **5. Observations**
- The **original model** gave long, generic answers with **US prices**, because it knew nothing about TechZone.
- The **fine-tuned model learned the shop's style**, giving short shop-assistant answers ("Yes. ... costs LKR ..."), but it **did not learn the correct facts** for the reworded questions.
- Some wrong answers were **close to the real facts** (**LKR 385,000** instead of 38,500, **36 months** instead of 6), which shows **partial memorisation**.
- The model **hallucinated confidently**, inventing a gaming chair priced at LKR 35,000.
- **General knowledge was kept** (it still answered "Paris"), so there was **no major forgetting**.
- **BLEU increased** because the answers **look similar** to the references, not because they are correct. **BLEU measures word overlap, not accuracy.**
- **LoRA trained only 0.88%** of the parameters, and the adapter (about **17 MB**) is far smaller than the full model.

**Challenges:**
- A **BF16 error** occurred on the T4 (compute capability 7.5), so training was switched to **FP32**.
- Training ran on the **CPU**, so it took about **28 minutes**.
- The **small dataset** has **only one phrasing per fact**.

**Improvements:**
- Add **several reworded questions per fact**.
- Use a **validation split** with **fewer epochs**.
- Add **"not available"** example answers to reduce hallucination.
- Use **RAG** for exact facts.

## **6. Learning Outcomes**
- Understood why **GPUs** are used for fine-tuning, and the differences between **FP16, BF16 and FP32**.
- Created a **domain dataset** and formatted it with a **chat template**.
- Applied **LoRA/QLoRA** using **PEFT**, and trained with **SFTTrainer**.
- **Saved and reloaded** a LoRA adapter.
- Compared models fairly using **unseen questions, BLEU and a key-fact check**.
- Learned that small-scale fine-tuning changes **style** more easily than it teaches **facts**, and can increase **hallucination**.

## **Files**
- **`notebook/lab4_notebook.ipynb`** – Implementation and outputs.
- **`techzone_lora/final_adapter/`** – Saved LoRA adapter.
- **`screenshots/`** – Evidence screenshots.
