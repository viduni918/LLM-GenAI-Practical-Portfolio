# **Lab 01 – Sentiment Analysis Using Traditional Machine Learning**

## **1. Laboratory Session**
- **Practical:** Sentiment Analysis Using Traditional Machine Learning

#### Screenshot Evidence 
Screenshots and short explanations are provided in
[the screenshot evidence document](lab1_screenshots_explanations.docx).

## **2. Objective**
To practice basic **Natural Language Processing (NLP)** techniques, including **text preprocessing**, **Bag of Words (BOW)** representation, and **sentiment classification** using traditional machine learning algorithms.

## **3. Dataset and Technologies**
**Dataset:** [UCI Sentiment Labelled Sentences Dataset](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences) – 3,000 labelled sentences from Amazon, IMDb and Yelp (1,000 each).

**Tools and Libraries:**
- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook / Google Colab

## **4. Tasks and Implementation**
The following activities were completed:
- **Downloaded and loaded** the UCI sentiment-labelled dataset.
- **Performed text preprocessing**, including lowercasing, punctuation removal and whitespace cleaning, and created a `clean_text` column.
- **Explored** positive and negative reviews and identified frequently occurring words (with and without stop words).
- **Split the dataset** into 80% training and 20% testing data.
- **Created Bag of Words (BOW)** text representations using `CountVectorizer`.
- **Trained** Logistic Regression and Linear SVM classification models.
- **Evaluated** model performance using accuracy, precision, recall and F1-score.
- **Tested** the trained model using new sentences.

## **5. Results and Evidence**
The dataset contained **3,000** reviews (1,000 each from Amazon, IMDb and Yelp), consisting of 1,500 positive and 1,500 negative reviews.

The dataset was divided into:
- **Training samples:** **2,400**
- **Testing samples:** **600**
- **BOW vocabulary size:** **4,666**

### **Model Evaluation Results**
| **Metric** | **Logistic Regression** | **Linear SVM** |
|---|---|---|
| Accuracy | **82.8%** | **82.5%** |
| Precision | **85.1%** | **84.5%** |
| Recall | **79.7%** | **79.7%** |
| F1-score | **82.3%** | **82.0%** |

Logistic Regression achieved slightly better overall performance than Linear SVM.

### **Testing with New Sentences (Logistic Regression)**
| **Sentence** | **Predicted** |
|---|---|
| The food was delicious and the service was excellent. | Positive |
| The product was terrible and I am very disappointed. | Negative |
| I really enjoyed this experience. | Positive |
| The quality was poor and the service was bad. | Negative |
| This movie was not good. | Negative |
| I did not like it at all. | Negative |
| Oh great, it broke after one day. | Positive (**incorrect – sarcasm**) |

Screenshots of the implementation, outputs and evaluation results are included in the `screenshots/` directory.

## **6. Observations**
- The dataset contained an **equal number** of positive and negative reviews.
- Positive reviews frequently contained words such as **"great"**, **"good"** and **"excellent"**.
- Negative reviews frequently contained words such as **"bad"**, **"worst"** and **"terrible"**.
- **Removing stop words** made the difference between positive and negative reviews much clearer, because words like "the", "and" and "is" dominate both classes.
- The word **"good"** also appeared **52** times in negative reviews, mainly in phrases like "not good". This shows that **BOW does not capture word order**.
- Logistic Regression performed slightly better than Linear SVM.
- The model handled simple positive and negative sentences and the simple negation examples correctly, but it **misclassified the sarcastic sentence**.

## **7. Challenges and Limitations**
- The model was unable to correctly interpret the sarcastic sentence **"Oh great, it broke after one day."**, which it predicted as **Positive**.
- This demonstrates a limitation of traditional **Bag of Words**-based sentiment classification, which treats words independently and does not fully capture **context, word order or tone**.

## **8. Learning Outcomes**
Through this practical, I gained hands-on experience in:
- Basic **NLP** and **text preprocessing**.
- Exploring and analysing text datasets.
- Converting text into numerical representations using **BOW**.
- Training traditional **machine learning classification** models.
- Evaluating models using **classification metrics**.
- Understanding the **limitations** of traditional sentiment analysis techniques.

## **9. Files**
- **`notebook/sentiment_analysis.ipynb`** – Complete Python implementation and results.
- **`screenshots/`** – Supporting screenshots of the practical activities and outputs.
