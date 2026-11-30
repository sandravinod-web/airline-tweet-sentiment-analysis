# Airline Tweet Sentiment Analysis

Classifies tweets about US airlines as **negative, neutral or positive** using classical machine learning and an NLP preprocessing pipeline. Built as a final Machine Learning project (Data Science), with a Streamlit demo app.

![App demo](images/app_demo_1.png)

## Dataset
[Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) (Kaggle): 14,640 tweets about 6 US airlines. After removing 213 duplicates and 33 empty tweets, 14,394 tweets remain. The classes are imbalanced (63% negative, 21% neutral, 16% positive).

Download `Tweets.csv` from Kaggle to re-run the notebook (the data file is not included here).

## Methods
- **Text preprocessing (10 steps):** HTML removal, accent conversion, contraction expansion, whitespace cleanup, special character removal, lowercasing, stopword removal (keeping negations such as "not"), tokenization, stemming, vectorization
- **Vectorization:** Bag of Words vs TF-IDF, unigrams vs bigrams (fitted on training data only, to avoid leakage)
- **Class imbalance:** SMOTE on the training set only
- **Models:** KNN, Multinomial Naive Bayes, Decision Tree, Logistic Regression, Random Forest
- **Tuning and evaluation:** GridSearchCV (SMOTE inside each fold), accuracy, weighted precision / recall / F1, confusion matrix, train vs test overfitting check
- **Extras:** TruncatedSVD (PCA for text) and K-Means clustering

## Results
| Model | Test accuracy | Weighted F1 |
|---|---|---|
| KNN | 0.486 | 0.507 |
| Decision Tree | 0.634 | 0.649 |
| Random Forest | 0.722 | 0.727 |
| Naive Bayes | 0.765 | 0.766 |
| **Logistic Regression** | **0.772** | **0.773** |

Best setup: Bag of Words with 1-2 word phrases and Logistic Regression, about **77% accuracy**. The neutral class is the hardest (F1 0.59).

![Confusion matrix](images/fig6_confusion_matrix.png)

Findings:
- Decision Tree and Random Forest overfit (0.915 training accuracy vs 0.634 and 0.722 on test).
- KNN struggles on high-dimensional sparse text, and SMOTE's synthetic samples hurt it further (F1 0.712 without SMOTE vs 0.507 with).
- Customer service issues, late flights and cancellations are the most common reasons for negative tweets.

## Charts
| | |
|---|---|
| ![Class distribution](images/fig1_class_distribution.png) | ![Sentiment by airline](images/fig2_sentiment_by_airline.png) |
| ![Reasons for negative tweets](images/fig3_negative_reasons.png) | ![Model comparison](images/fig4_model_comparison.png) |
| ![Train vs test accuracy](images/fig5_overfitting.png) | ![Elbow method](images/fig7_elbow.png) |

## Run the demo app
```bash
pip install -r requirements.txt
streamlit run app.py
```
`sentiment_model.joblib` (saved by the notebook) must be in the same folder as `app.py`.

## Files
| File | Description |
|---|---|
| `Airline_Sentiment_Analysis_Final_Project.ipynb` | Full notebook: EDA, preprocessing, models, tuning, evaluation |
| `app.py` | Streamlit demo app |
| `sentiment_model.joblib` | Saved vectorizer and trained models |
| `requirements.txt` | Python dependencies |
| `Airline Tweet Sentiment Analysis.pdf` | Project report |

## Tools
Python, pandas, scikit-learn, NLTK, imbalanced-learn, matplotlib, seaborn, Streamlit

## Author
Sandra V, Data Science
