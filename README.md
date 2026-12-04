# Fake Job Post Detector
Detects fraudulent job postings using machine learning. Built with Python, scikit-learn, and Streamlit.

## Status
In progress

**[Try the live app](PASTE-YOUR-STREAMLIT-LINK-HERE)**

## Problem
Scammers post fake jobs to collect applicants' personal details. This project trains a
classifier to flag likely fake posts from their text.

## Data
[Kaggle Real / Fake Job Posting Prediction](https://www.kaggle.com/shivamb/real-or-fake-fake-jobposting-prediction)
(17,880 posts, 866 fake). The data is not included in this repo; download it from Kaggle.

## Approach
- Combined title, company profile, description, requirements, and benefits into one text field
- TF-IDF features (unigrams and bigrams), stratified 80/20 train/test split
- Class weights to handle the imbalance (only about 5% of posts are fake)
- Judged on precision, recall, and F1 for the fake class, because always guessing "real"
  already scores 95.2% accuracy

## Results (fake class, test set)
| Model | Precision | Recall | F1 |
|---|---|---|---|
| Logistic regression (text) | 0.743 | 0.902 | 0.815 |
| **Linear SVM (text)** | **0.907** | 0.850 | **0.878** |
| Logistic regression (text + logo/remote/questions flags) | 0.599 | 0.908 | 0.722 |

The Linear SVM gave the best balance and is used in the app. Adding simple metadata
flags raised false alarms, likely because the unscaled 0/1 columns outweighed the TF-IDF features.

## What the model learned
Posts about data entry, clerk or administrative work, and "earn money" language scored as
suspicious, while software, marketing, and client-focused postings scored as real.

## Limitations
- Some "fake" terms are company names that repeat in fake posts in this dataset, so the
  model may be memorizing them rather than learning general scam signals.
- Evaluated on a single random split; repeated cross-validation would give more reliable numbers.
- It can't verify that a company exists, so it should assist a human check, not replace it.

## Project structure
- `notebooks/01_explore_data.ipynb`: exploration, models, evaluation
- `model/`: trained vectorizer and model used by the app
- `app.py`: Streamlit app
