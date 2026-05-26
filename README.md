ABOUT THIS PROJECT
This is a simple machine learning project where I built a text classification model to classify text into two categories:

- rec.sport.hockey
- sci.space
  I used the twenty Newsgroups dataset from scikit-learn.

WHAT THIS PROJECT DOES
The project takes a piece of text as input and predicts which category it belongs to using a machine learning model.

STEPS I FOLLOWED

- Loaded the dataset using scikit-learn
- Selected two categories (hockey and space)
- Split the dataset into training and testing sets
- Converted text into numerical format using TF-IDF Vectorizer
- Trained a Multinomial Naive Bayes model
- Evaluated the model using accuracy, precision, recall, and F1-score
- Tested the model with custom input text

DATASET
I used the built-in20 Newsgroups datasetfrom scikit-learn.

Categories used:

- rec.sport.hockey
- sci.space

Input:
Text documents

Output:
Class label (category of the text)

MACHINE LEARNING MODEL

- TF-IDF Vectorizer (for text processing)
- Multinomial Naive Bayes (final model)

I chose Naive Bayes because it works very well for text classification problems.

RESULTS
The model performed well with good accuracy.

Evaluation metrics used:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The model achieved around 95% accuracy.

HOW TO RUN THIS PROJECT

Step 1:
Install dependencies
pip install -r requirements.txt

Step 2:
Train the model
python src/train.py

Step 3:
Make predictions
python src/predict.py
