import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "fake-and-real-news-dataset"
fake = pd.read_csv(DATA_DIR / "Fake.csv")
real = pd.read_csv(DATA_DIR / "True.csv")

fake["label"] = 0
real["label"] = 1 # All fake and real news articles are labeled as either 0 or 1, respectively. This will be used to train the model to detect whether the headline is real or fake.
 
news = pd.concat([fake, real])
news = news[["text", "label"]] # All unnecessary data removed from the table after concatenating the two datasets.
news = news.sample(frac = 1).reset_index(drop = True) # Shuffles 100% of the rows of data (denoted by frac = 1) and resets the index to ensure proper ordering. the sample function normally keeps the original index, so resetting it solves this problem.
# Aside: The data is shuffled to ensure that the model is trained randomly on a mix of real and fake headlines, rather than being trained on purely fake headlines, followed by purely real headlines. This eliminates potential bias that could arise.

x = news["text"] # Headline stored in x, label stores in y. Model is trained to predict label based on headline.
y = news["label"]

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42) # Splits the data into two training and testing sets. This splits 20% of the data into a test set, and the remaining 80% into a training set. the random_state parameter sets the seed for the random number generator, ensuring that the split is reproducible.
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7) # Turns the text data into numerical data that is used to train the model. In-depth explanation in my movie selector code. The stop_words parameter removes common English words that don't add much impact/meaning to the headline, while the max_df = 0.7 parameter ignores words that appear in more than 70% of the headlines.

X_train_tfidf = vectorizer.fit_transform(X_train) # Transforms training data into a TF-IDF matrix. fit_transforms learns headline vocab from the X_train data and converts it numerically using the TD-IDF method.
X_test_tfidf = vectorizer.transform(X_test) # test data is transformed into a matrix using the same vocab learned from the training data. This ensures that the model is trained on the same set of features as the training data.

model = LogisticRegression() # Logistic regression is used to train the model. Since the result we want is a binary "yes" or "no" (real or fake), logistic regression is a good choice.
model.fit(X_train_tfidf, y_train) # Train the model using the training data so the model leanrs to associate certain words and strings with real or fake news.
predictions = model.predict(X_test_tfidf) # Predictions on whether the headline is real or fake based on the test data. 

accuracy = accuracy_score(y_test, predictions) # Accuracy is calculated by putting the predicted labels against the actual labels in the test set and seeing how many of the predictions were correct.
print(accuracy) 

# Code that could be used in a program that intakes an article and outputs whether it is real or fake.
# def predictor(headline) :
#     headline_vector = vectorizer.transform([headline])
#     prediction = model.predict(headline_vector)
#     if prediction [0] == 0 :
#         print("Fake news detected")
#     else : 
#         print("Real news detected")