import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
# load dataset
df = pd.read_csv('fake.csv')
# split dataset
X = df['text']
y = df['label']
#traxt vectorizer
tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
#transform
tfidf_train = tfidf_vectorizer.fit_transform(X)
#train-test split
X_train, X_test, y_train, y_test = train_test_split(tfidf_train, y, test_size=0.2, random_state=42)
#model 
model = PassiveAggressiveClassifier(max_iter=50)
model.fit(X_train, y_train)
#predict
y_pred = model.predict(X_test)
#accuracy
print(f'Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%')
#confusion matrix
confusion_mat = confusion_matrix(y_test, y_pred)
#test on the text
def predict_news(text):
    text_vector = tfidf_vectorizer.transform([text])
    prediction = model.predict(text_vector)
    return prediction[0]
print(predict_news("breaking :Government launches new AI reform"))
# plot confusion matrix

plt.imshow(confusion_mat, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.colorbar()
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.xticks([0, 1], ['FAKE', 'REAL'])
plt.yticks([0, 1], ['FAKE', 'REAL'])
plt.show()
# histogram of text lengths
df['text_length'] = df['text'].apply(len)   
plt.hist(df['text_length'], bins=50, color='blue', alpha=0.7)
plt.title('Histogram of News Text Lengths')
plt.xlabel('Text Length')
plt.ylabel('Frequency')

plt.show()




