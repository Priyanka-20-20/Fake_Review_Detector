import pandas as pd
import pickle
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# -------------------------------
# 1. Load dataset
# -------------------------------
df = pd.read_csv('../dataset/reviews.csv')

# -------------------------------
# 2. Clean text
# -------------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

df['review'] = df['review'].apply(clean_text)

# -------------------------------
# 3. Features & Labels
# -------------------------------
X = df['review']
y = df['label']

# -------------------------------
# 4. Train-Test Split (IMPORTANT)
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.4,          # 🔥 Increased for realistic accuracy
    random_state=42,
    stratify=y
)

# -------------------------------
# 5. Vectorization
# -------------------------------
vectorizer = TfidfVectorizer(ngram_range=(1,2), stop_words='english')

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -------------------------------
# 6. Naive Bayes Model
# -------------------------------
model = MultinomialNB(alpha=0.5)   # 🔥 Tuned alpha

model.fit(X_train_vec, y_train)

# -------------------------------
# 7. Accuracy
# -------------------------------
y_pred = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# -------------------------------
# 8. Save model
# -------------------------------
pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(vectorizer, open('vectorizer.pkl', 'wb'))

print("✅ Improved Naive Bayes model trained and saved!")