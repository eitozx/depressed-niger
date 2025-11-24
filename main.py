import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

print("Downloading 'emotion' dataset from Hugging Face...")
dataset = load_dataset("dair-ai/emotion", cache_dir="./data")

df = pd.DataFrame(dataset['train']) #type: ignore
df.to_csv('./data/emotion_train.csv', index=False)

label_map = {0: 'sadness', 1: 'joy', 2: 'love', 3: 'anger', 4: 'fear', 5: 'surprise'}
df['label_name'] = df['label'].map(label_map)

print(f"Data loaded! {len(df)} records found.")
print("Example data:\n", df.head())

df_filtered = df[df['label_name'].isin(['sadness', 'joy'])]

X = df_filtered['text']
y = df_filtered['label_name'].apply(lambda x: 1 if x == 'sadness' else 0)

# --- 3. Train the Model ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("\nTraining Model on Real Emotion Data...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

print(f"Accuracy: {accuracy_score(y_test, model.predict(X_test_vec))*100:.2f}%")

print("\n--- AI Ready (Sadness Detector) ---")
while True:
    user_input = input("\nHow do you feel? (or 'exit'): ")
    if user_input.lower() == 'exit': break
    
    vec = vectorizer.transform([user_input])
    prob = model.predict_proba(vec)[0][1]
    
    print(f"Sadness Confidence: {prob*100:.1f}%")
    if prob > 0.5:
        print(">> Result: Detected Sadness/Depression")
    else:
        print(">> Result: Detected Joy/Positive")