from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# Dataset
news_data = [
    "Government passes new education policy",
    "Scientists discover new planet that may support life",
    "Technology company launches new smartphone",
    "Researchers developed AI system to detect diseases",
    "Space agencies plan a mission to explore Mars",
    "International summit discusses climate change actions",
    "Local hospital improves patient care with new equipment",
    "Economy shows steady growth in the last quarter",
    "New vaccination campaign launched for children",
    "Schools reopen with safety protocols after holidays",
    
    "Scientists discovered a magical fruit that can cure all diseases instantly",
    "Secret government project reveals aliens living inside the earth",
    "Drinking hot water every hour completely eliminates all viruses",
    "A man became invisible after eating a mysterious plant",
    "A miracle device can charge your phone in one second without electricity",
    "Shocking celebrity secret exposed on social media",
    "Unbelievable cure for diabetes found in jungle herbs",
    "Aliens plan to invade Earth next week",
    "Eating chocolate for breakfast makes you gain superpowers",
    "Breaking news: time travel machine invented in secret lab"
]

labels = [1,1,1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0,0,0]

# Feature extraction
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(news_data)

# Model training
model = LogisticRegression()
model.fit(X, labels)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form["news"]

    if text.strip() == "":
        return render_template("index.html",
                               prediction="Please enter news",
                               confidence="",
                               color="gray",
                               width=0)

    vec = vectorizer.transform([text])
    prediction = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]
    confidence = round(max(prob)*100, 2)

    result = "Real News" if prediction == 1 else "Fake News"
    color = "green" if prediction == 1 else "red"
    width = confidence

    return render_template("index.html",
                           prediction=result,
                           confidence=confidence,
                           color=color,
                           width=width)

if __name__ == "__main__":
    app.run(debug=True)

