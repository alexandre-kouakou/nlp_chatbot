# SunBot: NLP College FAQ Chatbot (Flask + scikit-learn + Render)

A simple chatbot that answers questions about a (made-up) college, Sunrise College.
It uses NLP to work out what the user is asking (the *intent*) and replies with
the matching answer. It runs as a Flask web app and is deployed on Render.

## Project structure

```
nlp_chatbot/
├── data/
│   └── intents.json        # Training data: intents, example sentences, replies
├── templates/
│   └── index.html          # Chat web page (HTML + CSS + JavaScript)
├── preprocess.py           # Text cleaning (lowercase, remove punctuation)
├── train.py                # Trains the model -> model/chatbot_model.pkl
├── chatbot.py              # Predicts the intent and picks a reply
├── app.py                  # Flask web server (routes: /, /chat, /health)
├── requirements.txt        # Python packages
├── render.yaml             # Deployment settings for Render
└── .gitignore
```

## How it works

```
TRAINING (train.py)                         CHATTING (app.py + chatbot.py)
───────────────────                         ──────────────────────────────
intents.json                                User types: "How much is the fee?"
  example sentences + tags                     │
     │  clean_text()                           │  clean_text()
     ▼                                         ▼
"how much is the fee" → fees               "how much is the fee"
     │  TF-IDF (text → numbers)                │  TF-IDF
     ▼                                         ▼
Vectors                                     Vector
     │  Logistic Regression learns             │  model.predict_proba()
     ▼                                         ▼
model/chatbot_model.pkl ─────────────────►  intent = "fees", confidence = 0.73
                                               │  confidence ≥ 0.45 ?
                                               ▼
                                            Yes → random reply from "fees"
                                            No  → "Sorry, I didn't understand..."
```

**The NLP parts, in simple words:**
1. **Intent classification:** the bot doesn't need to understand every word. It only
   decides which of 14 topics (greeting, fees, hostel...) a message belongs to.
2. **Preprocessing:** lowercase and remove punctuation, so "FEES?" and "fees" look the same.
3. **TF-IDF with character n-grams:** each sentence is turned into numbers based on
   small word pieces (2 to 4 letters). Common pieces count less, rare and useful ones
   count more. Word pieces let "fee"/"fees" and typos like "admision" still match.
4. **Logistic Regression:** a classifier that learns which pieces point to which intent
   and gives a probability for each intent.
5. **Confidence threshold:** if the best probability is below 0.45, the bot admits it
   doesn't understand instead of giving a wrong answer.

Results with the included data: about **74% cross-validation accuracy**. Real college
questions scored above 0.45 in testing, and off-topic ones like "pizza recipe" scored below.

## Run locally

Requires Python 3.10+.

```
pip install -r requirements.txt
python train.py          # trains and saves model/chatbot_model.pkl
python app.py            # open http://127.0.0.1:5000
```

Test the brain in the terminal without the website (it also shows intent and confidence):
```
python chatbot.py
```

Test the API directly:
```
curl -X POST http://127.0.0.1:5000/chat -H "Content-Type: application/json" -d "{\"message\": \"What is the fee for BCA?\"}"
```
Response:
```json
{"confidence": 0.73, "intent": "fees", "reply": "The yearly tuition fee is 60,000 rupees for BCA ..."}
```

## Deploy to Render (free)

1. **Push the project to GitHub:**
   ```
   git init
   git add .
   git commit -m "SunBot NLP chatbot"
   git branch -M main
   git remote add origin https://github.com/<your-username>/nlp_chatbot.git
   git push -u origin main
   ```
   (The trained `.pkl` file is not uploaded. Render trains the model itself during the build.)
2. Sign in at https://render.com with your GitHub account.
3. Click **New → Blueprint**, pick your repository, and click **Apply**.
   Render reads `render.yaml` and sets everything up.
   *Alternative:* **New → Web Service**, choose the repo, then set
   Build Command `pip install -r requirements.txt && python train.py` and
   Start Command `gunicorn app:app`, with the Free instance type.
4. Wait for the build log to show `Model saved to model/chatbot_model.pkl` and the
   deploy to go live. Open the `https://...onrender.com` link.

**Note:** free Render apps go to sleep when nobody uses them for a while, so the first
request after a break can take up to about a minute. After that it's fast.

## Customising

- **Add a new topic:** add an intent to `data/intents.json` with a `tag`, at least
  8–10 different `patterns` and some `responses`, then run `python train.py` again.
- **Better accuracy:** add more varied example sentences. That helps more than changing the model.
- **Bot too strict / too loose:** change `CONFIDENCE_THRESHOLD` in `chatbot.py`.
  Run `python chatbot.py` to see the confidence for each message.

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: model/chatbot_model.pkl` | Run `python train.py` first. |
| Bot answers "Sorry, I didn't understand" too often | Add more patterns for that intent, or lower the threshold slightly. |
| Render build fails | Check the build log. Usually a typo in `requirements.txt` or `intents.json` (invalid JSON). |
| Render page loads slowly the first time | The free app was asleep. Wait up to a minute. |
