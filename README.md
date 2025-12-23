# 🧠 Sentiment Analysis using TF-IDF + Logistic Regression

This project demonstrates an end-to-end **Sentiment Analysis** pipeline built with **Python**, **NLTK**, **TF-IDF**, and **Logistic Regression**.  
It predicts sentiment labels (*Positive*, *Negative*, *Neutral*) from textual data such as tweets or customer reviews.

You can use:
- **Jupyter Notebook** for experimentation and analysis  
- **Python scripts** for automation or deployment  

---

## 📦 Project Structure

```
📁 sentiment-analysis/
│
├── data/
│   ├── Train.csv
│   ├── Valid.csv
│   ├── twitter_training.csv
│   ├── twitter_validation.csv

│
├── models/
│   ├── sentiment_model.joblib
│   ├── tfidf_vectorizer.joblib
│
├── notebooks/
│   ├── Sentiment_Analysis_Model.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── predict.py
│   ├── app.py
│   ├── config_loader.py
│
├── requirements.txt
├── config
└── README.md
```

## 🚀 Setup Instructions

### 1️⃣ Clone or extract the project folder

### 2️⃣ Create and activate a virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

## 🧩 Train the Model

### 🧠 Option 1 — Using Jupyter Notebook
```bash
jupyter lab
```
Then open:
```
notebooks/Sentiment_Analysis_Model.ipynb
```
Run all cells step by step:
- Load data  
- Clean & preprocess text  
- Train Logistic Regression using TF-IDF  
- Validate accuracy  
- View confusion matrix and sample predictions

## 📊 Output Examples

- **Accuracy** displayed in the console  
- **Confusion Matrix** shown via Seaborn heatmap  
- **Predictions** printed for example comments  

## 🧠 Model Files

| File | Description |
|------|--------------|
| `sentiment_model.joblib` | Trained Logistic Regression model |
| `tfidf_vectorizer.joblib` | TF-IDF vectorizer used for preprocessing |

---

### ⚙️ Option 2 — Using Python Scripts (via Terminal)

You can run the two production scripts located in the `src/` folder.

---

#### 1️⃣ Train the Model — `train_model.py`

**Command:**
```bash
cd src
python train_model.py
```

---

#### 2️⃣ Predict or Serve — `app.py`

Your app.py script loads the trained model and serves predictions dynamically.

You can use it in two modes — Demo Mode and API Mode.

🧪 **A — Demo / Command-Line Mode**

**Command:**
```bash
python src/app.py
```

**What it does:**
- Loads the trained `sentiment_model.joblib` and `tfidf_vectorizer.joblib` from the `models/` folder.
- Cleans and vectorizes a few predefined example comments.
- Prints predicted sentiment labels directly in the terminal.

**Example Output:**
```
"I love this phone! Battery lasts all day."  → Positive  
"Worst customer support ever."               → Negative  
"It’s okay but not too good."     → Positive  
```

🌐 **B — API Mode (Dynamic Route for Real-Time Predictions)**

Your app.py includes an HTTP route that allows clients to send text dynamically and get instant sentiment predictions.

**Command to start the API:**
```bash
python src/app.py
```

Flask API will typically run at:
```
http://127.0.0.1:5000
```

🔹 **Example Endpoint — POST /predict**

**For single text:**
```json
{
  "text": "The service was amazing and delivery was quick!"
}
```

**For multiple texts:**
```json
{ 
  "texts": [
    "I love this new camera, picture quality is amazing!",
    "This product is terrible and waste of money.",
    "#Awesome."
  ]
}
```

**Example using curl (multiple texts):**
```bash
curl -X POST "http://127.0.0.1:5000/predict" \
     -H "Content-Type: application/json" \
     -d '{
           "texts": [
             "This game crashes every time I open it, so frustrating!", 
             "Not sure if the new patch fixed the bugs or made them worse.", 
             "Can someone explain how to cook in Animal Crossing?"
           ]
         }'
```

**Example Response:**
```json
{
  "predictions": ["Negative", "Negative", "Irrelevant"],
  "confidences": [0.93, 0.83, 0.89]
}
```

## 🛠 Dependencies
- pandas==2.3.3  
- scikit-learn==1.5.2  
- nltk==3.9.1  
- seaborn==0.13.2  
- matplotlib==3.9.2  
- joblib==1.4.2  
- jupyter==1.1.1  

---

## 💡 Notes
- Before first run, NLTK will download stopwords and wordnet.
- You can retrain with your own data by replacing the CSVs.
- The model and vectorizer are saved automatically after training.

## 🚀 Future Improvements
- Implement deep learning models (LSTM, BERT)

