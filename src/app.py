# app.py
from flask import Flask, request, jsonify
from predict import predict_sentiment

app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/predict", methods=["POST"])
def predict_api():
    req = request.get_json(force=True, silent=True)

    if not req:
        return jsonify({"error": "Invalid or empty JSON. Expecting {'texts': [...] }"}), 400

    texts = req.get("texts")
    if not isinstance(texts, list):
        return jsonify({"error": "Provide 'texts' as a list of strings."}), 400

    results = predict_sentiment(texts)
    return jsonify(results), 200


if __name__ == "__main__":
    # Optional demo mode
    # For Train and valid dataset
    # demo_texts = [
    # "I absolutely loved this movie, the story was brilliant!",
    # "The acting was terrible, I couldn’t finish the film.",
    # "What a masterpiece, every scene felt perfect!",
    # "The plot was so boring I almost fell asleep.",
    # "Fantastic performance by the lead actor!",
    # "The movie was a complete waste of time.",
    # "Such an emotional and beautifully directed film!",
    # "The ending was disappointing and made no sense.",
    # "I enjoyed every moment of this movie!",
    # "The characters were poorly written and unrealistic.",
    # "Amazing cinematography, visually stunning!",
    # "The dialogue felt forced and cringe-worthy.",
    # "One of the best movies I’ve seen this year!",
    # "The pacing was too slow and dragged a lot.",
    # "This film exceeded all my expectations!",
    # "I regret watching this, it was so predictable.",
    # "The soundtrack was incredible and matched the scenes perfectly!",
    # "The special effects looked cheap and outdated.",
    # "A truly heartwarming and enjoyable film!",
    # "The script lacked depth and originality."
    # ]

    # For twitter_training and twitter_validation dataset
    demo_texts = [
    "Absolutely loving the new graphics update in GTA!", 
"This game crashes every time I open it, so frustrating!", 
"Not sure if the new patch fixed the bugs or made them worse.", 
"Can someone explain how to cook in Animal Crossing?", 
"Best RPG I've played in years, story is phenomenal!", 
"Bought it on sale, not worth it honestly.", 
"Waiting for multiplayer mode before I dive in.", 
"Just spilled coffee, nothing to do with the game though.", 
"Controls feel smooth and responsive, huge improvement!", 
"Lost all my progress after the update, terrible!", 
"Game feels okay, but I expected more from this studio.", 
"Check out my cat, not related to gaming but cute!", 
"Level design is top-notch, really immersive!", 
"Pay-to-win mechanics ruined the fun for me.", 
"Downloaded but haven’t played yet, no opinion.", 
"Weather outside is perfect for gaming, totally unrelated!", 
"Soundtrack is amazing, been listening on repeat!", 
"Online servers are down constantly, extremely annoying.", 
"Graphics glitch makes the character float mid-air.", 
"Enjoying tea while gaming, nothing else to say.",
"😡",
"🎮❤️",
"😀"
    ]

    print("=== Demo Predictions ===")
    results = predict_sentiment(demo_texts)
    for r in results:
        if "confidence" in r:
            print(f'"{r["text"]}" → {r["prediction"]} ({r["confidence"]:.2f})')
        else:
            print(f'"{r["text"]}" → {r["prediction"]}')

    app.run(host="0.0.0.0", port=5000, debug=True)
