from flask import Flask, request, jsonify, render_template
from basic_search import search_products
from flask_cors import CORS
import traceback
import json

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app, resources={r"/*": {"origins": ["http://localhost:5500", "http://127.0.0.1:5500"]}})

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/search", methods=["GET"])
def search_endpoint():
    query = request.args.get("query", "").strip()
    if not query:
        return jsonify({"error": "Query parameter is required"}), 400
    
    results = search_products(query, top_k=20)
    return jsonify(results)



if __name__ == "__main__":
    app.run(debug=True, port=5000)
