from flask import Flask, render_template, request, Response
import requests
import json

app = Flask(__name__)

OLLAMA_URL = "http://localhost:11434/api/generate"

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json["message"]

    # Professional system-style prompt
    prompt = f"""
You are College Admission Support, a formal and professional assistant
designed to help students with college admissions.

Provide clear, structured, and detailed responses about:
- Eligibility criteria
- Admission process
- Application deadlines
- Fee structure
- Required documents
- Courses offered

Keep responses informative and professional.

Student Question:
{user_message}

Answer:
"""

    payload = {
        "model": "llama3:8b-instruct-q4_0",
        "prompt": prompt,
        "stream": True,
        "options": {
            "num_predict": 350,
            "temperature": 0.6
        }
    }

    def generate():
        with requests.post(OLLAMA_URL, json=payload, stream=True) as response:
            for line in response.iter_lines():
                if line:
                    data = json.loads(line.decode("utf-8"))
                    if "response" in data:
                        yield data["response"]

    return Response(generate(), content_type="text/plain")

if __name__ == "__main__":
    app.run(debug=True)
