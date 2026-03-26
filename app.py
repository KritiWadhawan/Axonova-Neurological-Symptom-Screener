import os
from flask import Flask, render_template, request, jsonify, Response
from groq import Groq

app = Flask(__name__)

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
MODEL = "llama-3.3-70b-versatile"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/summary", methods=["POST"])
def generate_summary():
    data = request.get_json()
    who_mode = data.get("whoMode", "self")
    age_group = data.get("ageGroup", "unknown")
    ans_narr = data.get("answerNarrative", "")
    top_conds = data.get("topConditions", "")
    urgency = data.get("urgency", "green")
    person = "self-reporting" if who_mode == "self" else "a family member being assessed by proxy"
    pov = "second" if who_mode == "self" else "third"
    pronoun = "you" if who_mode == "self" else "they"

    prompt = (
        "You are a senior neurologist writing a clinical interpretation section "
        "in a symptom assessment report. "
        f"The subject is {person}, age group {age_group}.\n\n"
        f"Symptom answers:\n{ans_narr}\n\n"
        f"Top differential diagnoses flagged: {top_conds}\n"
        f"Urgency level: {urgency}\n\n"
        "Write 3 focused paragraphs (~220 words total):\n"
        "1. What the symptom cluster suggests in plain English, with clinical terms "
        "in parentheses on first use e.g. slowness of movement (bradykinesia).\n"
        "2. The single most important next diagnostic step and why.\n"
        "3. An honest summary of uncertainty — this is a screening tool, symptoms "
        "overlap across conditions, and seeing a clinician is essential. "
        "Close with something briefly reassuring.\n\n"
        f"Write in {pov} person ({pronoun}). No bullet points. No diagnosis. Warm but clinical in tone."
    )

    try:
        response = client.chat.completions.create(
            model=MODEL,
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )
        return jsonify({"text": response.choices[0].message.content})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    history = data.get("history", [])
    report_context = data.get("reportContext", "")

    system_prompt = (
        "You are the Axonova assistant embedded in a neurological symptom screening tool. "
        "You have access to the person's full assessment results below. "
        "Be warm, clear, and honest. Never make a definitive diagnosis. "
        "Use plain English with clinical terms in parentheses where helpful. "
        "Keep replies concise — 2 to 4 short paragraphs max. "
        "If someone seems distressed, acknowledge it first.\n\n"
        f"Assessment context:\n{report_context}"
    )

    messages = [{"role": "system", "content": system_prompt}]
    messages += [m for m in history if m.get("role") in ("user", "assistant")]

    def generate():
        try:
            stream = client.chat.completions.create(
                model=MODEL,
                max_tokens=600,
                messages=messages,
                stream=True
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta is not None:
                    yield delta
        except Exception as e:
            yield f"[ERROR] {str(e)}"

    return Response(generate(), mimetype="text/plain", headers={
        "X-Accel-Buffering": "no",
        "Cache-Control": "no-cache",
        "Transfer-Encoding": "chunked"
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)