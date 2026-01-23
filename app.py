from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from src.helper import download_hugging_face
import os

load_dotenv()

app = Flask(__name__)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3,
    google_api_key=GOOGLE_API_KEY
)

embeddings = download_hugging_face()

db = Chroma(
    persist_directory="db",
    embedding_function=embeddings
)

retriever = db.as_retriever(search_kwargs={"k": 5})

def generate_answer(question):
    docs = retriever.invoke(question)

    if not docs:
        return "I do not know based on the provided documents."

    context = "\n\n".join([d.page_content for d in docs])
    docs = retriever.invoke(question)
    print("RETRIEVED DOCS:", len(docs))


    prompt = f"""
You are a medical assistant. Answer ONLY using the context.

Context:
{context}

Question:
{question}

Answer:
"""

    result = llm.invoke(prompt)
    return result.content.strip()

@app.route("/")
def index():
    return render_template("chat.html")

@app.route("/get", methods=["POST"])
def chat():
    msg = request.form["msg"]

    try:
        answer = generate_answer(msg)
        return answer
    except Exception as e:
        print("Error:", e)
        return "I do not know based on the provided documents."

@app.route("/reset", methods=["POST"])
def reset():
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=False)
