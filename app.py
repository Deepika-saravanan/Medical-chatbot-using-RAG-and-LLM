from flask import Flask, render_template, jsonify, request
from langchain.chains import RetrievalQA
from langchain_community.llms import HuggingFaceHub
from langchain.chains import create_retrieval_chain, create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from src.prompt import system_prompt
from src.helper import download_hugging_face
from langchain_community.vectorstores import Chroma
import os
import re

# --- LOAD ENVIRONMENT ---
load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")

# --- FLASK APP ---
app = Flask(__name__)

# Initialize Inference client (updated)
client = InferenceClient(token=HF_TOKEN)

# --- STATE MANAGEMENT ---
chat_history = []

# --- EMBEDDINGS AND RETRIEVER ---
embeddings = download_hugging_face()
docsearch = Chroma(persist_directory="db", embedding_function=embeddings)
retriever = docsearch.as_retriever(search_type='similarity', search_kwargs={"k": 5})

# --- LLM SETUP USING HuggingFaceHub ---
# Optional: you can switch to using InferenceClient for direct API calls
llm = HuggingFaceHub(
    repo_id="google/flan-t5-large",
    task="text2text-generation",
    model_kwargs={"temperature": 0.4, "max_length": 500},
    huggingfacehub_api_token=HF_TOKEN
)

# --- CONTEXTUALIZE QUESTION ---
contextualize_q_system_prompt = """Given a chat history and the latest user question
which might reference context in the chat history, formulate a standalone question
which can be understood without the chat history. Do NOT answer the question,
just reformulate it if needed and otherwise return it as is."""

contextualize_q_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)
history_aware_retriever = create_history_aware_retriever(
    llm, retriever, contextualize_q_prompt
)

# --- QUESTION-ANSWER CHAIN ---
qa_system_prompt = system_prompt + """

Here is the relevant context:
{context}
"""
qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)
question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

# --- HELPER FUNCTION ---
def clean_response(text):
    """Removes unwanted prefixes from the LLM response."""
    text = text.strip()
    prefix_pattern = r'^(System|AI|it AI|Okay|Sure)\s*:\s*'
    cleaned_text = re.sub(prefix_pattern, '', text, flags=re.IGNORECASE).lstrip()
    return cleaned_text

# --- ROUTES ---
@app.route('/')
def chat_page():
    return render_template('chat.html')

@app.route('/get', methods=['POST'])
def chat():
    global chat_history
    msg = request.form['msg']
    print("User input:", msg)

    # --- USE RAG CHAIN ---
    try:
        response = rag_chain.invoke({"input": msg, "chat_history": chat_history})
        raw_answer = response.get('answer', "Sorry, I couldn't find an answer.")
    except Exception as e:
        print("RAG Chain Error:", e)
        raw_answer = "Sorry, an error occurred while processing your question."

    cleaned_answer = clean_response(raw_answer)
    print("Cleaned Response:", cleaned_answer)

    chat_history.extend([HumanMessage(content=msg), AIMessage(content=cleaned_answer)])
    return cleaned_answer

@app.route('/reset', methods=['POST'])
def reset_chat():
    global chat_history
    chat_history = []
    return jsonify({'status': 'ok'})

# --- RUN APP ---
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=True)