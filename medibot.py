import os
import streamlit as st
from huggingface_hub import InferenceClient
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# -------------------------------
# Setup: Hugging Face credentials
# -------------------------------
HF_TOKEN = os.getenv("HF_TOKEN")
HUGGINGFACE_MODEL_ID = "HuggingFaceH4/zephyr-7b-beta"  # text-generation compatible
DB_FAISS_PATH = "vectorstore/db_faiss"

if not HF_TOKEN:
    raise ValueError("❌ Hugging Face token not found. Please set HF_TOKEN environment variable.")

# Initialize HF InferenceClient
client = InferenceClient(model=HUGGINGFACE_MODEL_ID, token=HF_TOKEN)

# -------------------------------
# Load FAISS Vectorstore
# -------------------------------
@st.cache_resource
def get_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)

# -------------------------------
# Generate response using HF model
# -------------------------------
def generate_response(prompt, context=""):
    full_prompt = f"""[INST] You are a helpful and knowledgeable medical assistant.
Use the following context to answer the question clearly and accurately.

Context:
{context}

Question:
{prompt}
[/INST]"""

    try:
        # Correct way: pass parameters directly, no 'parameters' dict
        response = client.text_generation(
            prompt=full_prompt,
            max_new_tokens=512,
            temperature=0.5,
        )

        # Some HF versions return a dict
        if isinstance(response, dict) and "generated_text" in response:
            return response["generated_text"].strip()

        return str(response).strip()

    except Exception as e:
        return f"⚠️ Error generating response: {e}"

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="🧠 Medi-Chatbot", layout="wide")
st.title("🩺 Ask Medi-Chatbot")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Clear chat button
if st.button("🧹 Clear Chat"):
    st.session_state.messages = []
    st.rerun()

# Display previous chat
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).markdown(msg["content"])

# User input
user_prompt = st.chat_input("Ask your medical question here...")

if user_prompt:
    st.chat_message("user").markdown(user_prompt)
    st.session_state.messages.append({"role": "user", "content": user_prompt})

    # Retrieve context from FAISS
    db = get_vectorstore()
    docs = db.similarity_search(user_prompt, k=3)
    context = "\n\n".join([doc.page_content for doc in docs])

    # Generate response
    response = generate_response(user_prompt, context)
    st.chat_message("assistant").markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})

    # Optional: show source documents (first 300 chars of each chunk)
    st.markdown("**📄 Source documents used:**")
    for i, doc in enumerate(docs, start=1):
        st.markdown(f"**Chunk {i}:** {doc.page_content[:300]}{'...' if len(doc.page_content) > 300 else ''}")
