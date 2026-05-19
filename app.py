import os
import uuid
from dotenv import load_dotenv

import streamlit as st
from pypdf import PdfReader
import chromadb
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

st.set_page_config(page_title="AI Healthcare Document Assistant", layout="wide")

st.title("AI Knee Surgery Recovery Assistant")

st.warning(
    "This tool is for educational document exploration only and does not provide medical advice. "
    "Always follow guidance from your surgeon, physiotherapist or healthcare professional."
)

st.write(
    "Upload rehabilitation and recovery PDFs, then ask questions grounded in the uploaded documents."
)

with st.sidebar:
    st.header("About")
    st.write("RAG-based assistant for querying knee surgery and rehabilitation PDFs.")

    st.header("Tech Stack")
    st.write("Python")
    st.write("Streamlit")
    st.write("OpenAI")
    st.write("ChromaDB")
    st.write("pypdf")

    st.header("Safety")
    st.write("Educational use only. Not medical advice.")

uploaded_files = st.file_uploader(
    "Upload knee surgery, recovery or physiotherapy PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

chroma_client = chromadb.Client()

if "collection_name" not in st.session_state:
    st.session_state.collection_name = f"docs_{uuid.uuid4().hex}"

collection = chroma_client.get_or_create_collection(
    name=st.session_state.collection_name
)


def extract_text_from_pdf(file):
    reader = PdfReader(file)
    text = ""

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        text += f"\n\n--- Page {page_number} ---\n{page_text}"

    return text


def chunk_text(text, chunk_size=900, overlap=150):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks


def create_embedding(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding


def index_document(file):
    text = extract_text_from_pdf(file)
    chunks = chunk_text(text)

    for i, chunk in enumerate(chunks):
        embedding = create_embedding(chunk)

        collection.add(
            ids=[f"chunk_{i}"],
            documents=[chunk],
            embeddings=[embedding],
            metadatas=[{"chunk": i}]
        )

    return len(chunks)


def retrieve_context(question, top_k=4):
    question_embedding = create_embedding(question)

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k
    )

    docs = results["documents"][0]
    return docs


def generate_answer(question, context_chunks):
    context = "\n\n".join(context_chunks)

    prompt = f"""
You are an AI healthcare document assistant.

Use only the provided document context to answer the question.
Do not diagnose the user.
Do not invent medical facts.
If the answer is not in the document, say that the document does not contain enough information.

Context:
{context}

Question:
{question}
"""

    response = client.responses.create(
        model="gpt-4.1-mini",
        input=prompt
    )

    return response.output_text


if uploaded_files:
    if st.button("Index documents"):
        total_chunks = 0

        with st.spinner("Processing PDFs and creating embeddings..."):

            for uploaded_file in uploaded_files:
                chunk_count = index_document(uploaded_file)
                total_chunks += chunk_count

        st.success(
            f"Successfully indexed {len(uploaded_files)} documents with {total_chunks} total chunks."
        )

        st.subheader("Ask a recovery question")

st.caption("Example questions:")
st.markdown("""
- When is return to sport typically recommended?
- What exercises are suggested during early rehabilitation?
- What risks are mentioned with returning too soon?
- Summarise the recovery timeline across the documents.
""")

question = st.text_input("Ask a question about the uploaded document")

if question:
    with st.spinner("Searching document and generating answer..."):
        context_chunks = retrieve_context(question)
        answer = generate_answer(question, context_chunks)

    st.subheader("Answer")
    st.write(answer)

    with st.expander("Retrieved source chunks"):
        for i, chunk in enumerate(context_chunks, start=1):
            st.markdown(f"**Source chunk {i}**")
            st.write(chunk)