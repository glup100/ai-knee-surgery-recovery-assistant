# AI Knee Surgery Recovery Assistant

A Retrieval-Augmented Generation (RAG) application built with Python, Streamlit, OpenAI and ChromaDB for querying rehabilitation and recovery PDF documents using natural language.

## Overview

This project enables users to upload multiple healthcare and physiotherapy PDF documents, index their contents using vector embeddings, and ask conversational questions grounded in the uploaded documents.

The application uses semantic search and Retrieval-Augmented Generation (RAG) to retrieve relevant document context before generating responses from an LLM.

## Features

- Upload multiple PDF documents
- Extract and chunk document text
- Generate vector embeddings using OpenAI
- Store embeddings in ChromaDB
- Semantic similarity search
- Conversational querying over uploaded documents
- Source-aware responses
- Streamlit web interface

## Example Questions

- When is return to sport typically recommended?
- What exercises are suggested during early rehabilitation?
- What risks are mentioned with returning too soon?
- Summarise the recovery timeline across the documents.

## Tech Stack

- Python
- Streamlit
- OpenAI API
- ChromaDB
- pypdf

## Architecture

1. PDF documents are uploaded through the Streamlit UI
2. Text is extracted from uploaded PDFs
3. Documents are split into overlapping chunks
4. OpenAI embeddings are generated for each chunk
5. Embeddings are stored in ChromaDB
6. User questions are embedded and matched against stored vectors
7. Relevant chunks are retrieved and passed to the LLM
8. The assistant generates grounded responses using retrieved context

## Running the Project

### Clone repository

```bash
git clone <repo-url>
cd ai-knee-surgery-recovery-assistant
```

### Create virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure environment variables

Create a `.env` file:

```env
OPENAI_API_KEY=your_api_key_here
```

### Run the application

```bash
streamlit run app.py
```

## Project Structure

```text
ai-knee-surgery-recovery-assistant/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env
└── venv/
```

## Safety Disclaimer

This application is intended for educational and document exploration purposes only. It does not provide medical advice, diagnosis or treatment recommendations.

## Future Improvements

- Persistent vector database storage
- User authentication
- Conversation history
- Azure deployment
- Docker containerisation
- Citation highlighting
- Multi-user support