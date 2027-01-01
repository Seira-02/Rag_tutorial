"""RAG over local .pdf / .txt / .md files using LangChain and Gemini.

Setup:
    pip install langchain-core langchain-text-splitters langchain-google-genai pypdf
    export GOOGLE_API_KEY="your-key"

Run:
    python rag_gemini.py docs
"""

import sys
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def read_text(path):
    if path.suffix.lower() == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def load_documents(folder):
    return [
        Document(page_content=read_text(path), metadata={"source": path.name})
        for path in sorted(Path(folder).rglob("*"))
        if path.suffix.lower() in {".pdf", ".txt", ".md"}
    ]


def format_docs(docs):
    return "\n\n".join(f"[{d.metadata['source']}]\n{d.page_content}" for d in docs)


def build_chain(docs, embeddings, llm):
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    store = InMemoryVectorStore.from_documents(splitter.split_documents(docs), embeddings)
    retriever = store.as_retriever(search_kwargs={"k": 4})

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Answer using only the context below and name the source file. "
         "If the answer is not there, say you don't know.\n\n"
         "<context>\n{context}\n</context>"),
        ("human", "{question}"),
    ])

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "docs"
    docs = load_documents(folder)
    if not any(d.page_content.strip() for d in docs):
        sys.exit(f"No text found in .pdf, .txt or .md files under '{folder}'.")

    chain = build_chain(
        docs,
        GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"),
        ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite"),
    )
    print("Ready. Type 'exit' to quit.")

    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if question:
            print(chain.invoke(question))


if __name__ == "main":
    main()