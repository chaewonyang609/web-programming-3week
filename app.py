import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings

st.title("PDF RAG 챗봇")

# 최초 1회만 실행
@st.cache_resource
def load_rag():

    loader = PyPDFLoader("data/test.pdf")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    split_docs = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    db = Chroma.from_documents(
        split_docs,
        embeddings,
        persist_directory="./chroma_db"
    )

    retriever = db.as_retriever(search_kwargs={"k":3})

    llm = ChatOllama(
        model="deepseek-r1:7b"
    )

    return retriever, llm

retriever, llm = load_rag()

question = st.text_input("질문 입력")

if st.button("질문하기"):

    docs = retriever.invoke(question)

    context = "\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
다음 문서를 참고해서 답변해라.

문서:
{context}

질문:
{question}
"""

    response = llm.invoke(prompt)

    st.write(response.content)