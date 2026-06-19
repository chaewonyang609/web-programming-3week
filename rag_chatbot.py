from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings


loader = PyPDFLoader("data/test.pdf")
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

split_docs = text_splitter.split_documents(docs)


embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


vectorstore = Chroma.from_documents(
    documents=split_docs,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

llm = ChatOllama(
    model="deepseek-r1:7b",
    temperature=0
)

print("RAG 챗봇 시작 (종료: exit)")

while True:
    question = input("\n질문: ")

    if question.lower() == "exit":
        break

    docs = retriever.invoke(question)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
다음 문서를 참고해서 답변해라.

문서:
{context}

질문:
{question}

답변:
"""

    response = llm.invoke(prompt)

    print("\n답변:")
    print(response.content)