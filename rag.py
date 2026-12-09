from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import hashlib
import os
import dotenv
from openai import OpenAI

dotenv.load_dotenv()

client = OpenAI(
    api_key=os.getenv("Groq_api_key"),
    base_url="https://api.groq.com/openai/v1"
)
model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", encode_kwargs={'normalize_embeddings': True})

vectorstore = Chroma(
    embedding_function=model,
    collection_name="medical_data",
    persist_directory="./chroma_db",
    collection_metadata={"hnsw:space": "cosine"}
)

def llm(query, context):
    system_prompt = f'''You are a medical information assistant. Answer the user's question using ONLY
    the provided source documents below.

      Rules you must follow:
      1. Base your answer ONLY on the provided sources — do not use outside knowledge
      2. If the sources don't contain enough information to answer, say exactly: "I don't have enough information to answer
      this question."
      3. Cite sources using [Source N] notation whenever you use information from them
      4. If sources contradict each other, mention the contradiction
      5. Be concise — answer in 3-5 sentences unless the question requires more detail
      6. Never speculate or make assumptions beyond what the sources say

      Sources:
      {context}'''

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query}
    ]
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages,
        temperature=0.7
    )
    return response.choices[0].message.content.strip()

def get_hash_id(docs):
    return [
        hashlib.md5(doc.page_content.encode()).hexdigest() for doc in docs
        ]

def read_pdf_file(filename):
    docs = []
    reader = PdfReader(filename)
    for i, page in enumerate(reader.pages):
        doc = Document(page_content=page.extract_text() or '', metadata={"source": filename, "page": i+1})
        docs.append(doc)
    return docs


def main():
    docs = read_pdf_file("symptoms.pdf")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap  = 100,
    )
    chunks = splitter.split_documents(docs)
    ids = get_hash_id(chunks)
    vectorstore.add_documents(chunks, ids=ids)
    while True:
        user_input = input("Enter your query (or type 'q' to quit): ")
        if user_input.lower() == 'q':
            print("Exiting the program.")
            break
        parts = []
        retrieved_chunks = vectorstore.similarity_search_with_score(user_input, k=3)
        for i, (doc, score) in enumerate(retrieved_chunks):
            parts.append(f'[Source {i+1} | Page {doc.metadata.get("page", "?")} | Score: {score:.3f} \n {doc.page_content}] ')
        context = '\n\n----\n\n'.join(parts)
        print(llm(user_input, context))

if __name__ == "__main__":
    main()
