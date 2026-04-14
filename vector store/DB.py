# from langchain_huggingface import HuggingFaceEmbeddings

# embedding = HuggingFaceEmbeddings(
#   model_name = "sentence-transformers/all-MiniLM-l6-v2"
# )

# texts = [
#   "Hello this is Akarsh Vyas",
#   "Hello your name is Youtube",
#   "And you all are very beautiful"
# ]

# vector = embedding.embed_documents(texts)

# print(vector)

from dotenv import load_dotenv
from langchain_core.documents import Document # Fixed import
from langchain_mistralai import MistralAIEmbeddings
from langchain_chroma import Chroma # Optimized partner package

load_dotenv()

# Create a list of Document objects
docs = [
  Document(page_content="Python is widely used in Artificial Intelligence", metadata={"source": "AI_book"}),
  Document(page_content="Pandas is used for data analysis in Python", metadata={"source": "DataScience_book"}),
  Document(page_content="Neural networks are used in deep learning", metadata={"source": "DL_book"})
]

# Initialize the embedding model
embedding_model = MistralAIEmbeddings(
    model="mistral-embed",
)

# Initialize Chroma and add documents
vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory="./chroma_db" # Added ./ for local path clarity
)

# print("Vectorstore created and persisted successfully!")

result = vectorstore.similarity_search("What is used for data analysis?", k=2)

for r in result:
  print(r.page_content)
  print(r.metadata)

retriever = vectorstore.as_retriever()

docs = retriever.invoke("Explain deep learning")

for d in docs:
  print(d.page_content)