import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

# 1. Load environment variables from .env file
load_dotenv()

def main():
    # 2. Load the PDF
    print("--- Loading PDF ---")
    loader = PyPDFLoader("data/python.pdf") # Change this to your file name
    data = loader.load()

    # 3. Split text into chunks
    # We use 1000 characters with a small overlap so context isn't lost between chunks
    print("--- Splitting text ---")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = text_splitter.split_documents(data)

    # 4. Initialize Free Embeddings (384 dimensions)
    print("--- Initializing Embeddings ---")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 5. Upload to Pinecone
    index_name = "studybuddy-index" # Make sure this matches your index name exactly
    print(f"--- Uploading {len(docs)} chunks to Pinecone ---")
    
    vectorstore = PineconeVectorStore.from_documents(
        docs, 
        embeddings, 
        index_name=index_name
    )

    print("--- Success! Your data is now in Pinecone ---")

if __name__ == "__main__":
    main()