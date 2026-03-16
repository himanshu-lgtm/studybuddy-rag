import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

# Fix: Import from langchain_classic instead of langchain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain

def main():
    # 1. Load and Verify API Keys
    load_dotenv()
    gemini_key = os.getenv("GOOGLE_API_KEY")
    pinecone_key = os.getenv("PINECONE_API_KEY")

    if not gemini_key:
        print("❌ ERROR: GOOGLE_API_KEY not found in .env file!")
        return
    
    print("✅ System: Gemini API Key Loaded.")

    # 2. Initialize Embeddings (Must be 384 for your index)
    print("✅ System: Initializing Embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 3. Connect to Pinecone
    index_name = "studybuddy-index"
    vectorstore = PineconeVectorStore(
        index_name=index_name, 
        embedding=embeddings,
        pinecone_api_key=pinecone_key
    )

    # 4. Setup Gemini LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3
    )

    # 5. Define the Prompt (How the AI should behave)
    system_prompt = (
        "You are a helpful StudyBuddy AI. Use the following context "
        "from the student's PDF to answer the question. "
        "If the answer isn't in the context, say you don't know based on the notes."
        "\n\n"
        "{context}"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )

    # 6. Create the Retrieval Chain
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(vectorstore.as_retriever(), combine_docs_chain)

    # 7. Start Chatting
    print("\n--- StudyBuddy is Online (Type 'exit' to stop) ---")
    while True:
        user_input = input("\nYou: ")
        
        if user_input.lower() in ["exit", "quit", "bye"]:
            print("Goodbye! Happy studying.")
            break

        print("StudyBuddy is searching your notes...")
        
        # This executes the search + AI generation
        response = rag_chain.invoke({"input": user_input})
        
        print(f"\nAI: {response['answer']}")

if __name__ == "__main__":
    main()