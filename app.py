import streamlit as st
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain

# --- 1. Page Config ---
st.set_page_config(page_title="StudyBuddy AI", page_icon="📚")
st.title("📚 StudyBuddy: Your AI Tutor")
st.markdown("Ask questions based on your uploaded course materials.")

# --- 2. Initialization & Secrets ---
load_dotenv()

@st.cache_resource # Keeps the models in memory
def init_rag():
    # Initialize Embeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Connect to Pinecone
    vectorstore = PineconeVectorStore(
        index_name="studybuddy-index", 
        embedding=embeddings
    )
    
    # Initialize Gemini 2.5
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", 
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.3
    )
    
    return vectorstore, llm

# Load the resources once
vectorstore, llm = init_rag()

# --- 3. Define the Prompt Template ---
system_prompt = (
    "You are a helpful StudyBuddy AI. Use the following context "
    "from the student's PDF to answer the question. "
    "If the answer isn't in the context, say you don't know based on the notes."
    "\n\n"
    "{context}"
)

qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)

# --- 4. Chat History Setup ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display existing chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- 5. Chat Input & RAG Logic ---
if prompt := st.chat_input("What would you like to know from your notes?"):
    # Add user message to UI
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate Response
    with st.chat_message("assistant"):
        with st.spinner("Searching your PDFs..."):
            try:
                # Setup the Chain
                combine_docs_chain = create_stuff_documents_chain(llm, qa_prompt)
                rag_chain = create_retrieval_chain(vectorstore.as_retriever(), combine_docs_chain)
                
                # Get the Response
                response = rag_chain.invoke({"input": prompt})
                answer = response["answer"]
                source_docs = response["context"]

                # Display Answer
                st.markdown(answer)

                # Display Citations
                if source_docs:
                    with st.expander("📍 View Sources from PDF"):
                        for i, doc in enumerate(source_docs):
                            page_num = doc.metadata.get("page", "Unknown")
                            st.write(f"**Source {i+1} (Page {page_num}):**")
                            st.caption(f"{doc.page_content[:200]}...") 
                
                # Save to history
                st.session_state.messages.append({"role": "assistant", "content": answer})
                
            except Exception as e:
                st.error(f"An error occurred: {e}")