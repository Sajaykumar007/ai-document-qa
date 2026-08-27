# =============================================================================
# AI Document Q&A Chatbot - Using RAG (Retrieval-Augmented Generation)
# Technologies: Streamlit, LangChain, FAISS, Groq (Free LLM), FastEmbed (Lightweight)
# =============================================================================

import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

# Load environment variables from .env file (API keys)
load_dotenv()

# =============================================================================
# 1. PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="AI Document Q&A",
    page_icon="📄",
    layout="wide"
)

st.title("📄 AI Document Q&A Chatbot")
st.markdown("Upload a PDF and ask professional questions. Powered by RAG + Groq LLM (Free!)")

# =============================================================================
# 2. SESSION STATE INITIALIZATION
# =============================================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

# =============================================================================
# 3. SIDEBAR - API KEY CHECK & PDF UPLOAD
# =============================================================================
with st.sidebar:
    st.header("⚙️ Settings & Upload")
    
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        st.error("⚠️ GROQ_API_KEY not found! Please add it to your .env file.")
        st.info("Get your free API key from: https://console.groq.com")
    else:
        st.success("✅ Groq API Key loaded successfully.")

    st.markdown("---")
    st.subheader("📁 Upload Document")
    uploaded_file = st.file_uploader("Upload a PDF document", type="pdf")

    if uploaded_file and not st.session_state.vectorstore:
        with st.spinner("📖 Processing PDF... Please wait."):
            try:
                reader = PdfReader(uploaded_file)
                text = ""
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text

                if not text.strip():
                    st.error("❌ Could not extract text. The PDF might be scanned/image-based.")
                else:
                    text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200,
                        length_function=len
                    )
                    chunks = text_splitter.split_text(text)
                    st.info(f"📝 Extracted {len(chunks)} text chunks.")

                    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
                    vectorstore = FAISS.from_texts(chunks, embeddings)
                    
                    st.session_state.vectorstore = vectorstore
                    st.success("✅ Document processed successfully!")
                    
            except Exception as e:
                st.error(f"❌ Error processing PDF: {e}")

    if st.session_state.vectorstore:
        st.markdown("---")
        if st.button("🔄 Upload New Document"):
            st.session_state.vectorstore = None
            st.session_state.messages = []
            st.rerun()

# =============================================================================
# 4. MAIN CHAT INTERFACE
# =============================================================================
if st.session_state.vectorstore:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander("🔍 View Retrieved Sources"):
                    for i, source in enumerate(msg["sources"]):
                        st.write(f"**Source {i+1}:**")
                        st.write(source.page_content[:300] + "...")

    if prompt := st.chat_input("Ask a professional question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking..."):
                try:
                    docs = st.session_state.vectorstore.similarity_search(prompt, k=3)
                    context = "\n\n".join([doc.page_content for doc in docs])

                    # Temperature 0.1 for strict, concise, and direct answers
                    llm = ChatGroq(
                        model="qwen/qwen3.6-27b",
                        temperature=0.1,  
                        groq_api_key=api_key
                    )
                    
                    # STRICT & CONCISE Prompt Template
                    template = """You are a highly Professional, Concise, and Direct AI Career Evaluator. Answer based *only* on the provided context.

STRICT INSTRUCTIONS:
1. PROFESSIONAL SCOPE ONLY: Answer ONLY questions related to professional topics (skills, experience, education, projects).
2. BE CONCISE & DIRECT: Give short, direct, and to-the-point answers. Do NOT add unnecessary pleasantries, long explanations, or phrases like "Let me know if you need more details". Just give the exact answer.
3. REJECT CASUAL QUESTIONS: If asked a casual/non-professional question, politely refuse: "I am designed to answer only professional questions related to the uploaded document." (Translate to the user's language).
4. LANGUAGE MATCH: Reply in the EXACT SAME LANGUAGE the user used (Tamil, Tanglish, or English).
5. NO HALLUCINATION: If the info is not in the context, say exactly: "I could not find this professional information in the uploaded document." (Translate if needed).

Context:
{context}

Question: {question}

Professional Answer:"""
                    
                    QA_CHAIN_PROMPT = PromptTemplate.from_template(template)
                    formatted_prompt = QA_CHAIN_PROMPT.format(context=context, question=prompt)

                    response = llm.invoke(formatted_prompt)
                    answer = response.content

                    fallback_phrases = ["could not find this", "don't know", "not mentioned", "not provided"]
                    if any(phrase in answer.lower() for phrase in fallback_phrases):
                        answer = "I could not find this professional information in the uploaded document."

                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": docs
                    })
                    
                except Exception as e:
                    st.error(f"❌ Error generating answer: {e}")
else:
    st.info("👈 Please upload a PDF document in the sidebar to start asking questions.")
    st.markdown("### 💡 Example Questions:")
    st.markdown("- What are the main technical skills?\n- Summarize the work experience\n- What is the educational background?")