import streamlit as st
import PyPDF2
import fitz
from PIL import Image

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="RAG PDF Chatbot", layout="wide")

# ── Session state ─────────────────────────────────────────────────────────────
if "chain" not in st.session_state:
    st.session_state.chain = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "source_documents" not in st.session_state:
    st.session_state.source_documents = []
if "processed_file" not in st.session_state:
    st.session_state.processed_file = None

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📄 Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF", type="pdf")

    if uploaded_file:
        st.success("PDF uploaded!")
        pdf_bytes = uploaded_file.read()
        pdf_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        num_pages = len(pdf_doc)

        st.subheader("Preview")
        page_num = st.number_input("Page", min_value=1, max_value=num_pages, value=1)
        page = pdf_doc.load_page(page_num - 1)
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        st.image(img, caption=f"Page {page_num} / {num_pages}", use_container_width=True)
        uploaded_file.seek(0)

# ── Main ──────────────────────────────────────────────────────────────────────
st.title("🤖 RAG PDF Chatbot")
st.caption("Upload a PDF on the left, then ask questions about it below.")

def process_pdf(file) -> str:
    reader = PyPDF2.PdfReader(file)
    return "".join(page.extract_text() or "" for page in reader.pages)

if uploaded_file is not None:
    if st.session_state.processed_file != uploaded_file.name:
        with st.spinner("⚙️ Processing PDF... this may take a minute"):
            uploaded_file.seek(0)
            text = process_pdf(uploaded_file)

            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            chunks = splitter.split_text(text)
            metadatas = [{"source": f"chunk_{i}"} for i in range(len(chunks))]

            embeddings = OllamaEmbeddings(model="nomic-embed-text")
            vectorstore = Chroma.from_texts(chunks, embeddings, metadatas=metadatas)

            memory = ConversationBufferMemory(
                memory_key="chat_history",
                output_key="answer",
                chat_memory=ChatMessageHistory(),
                return_messages=True,
            )

            st.session_state.chain = ConversationalRetrievalChain.from_llm(
                llm=ChatOllama(model="llama3.1", temperature=0.7),
                retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
                memory=memory,
                return_source_documents=True,
                chain_type="stuff",
            )

            st.session_state.chat_history = []
            st.session_state.source_documents = []
            st.session_state.processed_file = uploaded_file.name

        st.success("✅ Ready! Ask your questions below.")

# ── Chat history display ──────────────────────────────────────────────────────
for i, message in enumerate(st.session_state.chat_history):
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(message.content)
            msg_index = i // 2
            if msg_index < len(st.session_state.source_documents):
                with st.expander("📚 Sources"):
                    for j, doc in enumerate(st.session_state.source_documents[msg_index]):
                        st.caption(f"**Chunk {j+1}:** {doc.page_content[:200]}...")

# ── Chat input ────────────────────────────────────────────────────────────────
user_input = st.chat_input("Ask a question about your PDF...")

if user_input:
    if st.session_state.chain is None:
        st.warning("⚠️ Please upload a PDF first.")
    else:
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = st.session_state.chain.invoke({"question": user_input})
                answer = response["answer"]
                sources = response.get("source_documents", [])
            st.markdown(answer)
            with st.expander("📚 Sources"):
                for j, doc in enumerate(sources):
                    st.caption(f"**Chunk {j+1}:** {doc.page_content[:200]}...")

        st.session_state.chat_history.append(HumanMessage(content=user_input))
        st.session_state.chat_history.append(AIMessage(content=answer))
        st.session_state.source_documents.append(sources)