import os
from dotenv import load_dotenv          # For reading the .env file

from langchain_community.document_loaders import TextLoader             # For changing knowledge document to a format that can be processed by LangChain
from langchain_text_splitters import RecursiveCharacterTextSplitter     # For chunking
from langchain_huggingface import HuggingFaceEmbeddings                 # For embedding
from langchain_community.vectorstores import FAISS                      # Vector database
from langchain_groq import ChatGroq                                     # Connect to Groq API
from langchain.chains import RetrievalQA                                # Orchestrator
from langchain.prompts import PromptTemplate                            # For reading and formatting the system_prompt.txt file

load_dotenv()

# **Flow of RAG** 
# Ask from customer/user
#     ↓
# Embedding to vektor
#     ↓
# FAISS search the most relevant document
#     ↓
# Relevant  document + Customer Inquiry send to Groq LLM
#     ↓
# LLM answering the question based on the document context
#     ↓
# Answer is displayed in Streamlit

# ── Configuration ────────────────────────────────────────────────────────

# Base for Oase Cafe menu 
DATA_PATH = "data/oase_menu.txt"

# Base for system prompt
SYSTEM_PROMPT_PATH = "system_prompt.txt"

# Embedding model: converts text into numerical vectors
# Using a multilingual model to understand Bahasa Indonesia
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# LLM model that will answer questions
LLM_MODEL = "llama-3.3-70b-versatile" # Highly recommended for general purpose, RAG, and complex reasoning

# Size of each text chunk (in characters)
CHUNK_SIZE = 900

# Overlap between chunks to maintain context continuity 
CHUNK_OVERLAP = 100

# Number of chunks retrieved for each question
TOP_K_RESULTS = 7


# ── Load System Prompt from File ───────────────────────────────────────

def load_system_prompt(path: str) -> str:
    """
    Reads the system_prompt.txt file and returns it as a string.
    
    """
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


SYSTEM_PROMPT_TEMPLATE = load_system_prompt(SYSTEM_PROMPT_PATH)


# ── Build Pipeline Function ──────────────────────────────────────────────

def build_rag_pipeline():
    """
    Builds a complete RAG pipeline from scratch.
    
    """
    # ------------------------------------------------------------------
    # STEP 1: LOAD (Read the product catalog file)
    # ------------------------------------------------------------------
    # Reads a text file and converts it into an object that can be processed by LangChain.
    loader = TextLoader(DATA_PATH, encoding="utf-8")
    documents = loader.load()

    # ------------------------------------------------------------------
    # STEP 2: CHUNK (Split the document into smaller pieces)
    # ------------------------------------------------------------------
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n---\n", "\n\n", "\n", " "]
    )
    chunks = splitter.split_documents(documents)

    # ------------------------------------------------------------------
    # STEP 3: EMBED (Convert text into numerical vectors)
    # ------------------------------------------------------------------
    # Embedding is the process of converting text into a sequence of
    # numbers (vectors) that represent the "meaning" of that text.
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    # ------------------------------------------------------------------
    # STEP 4: STORE (Save vectors to FAISS)
    # ------------------------------------------------------------------
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # ------------------------------------------------------------------
    # STEP 5: RETRIEVER (Set up the search mechanism)
    # ------------------------------------------------------------------
    # Receives the user's question,mconverts it into a vector, then 
    # searches for the most similar
    # chunks inside the FAISS vectorstore.
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K_RESULTS}
    )

    # ------------------------------------------------------------------
    # STEP 6: LLM (Initialize the language model via Groq)
    # ------------------------------------------------------------------
    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=0.3, #Use a low temperature for more deterministic responses
        api_key=os.getenv("GROQ_API_KEY")
    )

    # ------------------------------------------------------------------
    # STEP 7: PROMPT (Instruction template for the LLM)
    # ------------------------------------------------------------------
    prompt = PromptTemplate(
        template=SYSTEM_PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )

    # ------------------------------------------------------------------
    # STEP 8: CHAIN (Combine all components together)
    # ------------------------------------------------------------------
    # RetrievalQA combines the Retriever + LLM + Prompt into
    # a single pipeline that can directly receive questions.
    #
    # chain_type="stuff" = all retrieved chunks are directly
    # inserted into one prompt (suitable for a small number of chunks)
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )

    return chain, len(chunks)