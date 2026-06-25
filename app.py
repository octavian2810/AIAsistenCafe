import streamlit as st
from rag_pipeline import build_rag_pipeline

#   Features included in the layout:
# - Sidebar with API key input, categories menu filter, knowledge base info, and session info
# - Topbar with bot name and RAG status
# - Chat history with different bubble styles for user and bot
# - Warning box that automatically appears when allergy-related questions are asked
# - Suggestion chips for quick questions
# - Input area with a send button
# - Clear chat button


st.set_page_config(
    page_title="Oase Cafe — Menu Advisor",
    page_icon="🌿",
    layout="wide"
)

# ── Custom CSS  ─────────────────────
st.markdown("""
<style>
    /* Background utama */
    .stApp {
        background-color: #F7FAF2;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #EEF5E6;
        border-right: 1px solid #D8E7C8;
    }

    /* Chat Input */
    .stChatInput input {
        background-color: #FFFFFF;
        border: 1px solid #CFE3BF;
        border-radius: 24px;
        color: #4F6F52;
    }

    /* Tombol */
    .stButton button {
        background-color: #A8D5A2;
        color: #2F4F2F;
        border: none;
        border-radius: 20px;
        transition: 0.3s;
    }

    .stButton button:hover {
        background-color: #95C88E;
        color: #FFFFFF;
    }

    /* Judul */
    h1, h2, h3 {
        color: #4F6F52;
    }

    /* Warning Box */
    .warning-box {
        background: #FFF7D6;
        border-left: 4px solid #F2D675;
        padding: 8px 12px;
        font-size: 13px;
        color: #6B5A1E;
        margin-top: 8px;
        border-radius: 8px;
    }

    /* Status Badge */
    .status-badge {
        display: inline-block;
        background: #F7E8A4;
        color: #5C4B00;
        font-size: 12px;
        padding: 4px 10px;
        border-radius: 20px;
        margin-top: 6px;
        font-weight: 500;
    }

    /* Info box Streamlit */
    [data-testid="stAlert"] {
        background-color: #F5F9EE;
        border: 1px solid #D8E7C8;
    }

    /* Checkbox */
    .stCheckbox label {
        color: #4F6F52;
    }

    /* Divider */
    hr {
        border-color: #D8E7C8;
    }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌿 Oase Cafe")
    st.caption("Menu Advisor powered by RAG + Groq")
    st.divider()

    # Categories menu filters
    st.markdown("#### Filter by category")
    filter_vegan      = st.checkbox("🌱 Vegan",             value=False)
    filter_vegetarian = st.checkbox("🥗 Vegetarian",        value=False)
    filter_diabetes   = st.checkbox("💙 Diabetic Friendly",  value=False)
    filter_gluten     = st.checkbox("🌾 Gluten Free",        value=False)
    filter_lactose    = st.checkbox("🥛 Lactose Free",       value=False)
    filter_nut        = st.checkbox("🥜 Nut Free",           value=False)
    filter_diet       = st.checkbox("🥦 Diet Friendly",      value=False)
    filter_budget     = st.checkbox("💰 Budget Friendly",   value=False)
    
    st.divider()

    # Knowledge base info
    
    st.markdown("#### Knowledge base")
    st.info("📄 data/oase_menu.txt\n\n menu items indexed")

    st.divider()

    # Session info
    st.markdown("#### Session info")
    st.markdown("**Model:** llama-3.3-70b-versatile")
    st.markdown("**Chunk size:** 600")
    st.markdown("**Top-K:** 7")
    if "messages" in st.session_state:
        st.markdown(f"**Messages:** {len(st.session_state.messages)}")

    st.divider()

    # Medical disclaimer
    st.caption(
        "⚠️ CafeBot provides general dietary and health guidance only. "
        "For medical advice, please consult your doctor."
    )

    st.divider()

    # Clear chat button
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.rag_chain = None
        st.rerun()

# ── Main area ─────────────────────────────────────────────
st.markdown("### 🤖 CafeBot — Your Menu Assistant")
st.caption("Ask me about our menu, dietary needs, allergens, or prices!")

# ── Build category filter context ─────────────────────────────
def build_filter_context():
    filters = []
    if filter_vegan:        filters.append("vegan")
    if filter_vegetarian:   filters.append("vegetarian")
    if filter_diabetes:     filters.append("diabetic friendly")
    if filter_gluten:       filters.append("gluten free")
    if filter_lactose:      filters.append("lactose free")
    if filter_nut:          filters.append("nut free")
    if filter_diet:         filters.append("diet friendly")
    if filter_budget:       filters.append("budget friendly")
    if filters:
        return f"Customer category preferences: {', '.join(filters)}. "
    return ""

# ── Init session state ────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "num_chunks" not in st.session_state:
    st.session_state.num_chunks = 0

# ── Load RAG pipeline (auto, uses .env) ──────────────────
if st.session_state.rag_chain is None:
    with st.spinner("Loading knowledge base..."):
        try:
            chain, num_chunks = build_rag_pipeline()
            st.session_state.rag_chain = chain
            st.session_state.num_chunks = num_chunks
            st.success(f"✅ Knowledge base loaded!")
        except Exception as e:
            st.error(f"❌ Error loading pipeline: {e}")
            st.stop()

# ── Welcome message ───────────────────────────────────────
if not st.session_state.messages:
    with st.chat_message("assistant", avatar="🌿"):
        st.markdown(
            "Hi there! Welcome to **Oase Cafe**! I'm CafeBot, your personal menu assistant. "
            "I can help you find the perfect food and drinks based on your diet, allergies, "
            "health goals, or budget. What are you in the mood for today? 😊"
        )

# ── Suggestion chips ──────────────────────────────────────
if not st.session_state.messages:
    st.markdown("**Quick questions:**")
    col1, col2, col3, col4, col5 = st.columns(5)
    suggestions = [
        ("🌱 Vegan menu",          "What vegan menu options do you have?"),
        ("☕ Drink recs",          "Recommend some drinks for me"),
        ("💙 For diabetics",       "What menu is suitable for diabetics?"),
        ("🍽️ Food & drink pair",  "Can you recommend a food and drink pairing for me?"),
        ("💰 Budget friendly",     "What are the most affordable items on the menu?"),
    ]
    for col, (label, prompt) in zip([col1, col2, col3, col4, col5], suggestions):
        if col.button(label, use_container_width=True):
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.rerun()

# ── Display chat history ──────────────────────────────────
for msg in st.session_state.messages:
    avatar = "🌿" if msg["role"] == "assistant" else "👤"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# ── Chat input ────────────────────────────────────────────
if prompt := st.chat_input("Ask about our menu, diet needs, allergens, or prices..."):

    if st.session_state.rag_chain is None:
        st.warning("⚠️ Pipeline not loaded yet. Please wait...")
        st.stop()

    # Append category filter context to query
    filter_context = build_filter_context()
    full_query = filter_context + prompt

    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    # Generate and show bot response
    with st.chat_message("assistant", avatar="🌿"):
        with st.spinner("Finding the best options for you..."):
            try:
                response = st.session_state.rag_chain.invoke({"query": full_query})
                answer = response["result"]
            except Exception as e:
                answer = f"❌ Sorry, something went wrong: {e}"

        st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})