"""
app.py - Streamlit Frontend for RBI NBFC Chatbot
Run with: streamlit run app.py
"""

import streamlit as st
import uuid
from datetime import datetime
from backend import initialize_chatbot, stream_chatbot, conversation_manager

# ==================== Page Configuration ====================

st.set_page_config(
    page_title="RBI NBFC Assistant",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .stButton>button {
        width: 100%;
    }
    .sidebar-thread {
        padding: 0.5rem;
        margin: 0.25rem 0;
        border-radius: 0.25rem;
        background-color: #f0f2f6;
    }
</style>
""", unsafe_allow_html=True)


# ==================== Utility Functions ====================

def generate_thread_id() -> str:
    """Generate unique thread ID"""
    return str(uuid.uuid4())


def format_timestamp() -> str:
    """Get formatted timestamp"""
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def reset_chat():
    """Reset chat and create new thread"""
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    st.session_state['message_history'] = []
    add_thread(thread_id)
    st.rerun()


def add_thread(thread_id: str):
    """Add new thread to session"""
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append({
            'id': thread_id,
            'created': format_timestamp(),
            'preview': 'New conversation'
        })


def load_conversation(thread_id: str):
    """Load conversation from backend"""
    messages = conversation_manager.get_conversation(thread_id)
    st.session_state['message_history'] = messages
    st.session_state['thread_id'] = thread_id


def update_thread_preview(thread_id: str, first_message: str):
    """Update thread preview with first user message"""
    for thread in st.session_state['chat_threads']:
        if thread['id'] == thread_id:
            thread['preview'] = first_message[:50] + ('...' if len(first_message) > 50 else '')
            break


# ==================== Session State Initialization ====================

# Initialize chatbot (only once)
if 'chatbot_initialized' not in st.session_state:
    with st.spinner('🔄 Loading RBI NBFC document and initializing chatbot...'):
        try:
            initialize_chatbot()
            st.session_state['chatbot_initialized'] = True
            st.session_state['initialization_error'] = None
        except Exception as e:
            st.session_state['chatbot_initialized'] = False
            st.session_state['initialization_error'] = str(e)

# Initialize session variables
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = []

# Add initial thread if not exists
if not st.session_state['chat_threads']:
    add_thread(st.session_state['thread_id'])


# ==================== Sidebar UI ====================

with st.sidebar:
    st.markdown("### 🏦 RBI NBFC Assistant")
    st.markdown("---")
    
    # New Chat Button
    if st.button('➕ New Chat', type="primary", use_container_width=True):
        reset_chat()
    
    st.markdown("---")
    
    # Conversation History
    st.markdown("### 💬 My Conversations")
    
    if st.session_state['chat_threads']:
        # Display threads in reverse order (newest first)
        for thread in reversed(st.session_state['chat_threads']):
            thread_id = thread['id']
            preview = thread['preview']
            created = thread['created']
            
            # Highlight current thread
            is_current = thread_id == st.session_state['thread_id']
            button_type = "primary" if is_current else "secondary"
            
            col1, col2 = st.columns([4, 1])
            
            with col1:
                if st.button(
                    f"💭 {preview}",
                    key=f"thread_{thread_id}",
                    type=button_type,
                    use_container_width=True
                ):
                    load_conversation(thread_id)
                    st.rerun()
            
            with col2:
                if st.button("🗑️", key=f"delete_{thread_id}", use_container_width=True):
                    # Remove thread
                    st.session_state['chat_threads'] = [
                        t for t in st.session_state['chat_threads'] 
                        if t['id'] != thread_id
                    ]
                    conversation_manager.clear_conversation(thread_id)
                    
                    # If deleted current thread, create new one
                    if thread_id == st.session_state['thread_id']:
                        reset_chat()
                    else:
                        st.rerun()
            
            st.caption(f"📅 {created}")
            st.markdown("---")
    else:
        st.info("No conversations yet. Start chatting!")
    
    # Settings
    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    
    with st.expander("ℹ️ About"):
        st.markdown("""
        **RBI NBFC Assistant**
        
        This chatbot answers questions about RBI's Master Direction 
        on Non-Banking Financial Companies (NBFCs).
        
        **Features:**
        - 📄 Context-aware responses
        - 💾 Conversation history
        - 🔍 Document retrieval
        - ⚡ Powered by Gemini AI
        """)
    
    with st.expander("📊 Debug Info"):
        st.json({
            "Current Thread": st.session_state['thread_id'][:8] + "...",
            "Total Threads": len(st.session_state['chat_threads']),
            "Messages in Thread": len(st.session_state['message_history']),
            "Chatbot Ready": st.session_state['chatbot_initialized']
        })


# ==================== Main UI ====================

# Header
st.markdown('<p class="main-header">🏦 RBI NBFC Assistant</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Ask me anything about RBI Master Direction on Non-Banking Financial Companies</p>',
    unsafe_allow_html=True
)

# Check initialization
if not st.session_state['chatbot_initialized']:
    st.error(f"❌ Failed to initialize chatbot: {st.session_state['initialization_error']}")
    st.info("Please check if the PDF file exists and your API keys are configured correctly.")
    st.stop()

# Success message (only show briefly)
if st.session_state['chatbot_initialized'] and not st.session_state['message_history']:
    st.success("✅ Chatbot ready! Ask your first question below.")

st.markdown("---")

# Display conversation history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.markdown(message['content'])

# Chat input
user_input = st.chat_input('Ask a question about RBI NBFC regulations...')

if user_input:
    # Update thread preview with first message
    if len(st.session_state['message_history']) == 0:
        update_thread_preview(st.session_state['thread_id'], user_input)
    
    # Add user message to history
    st.session_state['message_history'].append({
        'role': 'user',
        'content': user_input
    })
    
    # Save to backend
    conversation_manager.add_message(
        st.session_state['thread_id'],
        'user',
        user_input
    )
    
    # Display user message
    with st.chat_message('user'):
        st.markdown(user_input)
    
    # Generate and display assistant response
    with st.chat_message('assistant'):
        message_placeholder = st.empty()
        full_response = ""
        
        try:
            # Stream response
            for chunk in stream_chatbot(user_input):
                full_response += chunk
                message_placeholder.markdown(full_response + "▌")
            
            message_placeholder.markdown(full_response)
            
        except Exception as e:
            error_msg = f"❌ Error: {str(e)}"
            message_placeholder.error(error_msg)
            full_response = error_msg
    
    # Add assistant response to history
    st.session_state['message_history'].append({
        'role': 'assistant',
        'content': full_response
    })
    
    # Save to backend
    conversation_manager.add_message(
        st.session_state['thread_id'],
        'assistant',
        full_response
    )
    
    st.rerun()


# ==================== Suggested Questions ====================

if not st.session_state['message_history']:
    st.markdown("---")
    st.markdown("### 💡 Suggested Questions")
    
    suggested_questions = [
        "What is an NBFC?",
        "What are the capital requirements for NBFCs?",
        "What are the different categories of NBFCs?",
        "What is the fair practices code for NBFCs?",
        "What are the prudential norms for NBFCs?"
    ]
    
    cols = st.columns(2)
    for idx, question in enumerate(suggested_questions):
        with cols[idx % 2]:
            if st.button(f"💭 {question}", key=f"suggest_{idx}", use_container_width=True):
                # Simulate user input
                st.session_state['message_history'].append({
                    'role': 'user',
                    'content': question
                })
                conversation_manager.add_message(
                    st.session_state['thread_id'],
                    'user',
                    question
                )
                st.rerun()


# Footer
st.markdown("---")
st.markdown(
    '<p style="text-align: center; color: #666; font-size: 0.9rem;">'
    '⚠️ This chatbot provides information from RBI documents. '
    'Always verify critical information from official sources.'
    '</p>',
    unsafe_allow_html=True
)
