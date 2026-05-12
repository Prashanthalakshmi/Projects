import streamlit as st # type: ignore
from chatbot import get_bot_response

st.set_page_config(page_title="Diabetes Nutrition Chatbot", layout="wide")

st.title("🩺 Diabetes Nutrition Chatbot")
st.caption("Ask questions about diabetes nutrition")

# Session state setup

if "all_chats" not in st.session_state:
    st.session_state.all_chats = [
        {
            "title": "New Chat",
            "messages": [],
            "last_topic": None
        }
    ]

if "current_chat_index" not in st.session_state:
    st.session_state.current_chat_index = 0


# Sidebar

st.sidebar.title("Previous Chats")

if st.sidebar.button("➕ New Chat"):
    st.session_state.all_chats.insert(0, {
        "title": "New Chat",
        "messages": [],
        "last_topic": None
    })
    st.session_state.current_chat_index = 0
    st.rerun()

# Show all chats in sidebar
for i, chat in enumerate(st.session_state.all_chats):
    chat_title = chat["title"]
    if st.sidebar.button(chat_title, key=f"chat_{i}"):
        st.session_state.current_chat_index = i
        st.rerun()


# Current chat

current_chat = st.session_state.all_chats[st.session_state.current_chat_index]

# Show current chat messages
for message in current_chat["messages"]:
    with st.chat_message(message["role"]):
        st.write(message["content"])


# Chat input

user_input = st.chat_input("Ask a question about diabetes...")

if user_input:
    current_chat["messages"].append({"role": "user", "content": user_input})

    # Set title from first user message
    if current_chat["title"] == "New Chat":
        current_chat["title"] = user_input[:30] + ("..." if len(user_input) > 30 else "")

    with st.chat_message("user"):
        st.write(user_input)

    bot_reply, updated_topic = get_bot_response(user_input, current_chat["last_topic"])
    current_chat["last_topic"] = updated_topic

    current_chat["messages"].append({"role": "assistant", "content": bot_reply})

    with st.chat_message("assistant"):
        st.write(bot_reply)