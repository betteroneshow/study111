import streamlit as st
from rag import RAGService
from file_history_store import FileChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage
import uuid

st.set_page_config(page_title="RAG 智能问答", page_icon="🤖")
st.title("🤖 RAG 智能问答系统")



@st.cache_resource
def get_rag_service():
    return RAGService()


rag_service = get_rag_service()


with st.sidebar:
    st.header("⚙️ 会话设置")

    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())[:8]

    session_id = st.text_input("会话 ID", value=st.session_state.session_id)
    if session_id != st.session_state.session_id:
        st.session_state.session_id = session_id
        st.session_state.messages = []
        st.rerun()

    st.divider()

    if st.button("🗑️ 清除历史记录", use_container_width=True):
        FileChatMessageHistory(
            session_id=st.session_state.session_id,
            storage_path="./chat_history"
        ).clear()
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("嵌入模型: text-embedding-v4")
    st.caption("对话模型: qwen3-max")


def load_history_messages(session_id):
    try:
        history = FileChatMessageHistory(
            session_id=session_id,
            storage_path="./chat_history"
        )
        messages = []
        for msg in history.messages:
            if isinstance(msg, HumanMessage):
                messages.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                messages.append({"role": "assistant", "content": msg.content})
        return messages
    except Exception:
        return []


if "messages" not in st.session_state:
    st.session_state.messages = load_history_messages(st.session_state.session_id)


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


if prompt := st.chat_input("请输入您的问题..."):

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("思考中..."):
            try:
                config = {"configurable": {"session_id": st.session_state.session_id}}
                response = rag_service.chain.invoke(
                    {"question": prompt}, config
                )
                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
            except Exception as e:
                st.error(f"出错了: {str(e)}")