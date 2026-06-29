import streamlit as st
#当web页面元素发生变化，代码会重新执行
from knowledge_base import KnowledgeBaseService
st.title("知识库更新服务")

uploaded_file = st.file_uploader(
    "上传文件",
    type=['txt'],
    accept_multiple_files=False,#是否接受多个文件
)

#session_state 用于存储用户交互状态，如文件上传次数,本质是一个字典
if "service" not in st.session_state:
    st.session_state["service"]=KnowledgeBaseService()

if uploaded_file is not None:
    file_name=uploaded_file.name
    file_type = uploaded_file.type
    file_size = uploaded_file.size/1024
    st.subheader(f"文件名：{file_name}")
    st.write(f"文件类型：{file_type}")
    st.write(f"文件大小：{file_size:.2f}KB")
    file_content = uploaded_file.getvalue().decode("utf-8")
    with st.spinner("上传中..."):
        result=st.session_state["service"].upload_by_str(file_content,file_name)
        st.write(result)


