from langchain_core.documents import Document
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableAssign, RunnablePassthrough, RunnableWithMessageHistory, RunnableLambda
from langchain_community.embeddings import DashScopeEmbeddings as _DashScopeEmbeddings
from langchain_community.embeddings.dashscope import embed_with_retry
from typing import List

from file_history_store import get_history
from vector_stores import VectorStoresService

import config_data as config


class DashScopeEmbeddings(_DashScopeEmbeddings):
    """修复版 DashScopeEmbeddings，解决 embed_query 中 input.texts 必须为数组的问题。"""

    def embed_query(self, text: str) -> List[float]:
        if isinstance(text, HumanMessage):
            text = text.content
        embedding = embed_with_retry(
            self, input=[text], text_type="query", model=self.model
        )[0]["embedding"]
        return embedding





class RAGService(object):
    def __init__(self):
        self.vector_service=VectorStoresService(
            embedding=DashScopeEmbeddings(model=config.embedding_model_name)
        )
        self.prompt_service= ChatPromptTemplate.from_messages(
            [
                ("system","请以我的参考资料为主，简洁和专业的回答客户所提出的问题。参考资料：{references}"),
                ("system","并且我提供用户的会话历史记录，历史记录如下"),
                MessagesPlaceholder("history"),
                ("user","请回答客户的问题：{question}")
            ]

                   )
        self.chat_model=ChatTongyi(model=config.chat_model_name)
        self.chain=self.get_chain()

    def get_chain(self):
        """
        获取chain，方便加入pipeline中
        """
        retriever=self.vector_service.get_retriever()

        def format_documents(docs:list[Document]):
            if not docs:
                return "无参考资料"
            formatted_str=""
            for doc in docs:
                formatted_str+=f"文档片段：{doc.page_content}\n文档元数据：{doc.metadata}\n"
            return formatted_str

        def _extract_text(question):
            """安全提取字符串，兼容 str、HumanMessage、[HumanMessage] 等类型。"""
            if isinstance(question, HumanMessage):
                return question.content
            if isinstance(question, list) and len(question) > 0:
                first = question[0]
                return first.content if isinstance(first, HumanMessage) else str(first)
            return question

        def format_for_retriever(value):
            return _extract_text(value["question"])

        def format_for_prompt(value):
            new_value={}
            new_value["question"]=_extract_text(value["question"]["question"])
            new_value["history"]=value["question"]["history"]
            new_value["references"]=value["references"]
            return new_value


        chain=(
            {
                "question":RunnablePassthrough(),
                "references":RunnableLambda(format_for_retriever)|retriever|format_documents # 检索器|格式化函数


            }|RunnableLambda(format_for_prompt)|self.prompt_service |self.chat_model | StrOutputParser()

        )
        conversation_chain=RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key="question",
            history_messages_key="history",

        )
        return conversation_chain

if __name__=="__main__":
    #session_id 配置
    session_config={
        "configurable":{
            "session_id":"user1"
        }
    }
    service=RAGService().chain.invoke({"question":"升高173"},session_config)

    print(service)