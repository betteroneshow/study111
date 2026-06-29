import config_data as config
from langchain_chroma import Chroma





class VectorStoresService(object):
    def __init__(self,embedding):
        """

        :param embedding:嵌入模型的传入
        """
        self.embedding = embedding
        self.vector_store = Chroma(
            collection_name=config.collection_name,
            persist_directory=config.persist_directory,
            embedding_function=self.embedding
        )

    def get_retriever(self):
        """
        获取检索器，方便加入chain中

        """
        return self.vector_store.as_retriever(search_kwargs={"k":config.similarity_threshold})



if __name__=="__main__":
    from langchain_dashscope import DashScopeEmbeddings
    retriever=VectorStoresService(DashScopeEmbeddings(model="text-embedding-v4")).get_retriever()
    res=retriever.invoke("我的升高178，体重150斤，给我尺码推荐")
    print(res)