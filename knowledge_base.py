"""
知识库
"""
import os

from datetime import datetime
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
import config_data as config
import hashlib
from langchain_community.embeddings import DashScopeEmbeddings

def check_md5(md5_str):
    """
    检查传入的md5字符串是否被处理过
    :return:
    """
    if not os.path.exists(config.md5_path):
        open(config.md5_path,"w",encoding="utf-8").close()
        return False
    else:
        for line in open(config.md5_path,"r",encoding="utf-8").readlines():
            line = line.strip()
            if md5_str == line:
                return True
        return False


def save_md5(md5_str):
    """
    保存传入的md5字符串
    :return:
    """
    with open(config.md5_path,"a",encoding="utf-8") as f:
        f.write(md5_str+"\n")

def get_string_md5(str):
    """
    获取传入的字符串的md5值
    :return:
    """
    return hashlib.md5(str.encode("utf-8")).hexdigest()


class KnowledgeBaseService(object):
    def __init__(self):
        os.makedirs(config.persist_directory,exist_ok=True)
        self.chroma=Chroma(
            collection_name=config.collection_name,
            embedding_function=DashScopeEmbeddings(
                model="text-embedding-v4",
                dashscope_api_key=os.environ.get("DASHSCOPE_API_KEY", "your-api-key-here")
            ),
            persist_directory=config.persist_directory,  #数据库本地存储文件夹

        ) # 初始化chroma数据库
        self.splitter=RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,  #切割后文本最大长度
            chunk_overlap=config.chunk_overlap,  #连续文本之间的重叠长度
            separators=config.separators,  #分隔符
            length_function=len,  #计算文本长度的函数
        ) # 初始化分词器


    def upload_by_str(self,data,file_name):
        """
        上传字符串进行向量化传到知识库
        :param data:
        :param file_name:
        :return:
        """
        md5=get_string_md5(data)
        if check_md5(md5):
            return "内容已存在"
        if len(data) > config.max_split_char_number:
           knowledge_chunks:list[str]=self.splitter.split_text(data)
        else:
            knowledge_chunks=[data]


        metadata={
            "source":file_name,
            "create_time":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "operater":"小黄",
        }
        self.chroma.add_texts(
            knowledge_chunks,
            metadatas=[metadata for _ in knowledge_chunks] # 每个chunk的metadata都是一致的



        )
        save_md5(md5)
        return "上传成功"



