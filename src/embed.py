"""
嵌入与向量引擎模块

提供:
- TextVector 类: 本地 BERT 模型 / API 向量化
- FAISS 索引构建与向量搜索
"""
import os
import json
import traceback
import numpy as np
import torch
import torch.nn.functional as F
import faiss
from torch import cosine_similarity
from functional import seq
from transformers import AutoTokenizer, AutoModel
from openai import OpenAI
from config import Config
from src.text import clean_text

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# ══════════════════════════════════════════════════════
# TextVector — 文本向量化（本地模型 / API 双模式）
# ══════════════════════════════════════════════════════
class TextVector:
    def __init__(self, cfg):
        self.bert_path = cfg.bert_path
        self.use_api = getattr(cfg, 'use_api', True)
        self.api_key = getattr(cfg, 'api_key', "sk-xxx")
        self.base_url = getattr(cfg, 'base_url', "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.model_name = getattr(cfg, 'model_name', "text-embedding-v3")
        self.dimensions = getattr(cfg, 'dimensions', 1024)
        self.batch_size = getattr(cfg, 'batch_size', 10)

        if not self.use_api:
            self.load_model()

    def load_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.bert_path)# 加载分词器
        self.model = AutoModel.from_pretrained(self.bert_path)# BERT 主干模型

    def mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output[0]
        '''
        attention_mask 是 HuggingFace 的 AutoTokenizer 自动生成的。当调用 tokenizer(..., padding=True, return_tensors='pt') 时，它返回一个字典，其中包含三个键：                                                                          
                                                                                                                                                                                                                                    
        ┌────────────────┬────────────────────────────────────────────────────┐                                                                                                                                                           
        │       键       │                        含义                         │                                                                                                                                                           
        ├────────────────┼────────────────────────────────────────────────────┤                                                                                                                                                           
        │ input_ids      │ 文本中每个 token 对应的数字 ID                         │                                                                                                                                                           
        ├────────────────┼────────────────────────────────────────────────────┤                                                                                                                                                           
        │ token_type_ids │ 句子分段标记（BERT 双句任务用）                         │                                                                                                                                                           
        ├────────────────┼────────────────────────────────────────────────────┤                                                                                                                                                           
        │ attention_mask │ 标记哪些位置是真实 token（1），哪些是 padding（0）        │                                                                                                                                                            
        └────────────────┴────────────────────────────────────────────────────┘                                                                            
        '''
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
            input_mask_expanded.sum(1), min=1e-9)

    # 向量化
    def get_vec(self, sentences):
        # 使用在线大模型
        if self.use_api:
            return self.get_vec_api(sentences)
        # 使用传统Bert模型
        # truncation=True 截断 句子长度超过模型最大上下文长度（BERT 默认 512 Token）时，从尾部截断超长部分，避免报错。
        # return_tensors='pt' pt：返回 PyTorch 张量（Tensor），适配你的 torch 模型
        encoded_input = self.tokenizer(sentences, padding=True, truncation=True, return_tensors='pt')
        with torch.no_grad():
            model_output = self.model(**encoded_input)
        sentence_embeddings = self.mean_pooling(model_output, encoded_input['attention_mask'])
        return sentence_embeddings.data.cpu().numpy().tolist()

    # 调用 OpenAI 风格 Embedding 接口实现远程向量化
    def get_vec_api(self, query, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        if not query:
            return []

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        if isinstance(query, str):
            query = [query]
        query = [q for q in query if q and isinstance(q, str) and q.strip()]
        if not query:
            return []

        all_vectors = []
        retry_count = 0
        max_retries = 2
        # 调用接口失败自动重试，最多两次
        while retry_count <= max_retries and not all_vectors:
            try:
                for i in range(0, len(query), batch_size):
                    batch = query[i:i + batch_size]
                    try:
                        completion = client.embeddings.create(
                            model=self.model_name, input=batch,
                            dimensions=self.dimensions, encoding_format="float")
                        all_vectors.extend([e.embedding for e in completion.data])
                    except Exception as e:
                        print(f"向量化批次 {i//batch_size + 1} 失败：{str(e)}")
                        continue
                if all_vectors:
                    break
                else:
                    retry_count += 1
                    print(f"未获取到任何向量，第 {retry_count} 次重试...")
            except Exception as e:
                print(f"向量化过程中发生错误：{str(e)}")
                retry_count += 1

        if not all_vectors and self.dimensions > 0:
            return np.zeros((0, self.dimensions))
        return all_vectors

    # 按批次拆分向量化请求（控制单次调用数量，防接口超限）
    def get_vec_batch(self, data, bs=None):
        if bs is None:
            bs = self.batch_size
        if self.use_api:
            vectors = self.get_vec_api(data, bs)
            return torch.tensor(np.array(vectors)) if len(vectors) > 0 else torch.tensor(np.array([]))
        data = seq(data).grouped(bs)
        all_vectors = []
        for batch in data:
            vecs = self.get_vec(batch)
            all_vectors.extend(vecs)
        return torch.tensor(np.array(all_vectors))

    # 计算余弦相似度
    def vector_similarity(self, vectors):
        if vectors.size(0) <= 1:
            return []
        if len(vectors.shape) < 2:
            return []
        vectors = F.normalize(vectors, p=2, dim=1)
        sim = cosine_similarity(vectors[0, :], vectors[1:, :])
        return sim.data.cpu().numpy().tolist()


# 模块级便捷函数
cfg = Config()
tv = TextVector(cfg)
get_vector = tv.get_vec_batch
get_sim = tv.vector_similarity

# ══════════════════════════════════════════════════════
# API 向量化 + FAISS 索引
# ══════════════════════════════════════════════════════
def vectorize_query(query, model_name=Config.model_name, batch_size=Config.batch_size) -> np.ndarray:
    """向量化查询文本"""
    embedding_client = OpenAI(api_key=Config.api_key, base_url=Config.base_url)
    if not query:
        return np.array([])
    if isinstance(query, str):# 单个字符串转为列表，后续批量逻辑统一处理
        query = [query]
    # 过滤掉无效字符
    valid_queries = []
    for q in query:
        # 过滤空值、非字符串类型
        if not q or not isinstance(q, str):
            continue
        clean_q = clean_text(q)
        # 清洗后为空则丢弃
        if not clean_q:
            continue
        # 单条文本限制最大 8000 字符，超长截断
        if len(clean_q) > 8000:
            clean_q = clean_q[:8000]
        valid_queries.append(clean_q)
    # 全部文本被过滤 / 清空，返回空数组
    if not valid_queries:
        return np.array([])
    # 分批次向量化
    all_vectors = []
    for i in range(0, len(valid_queries), batch_size):
        batch = valid_queries[i:i + batch_size]
        try:
            completion = embedding_client.embeddings.create(
                model=model_name, input=batch,
                dimensions=Config.dimensions, encoding_format="float")
            all_vectors.extend([e.embedding for e in completion.data])
        except Exception as e:
            print(f"向量化批次 {i//batch_size + 1} 失败：{str(e)}")
            if i == 0:
                return np.array([])
            break
    return np.array(all_vectors) if all_vectors else np.array([])

'''
faiss:
数据多 → IndexIVFFlat 倒排暴力索引
    训练 train
        用全量向量做K-Means 聚类，生成 nlist 个聚类中心（桶）。
        每个向量会被分到最近一个桶里。
    检索 search
        查询向量先匹配最近的 nprobe 个聚类桶
        只在这几个桶内部暴力检索
        跳过绝大部分不相关向量 → 速度大幅提升
数据少 → IndexFlatIP 查询向量和全库每一条向量计算内积，逐条对比
'''
def build_faiss_index(vector_file: str, index_path: str, metadata_path: str) -> bool:
    with open(vector_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if not data:
        raise ValueError("向量数据为空")

    valid_data = [item for item in data if 'vector' in item and item['vector']]
    if not valid_data:
        raise ValueError("没有找到任何有效的向量数据")
    # faiss只能处理浮点型
    vectors = np.array([item['vector'] for item in valid_data], dtype=np.float32)
    dim = vectors.shape[1]
    n_vectors = vectors.shape[0]
    print(f"构建索引: {n_vectors} 个向量，维度: {dim}")
    # 数据多 → IndexIVFFlat 倒排暴力索引
    nlist = min(n_vectors // 39, 128) if n_vectors // 39 >= 1 else 1
    if nlist >= 1 and n_vectors >= nlist * 39:
        print(f"使用 IndexIVFFlat，nlist={nlist}")
        index = faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, nlist)
        if not index.is_trained:
            index.train(vectors)
    # 数据少 → IndexFlatIP 查询向量和全库每一条向量计算内积，逐条对比
    else:
        print("使用 IndexFlatIP")
        index = faiss.IndexFlatIP(dim)
    # 灌入向量
    index.add(vectors)
    # 保存到本地文件
    faiss.write_index(index, index_path)
    # 保存原数据
    metadata = [{'id': item['id'], 'chunk': item['chunk'], 'method': item['method']}
                for item in valid_data]
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=4)
    return True


def vectorize_file(data_list: list, output_file_path: str, field_name="chunk"):
    if not data_list:
        with open(output_file_path, 'w', encoding='utf-8') as f:
            json.dump([], f, ensure_ascii=False, indent=4)
        return

    valid_data, valid_texts = [], []
    for data in data_list:
        text = data.get(field_name, "")
        if text and 1 <= len(text) <= 8000:# 场景1：文本合法（非空 + 长度 1~8000）
            valid_data.append(data)
            valid_texts.append(text)
        elif len(text) > 8000:
            data[field_name] = text[:8000] # 场景2：文本超长，截断到 8000 字符
            valid_data.append(data)
            valid_texts.append(text[:8000])

    if not valid_texts:
        with open(output_file_path, 'w', encoding='utf-8') as f:
            json.dump([], f, ensure_ascii=False, indent=4)
        return

    vectors = vectorize_query(valid_texts)
    if vectors.size == 0 or len(vectors) != len(valid_data):
        with open(output_file_path, 'w', encoding='utf-8') as f:
            json.dump(valid_data, f, ensure_ascii=False, indent=4)
        return
    # 向量回填 + 写入文件
    for data, vector in zip(valid_data, vectors):
        data['vector'] = vector.tolist()
    with open(output_file_path, 'w', encoding='utf-8') as f:
        json.dump(valid_data, f, ensure_ascii=False, indent=4)
    print(f"成功向量化 {len(valid_data)} 条数据并保存到 {output_file_path}")


def vector_search(query: str, index_path: str, metadata_path: str, limit: int) -> list:
    query_vector = vectorize_query(query)
    if query_vector.size == 0:
        return []
    query_vector = np.array(query_vector, dtype=np.float32).reshape(1, -1)
    #调用faiss生成的index文件
    index = faiss.read_index(index_path)
    try:
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
    except UnicodeDecodeError:
        with open(metadata_path, 'rb') as f:
            metadata = json.loads(f.read().decode('utf-8', errors='ignore'))
    '''
    D：相似度分数（内积值，越大越相似），形状 [1, limit]
    I：匹配向量在库中的下标索引，形状 [1, limit]
    limit: 表示匹配几条向量
    '''
    D, I = index.search(query_vector, limit)
    # 取出第一条查询对应的下标列表（单条查询只取第 0 个批次）
    return [metadata[i] for i in I[0] if i < len(metadata)]
