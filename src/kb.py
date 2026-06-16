"""
知识库管理模块
提供知识库的 CRUD、文件管理、路径管理，以及文件摄入管道。
"""
import os
import re
import json
import shutil
from typing import List, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
from config import Config

from src.text import clean_text, process_single_file, semantic_chunk
from src.embed import vectorize_file, build_faiss_index

# ── 常量 ───────────────────────────────────────────
KB_BASE_DIR = Config.kb_base_dir
DEFAULT_KB = Config.default_kb
DEFAULT_KB_DIR = os.path.join(KB_BASE_DIR, DEFAULT_KB)
OUTPUT_DIR = Config.output_dir

os.makedirs(KB_BASE_DIR, exist_ok=True)
os.makedirs(DEFAULT_KB_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── 知识库 CRUD(增删改查) ────────────────────────────────────
def get_knowledge_bases() -> List[str]:
    try:
        if not os.path.exists(KB_BASE_DIR):
            os.makedirs(KB_BASE_DIR, exist_ok=True)
        kb_dirs = [d for d in os.listdir(KB_BASE_DIR)
                   if os.path.isdir(os.path.join(KB_BASE_DIR, d))]
        if DEFAULT_KB not in kb_dirs:
            create_knowledge_base(DEFAULT_KB)
            kb_dirs.append(DEFAULT_KB)
        return sorted(kb_dirs)
    except Exception as e:
        print(f"获取知识库列表失败: {str(e)}")
        return [DEFAULT_KB]


def create_knowledge_base(kb_name: str) -> str:
    try:
        if not kb_name or not kb_name.strip():
            return "错误：知识库名称不能为空"
        kb_name = re.sub(r'[^\w一-鿿]', '_', kb_name.strip())
        kb_path = os.path.join(KB_BASE_DIR, kb_name)
        if os.path.exists(kb_path):
            return f"知识库 '{kb_name}' 已存在"
        os.makedirs(kb_path, exist_ok=True)
        return f"知识库 '{kb_name}' 创建成功"
    except Exception as e:
        return f"创建知识库失败: {str(e)}"


def delete_knowledge_base(kb_name: str) -> str:
    try:
        if kb_name == DEFAULT_KB:
            return f"无法删除默认知识库 '{DEFAULT_KB}'"
        kb_path = os.path.join(KB_BASE_DIR, kb_name)
        if not os.path.exists(kb_path):
            return f"知识库 '{kb_name}' 不存在"
        shutil.rmtree(kb_path)
        return f"知识库 '{kb_name}' 已删除"
    except Exception as e:
        return f"删除知识库失败: {str(e)}"


def get_kb_files(kb_name: str) -> List[str]:
    try:
        kb_path = os.path.join(KB_BASE_DIR, kb_name)
        if not os.path.exists(kb_path):
            return []
        files = [f for f in os.listdir(kb_path)
                 if os.path.isfile(os.path.join(kb_path, f)) and
                 not f.endswith(('.index', '.json'))]
        return sorted(files)
    except Exception as e:
        print(f"获取知识库文件列表失败: {str(e)}")
        return []


def get_kb_paths(kb_name: str) -> Dict[str, str]:
    kb_dir = os.path.join(KB_BASE_DIR, kb_name)
    return {
        "index_path": os.path.join(kb_dir, "semantic_chunk.index"),# FAISS 向量索引文件（对应你 build_faiss_index 生成的索引）
        "metadata_path": os.path.join(kb_dir, "semantic_chunk_metadata.json")# 向量元数据文件
    }


# ── 文件摄入管道 ────────────────────────────────────
def process_and_index_files(file_objs: List, kb_name: str = DEFAULT_KB) -> str:
    """处理并索引文件到指定的知识库"""
    # 延迟导入避免循环依赖
    kb_dir = os.path.join(KB_BASE_DIR, kb_name)
    os.makedirs(kb_dir, exist_ok=True)

    chunk_output = os.path.join(OUTPUT_DIR, "semantic_chunk_output.json")# 分块后原始数据
    chunk_vector = os.path.join(OUTPUT_DIR, "semantic_chunk_vector.json")# 附加向量后的完整数据
    chunk_index = os.path.join(kb_dir, "semantic_chunk.index")           # 最终 FAISS 索引（存入知识库）
    chunk_metadata = os.path.join(kb_dir, "semantic_chunk_metadata.json")# 元数据（存入知识库）

    all_chunks = []     # 收集所有文件拆分后的文本块
    error_messages = [] # 全局错误 / 警告日志容器，最终随结果返回
    try:
        if not file_objs or len(file_objs) == 0:
            return "错误：没有选择任何文件"

        print(f"开始处理 {len(file_objs)} 个文件，目标知识库: {kb_name}...")
        # 多线程并行解析文件（核心提速）
        # 使用线程池，最大并发 4 个线程，并行调用 process_single_file 解析文件
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_file = {executor.submit(process_single_file, file_obj.name): file_obj
                            for file_obj in file_objs}
            for future in as_completed(future_to_file):
                # future_to_file：映射「异步任务 → 原文件对象」，方便结果与文件关联；
                # as_completed：任务完成后逐个取回结果，不等待全部任务结束。
                result = future.result()
                file_obj = future_to_file[future]
                file_name = file_obj.name
                # 文件解析报错
                if isinstance(result, str) and result.startswith("处理文件"):
                    error_messages.append(result)
                    print(result)
                    continue
                # 文件解析后无内容
                if not result or not isinstance(result, str) or len(result.strip()) == 0:
                    error_messages.append(f"文件 {file_name} 处理后内容为空")
                    print(f"警告: 文件 {file_name} 处理后内容为空")
                    continue

                # 调用分块函数，无法生成分块则记录警告
                print(f"对文件 {file_name} 进行语义分块...")
                chunks = semantic_chunk(result)
                if not chunks:
                    error_messages.append(f"文件 {file_name} 无法生成任何分块")
                    continue

                file_basename = os.path.basename(file_name)
                try:
                    shutil.copy2(file_name, os.path.join(kb_dir, file_basename))
                    # shutil.copy2：完整复制文件（保留文件属性）
                    print(f"已将文件 {file_basename} 复制到知识库 {kb_name}")
                except Exception as e:
                    print(f"复制文件到知识库失败: {str(e)}")

                all_chunks.extend(chunks)
                print(f"文件 {file_name} 处理完成，生成 {len(chunks)} 个分块")

        if not all_chunks:
            return "所有文件处理失败或内容为空\n" + "\n".join(error_messages)

        # 分块清洗+长度截断，得到有效数据
        valid_chunks = []
        for chunk in all_chunks:
            clean_chunk_text = clean_text(chunk["chunk"])
            if clean_chunk_text and 1 <= len(clean_chunk_text) <= 8000:
                chunk["chunk"] = clean_chunk_text
                valid_chunks.append(chunk)
            elif len(clean_chunk_text) > 8000:
                chunk["chunk"] = clean_chunk_text[:8000]
                valid_chunks.append(chunk)
                print(f"警告: 分块 {chunk['id']} 过长已被截断")
            else:
                print(f"警告: 跳过无效分块 {chunk['id']}")
        if not valid_chunks:
            return "所有生成的分块内容无效或为空\n" + "\n".join(error_messages)
        print(f"处理了 {len(all_chunks)} 个分块，有效分块数: {len(valid_chunks)}")

        with open(chunk_output, 'w', encoding='utf-8') as f:
            json.dump(valid_chunks, f, ensure_ascii=False, indent=4)

        print(f"开始向量化 {len(valid_chunks)} 个分块...")
        vectorize_file(valid_chunks, chunk_vector)#调用 vectorize_file 完成批量向量化，生成带vector字段的 JSON

        with open(chunk_vector, 'r', encoding='utf-8') as f:
            vector_data = json.load(f)
        if not vector_data or 'vector' not in vector_data[0]:
            return f"向量化失败\n" + "\n".join(error_messages)
        print(f"成功生成 {len(vector_data)} 个向量")

        print(f"开始为知识库 {kb_name} 构建索引...")
        build_faiss_index(chunk_vector, chunk_index, chunk_metadata)
        # 调用建索引函数，生成最终可用于检索的 .index 索引文件 + 元数据 JSON，并存入对应知识库目录

        status = f"知识库 {kb_name} 更新成功！共处理 {len(valid_chunks)} 个有效分块。\n"
        if error_messages:
            status += "以下文件处理过程中出现问题：\n" + "\n".join(error_messages)
        return status
    except Exception as e:
        import traceback
        error = f"知识库 {kb_name} 索引构建过程中出错：{str(e)}"
        print(error)
        traceback.print_exc()
        return error + "\n" + "\n".join(error_messages)


def batch_upload_to_kb(file_objs: List, kb_name: str) -> str:
    try:
        if not kb_name or not kb_name.strip():
            return "错误：未指定知识库"
        kb_dir = os.path.join(KB_BASE_DIR, kb_name)
        os.makedirs(kb_dir, exist_ok=True)
        if not file_objs or len(file_objs) == 0:
            return "错误：未选择任何文件"
        return process_and_index_files(file_objs, kb_name)
    except Exception as e:
        return f"上传文件到知识库失败: {str(e)}"
