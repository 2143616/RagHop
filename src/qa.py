"""
QA 编排模块
提供面向用户的问答入口，组合 ReasoningRAG 引擎、联网搜索、向量检索等能力。
"""
import os
import re
from typing import Dict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

from config import Config
from src.llm import client, generate_answer_from_deepseek
from src.embed import vector_search
from src.kb import DEFAULT_KB, get_kb_paths
from src.rag import ReasoningRAG, _format_chunks_text

"""
使用多跳推理RAG生成答案，基于指定知识库
注意: system_prompt 参数保留用于 API 兼容性，
实际推理 prompt 由 ReasoningRAG 内部管理。
"""
def multi_hop_generate_answer(query: str, kb_name: str, use_table_format: bool = False,
                              system_prompt: str = "你是一名医疗专家。") -> Tuple[str, Dict]:
    _ = system_prompt  # 保留用于 API 兼容

    kb_paths = get_kb_paths(kb_name)

    reasoning_rag = ReasoningRAG(
        index_path=kb_paths["index_path"],
        metadata_path=kb_paths["metadata_path"],
        max_hops=3,
        initial_candidates=5,
        refined_candidates=3,
        reasoning_model=Config.llm_model,
        verbose=True
    )

    answer, debug_info = reasoning_rag.retrieve_and_answer(query, use_table_format)
    return answer, debug_info


# ══════════════════════════════════════════════════════
# 联网搜索 + 简单 RAG + 并行编排
# ══════════════════════════════════════════════════════
"""核心联网搜索功能 — 调用 retrievor 模块进行网络检索"""
# 实际上是搜索网上的知识库
def get_search_background(query: str, max_length: int = 1500) -> str:
    try:
        from src.retrieval import q_searching
        search_results = q_searching(query)
        cleaned_results = re.sub(r'\s+', ' ', search_results).strip()
        return cleaned_results[:max_length]
    except Exception as e:
        print(f"联网搜索失败：{str(e)}")
        return ""

"""使用简单的向量检索生成答案，不使用多跳推理"""
def simple_generate_answer(query: str, kb_name: str, use_table_format: bool = False) -> str:
    try:
        kb_paths = get_kb_paths(kb_name)

        # 使用基本向量搜索
        search_results = vector_search(query, kb_paths["index_path"], kb_paths["metadata_path"], limit=5)

        if not search_results:
            return "未找到相关信息。"

        # 准备背景信息
        background_chunks = _format_chunks_text(search_results, label="相关信息")

        # 生成答案
        system_prompt = "你是一名医疗专家。基于提供的背景信息回答用户的问题。"

        if use_table_format:
            system_prompt += "请尽可能以Markdown表格的形式呈现结构化信息。"

        user_prompt = f"""
        问题：{query}

        背景信息：
        {background_chunks}

        请基于以上背景信息回答用户的问题。
        """

        response = client.chat.completions.create(
            model=Config.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"生成答案时出错：{str(e)}"

"""基于指定知识库回答问题（并行执行搜索和本地检索）"""
def ask_question_parallel(question: str, kb_name: str = DEFAULT_KB, use_search: bool = True,
                          use_table_format: bool = False, multi_hop: bool = False) -> str:
    try:
        kb_paths = get_kb_paths(kb_name)
        index_path = kb_paths["index_path"]
        metadata_path = kb_paths["metadata_path"]

        search_background = ""
        local_answer = ""
        debug_info = {}

        # 并行处理
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = {}

            if use_search:#使用联网搜索
                futures[executor.submit(get_search_background, question)] = "search"

            if os.path.exists(index_path):
                if multi_hop:
                    # 使用多跳推理
                    futures[executor.submit(multi_hop_generate_answer, question, kb_name, use_table_format)] = "rag"
                else:
                    # 使用简单向量检索
                    futures[executor.submit(simple_generate_answer, question, kb_name, use_table_format)] = "simple"

            for future in as_completed(futures):
                result = future.result()
                if futures[future] == "search":
                    search_background = result or ""
                elif futures[future] == "rag":
                    local_answer, debug_info = result
                elif futures[future] == "simple":
                    local_answer = result

        # 如果同时有搜索和本地结果，合并它们
        if search_background and local_answer:
            system_prompt = "你是一名医疗专家，请整合网络搜索和本地知识库提供全面的解答。"

            table_instruction = ""
            if use_table_format:
                table_instruction = """
                请尽可能以Markdown表格的形式呈现你的回答，特别是对于症状、治疗方法、药物等结构化信息。

                请确保你的表格遵循正确的Markdown语法：
                | 列标题1 | 列标题2 | 列标题3 |
                | ------- | ------- | ------- |
                | 数据1   | 数据2   | 数据3   |
                """

            user_prompt = f"""
            问题：{question}

            网络搜索结果：{search_background}

            本地知识库分析：{local_answer}

            {table_instruction}

            请根据以上信息，提供一个综合的回答。
            """

            try:
                response = client.chat.completions.create(
                    model="qwen-plus",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ]
                )
                combined_answer = response.choices[0].message.content.strip()
                return combined_answer
            except Exception as e:
                # 如果合并失败，回退到本地答案
                return local_answer
        elif local_answer:
            return local_answer
        elif search_background:
            # 仅从搜索结果生成答案
            system_prompt = "你是一名医疗专家。"
            if use_table_format:
                system_prompt += "请尽可能以Markdown表格的形式呈现结构化信息。"
            return generate_answer_from_deepseek(question, system_prompt=system_prompt,
                                                 background_info=f"[联网搜索结果]：{search_background}")
        else:
            return "未找到相关信息。"

    except Exception as e:
        return f"查询失败：{str(e)}"
