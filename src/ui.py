"""
Gradio 界面模块

提供医疗知识问答系统的 Web 界面，包含:
- 知识库管理标签页（创建/删除/上传/索引）
- 对话交互标签页（多轮对话/联网搜索/多跳推理）
- 流式响应处理
"""
import os
import traceback
from typing import List
from concurrent.futures import ThreadPoolExecutor

import gradio as gr

from config import Config
from src.kb import (
    KB_BASE_DIR, DEFAULT_KB, get_knowledge_bases,
    create_knowledge_base, delete_knowledge_base, get_kb_files, get_kb_paths
)
from src.kb import batch_upload_to_kb

# ============================================================
# Custom CSS
# ============================================================
custom_css = """
.web-search-toggle .form { display: flex !important; align-items: center !important; }
.web-search-toggle .form > label { order: 2 !important; margin-left: 10px !important; }
.web-search-toggle .checkbox-wrap { order: 1 !important; background: #d4e4d4 !important; border-radius: 15px !important; padding: 2px !important; width: 50px !important; height: 28px !important; }
.web-search-toggle .checkbox-wrap .checkbox-container { width: 24px !important; height: 24px !important; transition: all 0.3s ease !important; }
.web-search-toggle input:checked + .checkbox-wrap { background: #2196F3 !important; }
.web-search-toggle input:checked + .checkbox-wrap .checkbox-container { transform: translateX(22px) !important; }
#search-results { max-height: 400px; overflow-y: auto; border: 1px solid #2196F3; border-radius: 5px; padding: 10px; background-color: #e7f0f9; }
#question-input { border-color: #2196F3 !important; }
#answer-output { background-color: #f0f7f0; border-color: #2196F3 !important; max-height: 400px; overflow-y: auto; }
.submit-btn { background-color: #2196F3 !important; border: none !important; }
.reasoning-steps { background-color: #f0f7f0; border: 1px dashed #2196F3; padding: 10px; margin-top: 10px; border-radius: 5px; }
.loading-spinner { display: inline-block; width: 20px; height: 20px; border: 3px solid rgba(33, 150, 243, 0.3); border-radius: 50%; border-top-color: #2196F3; animation: spin 1s ease-in-out infinite; }
@keyframes spin { to { transform: rotate(360deg); } }
.stream-update { animation: fade 0.5s ease-in-out; }
@keyframes fade { from { background-color: rgba(33, 150, 243, 0.1); } to { background-color: transparent; } }
.status-box { padding: 10px; border-radius: 5px; margin-bottom: 10px; font-weight: bold; }
.status-processing { background-color: #e3f2fd; color: #1565c0; border-left: 4px solid #2196F3; }
.status-success { background-color: #e8f5e9; color: #2e7d32; border-left: 4px solid #4CAF50; }
.status-error { background-color: #ffebee; color: #c62828; border-left: 4px solid #f44336; }
.multi-hop-toggle .form { display: flex !important; align-items: center !important; }
.multi-hop-toggle .form > label { order: 2 !important; margin-left: 10px !important; }
.multi-hop-toggle .checkbox-wrap { order: 1 !important; background: #d4e4d4 !important; border-radius: 15px !important; padding: 2px !important; width: 50px !important; height: 28px !important; }
.multi-hop-toggle .checkbox-wrap .checkbox-container { width: 24px !important; height: 24px !important; transition: all 0.3s ease !important; }
.multi-hop-toggle input:checked + .checkbox-wrap { background: #4CAF50 !important; }
.multi-hop-toggle input:checked + .checkbox-wrap .checkbox-container { transform: translateX(22px) !important; }
.kb-management { border: 1px solid #2196F3; border-radius: 5px; padding: 15px; margin-bottom: 15px; background-color: #f0f7ff; }
.kb-selector { margin-bottom: 10px; }
.compact-upload {
    margin-bottom: 10px;
}
.file-upload.compact {
    padding: 10px;
    min-height: 120px;
    margin-bottom: 10px;
}
.kb-files-list {
    height: 400px;
    overflow-y: auto;
}
#kb-files-group {
    height: 100%;
    display: flex;
    flex-direction: column;
}
.kb-files-list { max-height: 250px; overflow-y: auto; border: 1px solid #ccc; border-radius: 5px; padding: 10px; margin-top: 10px; background-color: #f9f9f9; }
#kb-management-container {
    max-width: 800px !important;
    margin: 0 !important;
    margin-left: 20px !important;
}
.container {
    max-width: 1200px !important;
    margin: 0 auto !important;
}
.file-upload {
    border: 2px dashed #2196F3;
    padding: 15px;
    border-radius: 10px;
    background-color: #f0f7ff;
    margin-bottom: 15px;
}
.tabs.tab-selected {
    background-color: #e3f2fd;
    border-bottom: 3px solid #2196F3;
}
.group {
    border: 1px solid #e0e0e0;
    border-radius: 8px;
    padding: 10px;
    margin-bottom: 15px;
    background-color: #fafafa;
}
#kb-controls, #kb-file-upload, #kb-files-group {
    width: 100% !important;
    max-width: 800px !important;
    margin-right: auto !important;
}
.tabs > .tab-nav > button {
    flex: 0 1 auto !important;
}
.tabs > .tabitem {
    padding-left: 0 !important;
}
#app-container h1, #app-container h2, #app-container h3,
#app-container > .prose {
    text-align: left !important;
    padding-left: 20px !important;
}
"""

# ============================================================
# Custom Theme
# ============================================================
custom_theme = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="blue",
    neutral_hue="gray",
    text_size="lg",
    spacing_size="md",
    radius_size="md"
)

# ============================================================
# JavaScript (auto-switch to retrieval tab on submit)
# ============================================================
js_code = """
(async () => {
    const observer = new MutationObserver(function(mutations) {
        const submitButton = document.querySelector('button[data-testid="submit"]');
        if (submitButton) {
            submitButton.addEventListener('click', function() {
                setTimeout(function() {
                    const retrievalTab = document.querySelector('[data-testid="tab-button-retrieval-tab"]');
                    if (retrievalTab) retrievalTab.click();
                }, 100);
            });
            observer.disconnect();
        }
    });
    observer.observe(document.body, { childList: true, subtree: true });
})();
"""


# ============================================================
# 流式问题处理
# ============================================================
def process_question_with_reasoning(question: str, kb_name: str = DEFAULT_KB, use_search: bool = True,
                                    use_table_format: bool = False, multi_hop: bool = False,
                                    chat_history: List = None):
    """
    增强版流式响应处理，支持多知识库和对话历史

    这是一个生成器，逐步 yield (search_display, answer) 元组
    """
    from src.llm import generate_answer_from_deepseek, client
    from src.embed import vector_search

    try:
        kb_paths = get_kb_paths(kb_name)
        index_path = kb_paths["index_path"]
        metadata_path = kb_paths["metadata_path"]

        # 构建带对话历史的问题（chat_history 为 [{"role":"user","content":...}, ...] 格式）
        if chat_history and len(chat_history) > 0:
            context = "之前的对话内容：\n"
            recent = chat_history[-6:]  # 最近 6 条消息 = 3 轮对话
            for i in range(0, len(recent), 2):
                if i + 1 < len(recent):
                    context += f"用户：{recent[i]['content']}\n"
                    context += f"助手：{recent[i+1]['content']}\n"
            context += f"\n当前问题：{question}"
            enhanced_question = f"基于以下对话历史，回答用户的当前问题。\n{context}"
        else:
            enhanced_question = question

        # 初始状态
        search_result = "联网搜索进行中..." if use_search else "未启用联网搜索"

        if multi_hop:
            reasoning_status = f"正在准备对知识库 '{kb_name}' 进行多跳推理检索..."
            search_display = f"### 联网搜索结果\n{search_result}\n\n### 推理状态\n{reasoning_status}"
            yield search_display, "正在启动多跳推理流程..."
        else:
            reasoning_status = f"正在准备对知识库 '{kb_name}' 进行向量检索..."
            search_display = f"### 联网搜索结果\n{search_result}\n\n### 检索状态\n{reasoning_status}"
            yield search_display, "正在启动简单检索流程..."

        # 如果启用，并行运行搜索
        search_future = None
        with ThreadPoolExecutor(max_workers=1) as executor:
            if use_search:
                from src.qa import get_search_background
                search_future = executor.submit(get_search_background, question)

        # 检查索引是否存在
        if not (os.path.exists(index_path) and os.path.exists(metadata_path)):
            import time
            if search_future:
                search_result = "等待联网搜索结果..."
                search_display = f"### 联网搜索结果\n{search_result}\n\n### 检索状态\n知识库 '{kb_name}' 中未找到索引"
                yield search_display, "等待联网搜索结果..."

                search_result = search_future.result() or "未找到相关网络信息"
                system_prompt = "你是一名医疗专家。请考虑对话历史并回答用户的问题。"
                if use_table_format:
                    system_prompt += "请尽可能以Markdown表格的形式呈现结构化信息。"
                answer = generate_answer_from_deepseek(enhanced_question, system_prompt=system_prompt,
                                                       background_info=f"[联网搜索结果]：{search_result}")

                search_display = f"### 联网搜索结果\n{search_result}\n\n### 检索状态\n无法在知识库 '{kb_name}' 中进行本地检索（未找到索引）"
                yield search_display, answer
            else:
                yield f"知识库 '{kb_name}' 中未找到索引，且未启用联网搜索", "无法回答您的问题。请先上传文件到该知识库或启用联网搜索。"
            return

        # 开始流式处理
        current_answer = "正在分析您的问题..."

        if multi_hop:
            from src.rag import ReasoningRAG
            # 使用多跳推理的流式接口
            reasoning_rag = ReasoningRAG(
                index_path=index_path,
                metadata_path=metadata_path,
                max_hops=3,
                initial_candidates=5,
                refined_candidates=3,
                verbose=True
            )

            for step_result in reasoning_rag.stream_retrieve_and_answer(enhanced_question, use_table_format):
                status = step_result["status"]
                reasoning_display = step_result["reasoning_display"]

                if step_result["answer"]:
                    current_answer = step_result["answer"]

                if search_future and search_future.done():
                    search_result = search_future.result() or "未找到相关网络信息"

                current_display = f"### 联网搜索结果\n{search_result}\n\n### 知识库: {kb_name}\n### 推理状态\n{status}\n\n{reasoning_display}"
                yield current_display, current_answer
        else:
            # 简单向量检索的流式处理
            yield f"### 联网搜索结果\n{search_result}\n\n### 知识库: {kb_name}\n### 检索状态\n正在执行向量相似度搜索...", "正在检索相关信息..."

            try:
                search_results = vector_search(enhanced_question, index_path, metadata_path, limit=5)

                if not search_results:
                    yield f"### 联网搜索结果\n{search_result}\n\n### 知识库: {kb_name}\n### 检索状态\n未找到相关信息", f"知识库 '{kb_name}' 中未找到相关信息。"
                    current_answer = f"知识库 '{kb_name}' 中未找到相关信息。"
                else:
                    chunks_detail = "\n\n".join([f"**相关信息 {i+1}**:\n{result['chunk']}" for i, result in enumerate(search_results[:5])])
                    chunks_preview = "\n".join([f"- {result['chunk'][:100]}..." for i, result in enumerate(search_results[:3])])
                    yield f"### 联网搜索结果\n{search_result}\n\n### 知识库: {kb_name}\n### 检索状态\n找到 {len(search_results)} 个相关信息块\n\n### 检索到的信息预览\n{chunks_preview}", "正在生成答案..."

                    background_chunks = "\n\n".join([f"[相关信息 {i+1}]: {result['chunk']}"
                                                   for i, result in enumerate(search_results)])

                    system_prompt = "你是一名医疗专家。基于提供的背景信息和对话历史回答用户的问题。"
                    if use_table_format:
                        system_prompt += "请尽可能以Markdown表格的形式呈现结构化信息。"

                    user_prompt = f"""
                    {enhanced_question}

                    背景信息：
                    {background_chunks}

                    请基于以上背景信息和对话历史回答用户的问题。
                    """

                    response = client.chat.completions.create(
                        model=Config.llm_model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt}
                        ]
                    )

                    current_answer = response.choices[0].message.content.strip()
                    yield f"### 联网搜索结果\n{search_result}\n\n### 知识库: {kb_name}\n### 检索状态\n检索完成，已生成答案\n\n### 检索到的内容\n{chunks_detail}", current_answer

            except Exception as e:
                error_msg = f"检索过程中出错: {str(e)}"
                yield f"### 联网搜索结果\n{search_result}\n\n### 知识库: {kb_name}\n### 检索状态\n{error_msg}", f"检索过程中出错: {str(e)}"
                current_answer = f"检索过程中出错: {str(e)}"

        # 检索完成后，合并联网搜索结果
        if search_future and search_future.done():
            search_result = search_future.result() or "未找到相关网络信息"

            if search_result and current_answer and current_answer not in ["正在分析您的问题...", "本地知识库中未找到相关信息。"]:
                status_text = "正在合并联网搜索和知识库结果..."
                if multi_hop:
                    yield f"### 联网搜索结果\n{search_result}\n\n### 知识库: {kb_name}\n### 推理状态\n{status_text}", current_answer
                else:
                    yield f"### 联网搜索结果\n{search_result}\n\n### 知识库: {kb_name}\n### 检索状态\n{status_text}", current_answer

                system_prompt = "你是一名医疗专家，请整合网络搜索和本地知识库提供全面的解答。请考虑对话历史。"

                if use_table_format:
                    system_prompt += "请尽可能以Markdown表格的形式呈现结构化信息。"

                user_prompt = f"""
                {enhanced_question}

                网络搜索结果：{search_result}

                本地知识库分析：{current_answer}

                请根据以上信息和对话历史，提供一个综合的回答。确保使用Markdown表格来呈现适合表格形式的信息。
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

                    final_status = "已整合联网和知识库结果"
                    final_display = f"### 联网搜索结果\n{search_result}\n\n### 知识库: {kb_name}\n### 综合分析\n{final_status}"

                    yield final_display, combined_answer
                except Exception as e:
                    error_status = f"合并结果失败: {str(e)}"
                    final_display = f"### 联网搜索结果\n{search_result}\n\n### 知识库: {kb_name}\n### 综合分析\n{error_status}"
                    yield final_display, current_answer

    except Exception as e:
        error_msg = f"处理失败：{str(e)}\n{traceback.format_exc()}"
        yield f"### 错误信息\n{error_msg}", f"处理您的问题时遇到错误：{str(e)}"


# ============================================================
# Gradio UI 构建函数
# ============================================================
def create_ui():
    """构建并返回 Gradio Blocks 应用"""

    with gr.Blocks(title="医疗知识问答系统", elem_id="app-container", js=js_code) as demo:
        with gr.Column(elem_id="header-container"):
            gr.Markdown("""
            # 🏥 医疗知识问答系统
            **智能医疗助手，支持多知识库管理、多轮对话、普通语义检索和高级多跳推理**
            本系统支持创建多个知识库，上传TXT或PDF文件，通过语义向量检索或创新的多跳推理机制提供医疗信息查询服务。
            """)

        # 对话历史状态
        chat_history_state = gr.State([])

        # 标签页
        with gr.Tabs() as tabs:
            # ============================================================
            # 知识库管理标签页
            # ============================================================
            with gr.TabItem("知识库管理"):
                with gr.Row():
                    with gr.Column(scale=1, min_width=400):
                        gr.Markdown("### 📚 知识库管理与构建")

                        with gr.Row(elem_id="kb-controls"):
                            with gr.Column(scale=1):
                                new_kb_name = gr.Textbox(
                                    label="新知识库名称",
                                    placeholder="输入新知识库名称",
                                    lines=1
                                )
                                create_kb_btn = gr.Button("创建知识库", variant="primary", scale=1)

                            with gr.Column(scale=1):
                                current_kbs = get_knowledge_bases()
                                kb_dropdown = gr.Dropdown(
                                    label="选择知识库",
                                    choices=current_kbs,
                                    value=DEFAULT_KB if DEFAULT_KB in current_kbs else (current_kbs[0] if current_kbs else None),
                                    elem_classes="kb-selector"
                                )

                                with gr.Row():
                                    refresh_kb_btn = gr.Button("刷新列表", size="sm", scale=1)
                                    delete_kb_btn = gr.Button("删除知识库", size="sm", variant="stop", scale=1)

                        kb_status = gr.Textbox(label="知识库状态", interactive=False, placeholder="选择或创建知识库")

                        with gr.Group(elem_id="kb-file-upload", elem_classes="compact-upload"):
                            gr.Markdown("### 📄 上传文件到知识库")
                            file_upload = gr.File(
                                label="选择文件（支持多选TXT/PDF）",
                                type="filepath",
                                file_types=[".txt", ".pdf"],
                                file_count="multiple",
                                elem_classes="file-upload compact"
                            )
                            upload_status = gr.Textbox(label="上传状态", interactive=False, placeholder="上传后显示状态")

                    with gr.Column(scale=1, min_width=400):
                        with gr.Group(elem_id="kb-files-group"):
                            gr.Markdown("### 📋 知识库内容")
                            kb_files_list = gr.Markdown(
                                value="选择知识库查看文件...",
                                elem_classes="kb-files-list"
                            )

                    # 隐藏选择器（用于同步）
                    kb_select_for_chat = gr.Dropdown(
                        label="为对话选择知识库",
                        choices=current_kbs,
                        value=DEFAULT_KB if DEFAULT_KB in current_kbs else (current_kbs[0] if current_kbs else None),
                        visible=False
                    )

            # ============================================================
            # 对话交互标签页
            # ============================================================
            with gr.TabItem("对话交互"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### ⚙️ 对话设置")

                        kb_dropdown_chat = gr.Dropdown(
                            label="选择知识库进行对话",
                            choices=current_kbs,
                            value=DEFAULT_KB if DEFAULT_KB in current_kbs else (current_kbs[0] if current_kbs else None),
                        )

                        with gr.Row():
                            web_search_toggle = gr.Checkbox(
                                label="🌐 启用联网搜索",
                                value=True,
                                info="获取最新医疗动态",
                                elem_classes="web-search-toggle"
                            )
                            table_format_toggle = gr.Checkbox(
                                label="📊 表格格式输出",
                                value=True,
                                info="使用Markdown表格展示结构化回答",
                                elem_classes="web-search-toggle"
                            )

                        multi_hop_toggle = gr.Checkbox(
                            label="🔄 启用多跳推理",
                            value=False,
                            info="使用高级多跳推理机制（较慢但更全面）",
                            elem_classes="multi-hop-toggle"
                        )

                        with gr.Accordion("显示检索进展", open=False):
                            search_results_output = gr.Markdown(
                                label="检索过程",
                                elem_id="search-results",
                                value="等待提交问题..."
                            )

                    with gr.Column(scale=3):
                        gr.Markdown("### 💬 对话历史")
                        chatbot = gr.Chatbot(
                            elem_id="chatbot",
                            label="对话历史",
                            height=550
                        )

                with gr.Row():
                    question_input = gr.Textbox(
                        label="输入医疗健康相关问题",
                        placeholder="例如：2型糖尿病的症状和治疗方法有哪些？",
                        lines=2,
                        elem_id="question-input"
                    )

                with gr.Row(elem_classes="submit-row"):
                    submit_btn = gr.Button("提交问题", variant="primary", elem_classes="submit-btn")
                    clear_btn = gr.Button("清空输入", variant="secondary")
                    clear_history_btn = gr.Button("清空对话历史", variant="secondary", elem_classes="clear-history-btn")

                # 状态显示框
                status_box = gr.HTML(
                    value='<div class="status-box status-processing">准备就绪，等待您的问题</div>',
                    visible=True
                )

                gr.Examples(
                    examples=[
                        ["2型糖尿病的症状和治疗方法有哪些？"],
                        ["高血压患者的日常饮食应该注意什么？"],
                        ["肺癌的早期症状和筛查方法是什么？"],
                        ["新冠肺炎后遗症有哪些表现？如何缓解？"],
                        ["儿童过敏性鼻炎的诊断标准和治疗方案有哪些？"]
                    ],
                    inputs=question_input,
                    label="示例问题（点击尝试）"
                )

        # ============================================================
        # GUI 回调函数
        # ============================================================

        def create_kb_and_refresh(kb_name):
            result = create_knowledge_base(kb_name)
            kbs = get_knowledge_bases()
            return (result,
                    gr.update(choices=kbs, value=kb_name if "创建成功" in result else None),
                    gr.update(choices=kbs, value=kb_name if "创建成功" in result else None))

        def refresh_kb_list():
            kbs = get_knowledge_bases()
            return (gr.update(choices=kbs, value=kbs[0] if kbs else None),
                    gr.update(choices=kbs, value=kbs[0] if kbs else None))

        def delete_kb_and_refresh(kb_name):
            result = delete_knowledge_base(kb_name)
            kbs = get_knowledge_bases()
            return (result,
                    gr.update(choices=kbs, value=kbs[0] if kbs else None),
                    gr.update(choices=kbs, value=kbs[0] if kbs else None))

        def update_kb_files_list(kb_name):
            if not kb_name:
                return "未选择知识库"

            files = get_kb_files(kb_name)
            kb_dir = os.path.join(KB_BASE_DIR, kb_name)
            has_index = os.path.exists(os.path.join(kb_dir, "semantic_chunk.index"))

            if not files:
                files_str = "知识库中暂无文件"
            else:
                files_str = "**文件列表:**\n\n" + "\n".join([f"- {file}" for file in files])

            index_status = "\n\n**索引状态:** " + ("✅ 已建立索引" if has_index else "❌ 未建立索引")

            return f"### 知识库: {kb_name}\n\n{files_str}{index_status}"

        def sync_kb_to_chat(kb_name):
            return gr.update(value=kb_name)

        def sync_chat_to_kb(kb_name):
            return gr.update(value=kb_name), update_kb_files_list(kb_name)

        def process_upload_to_kb(files, kb_name):
            if not kb_name:
                return "错误：未选择知识库"

            result = batch_upload_to_kb(files, kb_name)
            files_list = update_kb_files_list(kb_name)
            return result, files_list

        def on_kb_change(kb_name):
            if not kb_name:
                return "未选择知识库", "选择知识库查看文件..."

            kb_dir = os.path.join(KB_BASE_DIR, kb_name)
            has_index = os.path.exists(os.path.join(kb_dir, "semantic_chunk.index"))
            status = f"已选择知识库: {kb_name}" + (" (已建立索引)" if has_index else " (未建立索引)")

            files_list = update_kb_files_list(kb_name)

            return status, files_list

        def clear_history():
            return [], []

        def update_status(is_processing=True, is_error=False):
            if is_processing:
                return '<div class="status-box status-processing">正在处理您的问题...</div>'
            elif is_error:
                return '<div class="status-box status-error">处理过程中出现错误</div>'
            else:
                return '<div class="status-box status-success">回答已生成完毕</div>'

        def process_and_update_chat(question, kb_name, use_search, use_table_format, multi_hop, chat_history):
            if not question.strip():
                return chat_history, update_status(False, True), "等待提交问题..."

            try:
                chat_history.append({"role": "user", "content": question})
                chat_history.append({"role": "assistant", "content": "正在思考..."})
                yield chat_history, update_status(True), f"开始处理您的问题，使用知识库: {kb_name}..."

                last_search_display = ""
                last_answer = ""

                for search_display, answer in process_question_with_reasoning(
                    question, kb_name, use_search, use_table_format, multi_hop, chat_history[:-2]
                ):
                    last_search_display = search_display
                    last_answer = answer

                    if chat_history:
                        chat_history[-1]["content"] = answer
                        yield chat_history, update_status(True), search_display

                yield chat_history, update_status(False), last_search_display

            except Exception as e:
                error_msg = f"处理问题时出错: {str(e)}"
                if chat_history:
                    chat_history[-1]["content"] = error_msg
                yield chat_history, update_status(False, True), f"### 错误\n{error_msg}"

        # ============================================================
        # 事件绑定
        # ============================================================

        # 创建知识库
        create_kb_btn.click(
            fn=create_kb_and_refresh,
            inputs=[new_kb_name],
            outputs=[kb_status, kb_dropdown, kb_dropdown_chat]
        ).then(
            fn=lambda: "",
            inputs=[],
            outputs=[new_kb_name]
        )

        # 刷新知识库列表
        refresh_kb_btn.click(
            fn=refresh_kb_list,
            inputs=[],
            outputs=[kb_dropdown, kb_dropdown_chat]
        )

        # 删除知识库
        delete_kb_btn.click(
            fn=delete_kb_and_refresh,
            inputs=[kb_dropdown],
            outputs=[kb_status, kb_dropdown, kb_dropdown_chat]
        ).then(
            fn=update_kb_files_list,
            inputs=[kb_dropdown],
            outputs=[kb_files_list]
        )

        # 知识库选择变化 - 管理界面
        kb_dropdown.change(
            fn=on_kb_change,
            inputs=[kb_dropdown],
            outputs=[kb_status, kb_files_list]
        ).then(
            fn=sync_kb_to_chat,
            inputs=[kb_dropdown],
            outputs=[kb_dropdown_chat]
        )

        # 知识库选择变化 - 对话界面
        kb_dropdown_chat.change(
            fn=sync_chat_to_kb,
            inputs=[kb_dropdown_chat],
            outputs=[kb_dropdown, kb_files_list]
        )

        # 文件上传
        file_upload.upload(
            fn=process_upload_to_kb,
            inputs=[file_upload, kb_dropdown],
            outputs=[upload_status, kb_files_list]
        )

        # 清空输入
        clear_btn.click(
            fn=lambda: "",
            inputs=[],
            outputs=[question_input]
        )

        # 清空对话历史
        clear_history_btn.click(
            fn=clear_history,
            inputs=[],
            outputs=[chatbot, chat_history_state]
        )

        # 提交按钮 - 流式处理
        submit_btn.click(
            fn=process_and_update_chat,
            inputs=[question_input, kb_dropdown_chat, web_search_toggle, table_format_toggle, multi_hop_toggle, chat_history_state],
            outputs=[chatbot, status_box, search_results_output],
            queue=True
        ).then(
            fn=lambda: "",
            inputs=[],
            outputs=[question_input]
        ).then(
            fn=lambda h: h,
            inputs=[chatbot],
            outputs=[chat_history_state]
        )

        # Enter 键提交
        question_input.submit(
            fn=process_and_update_chat,
            inputs=[question_input, kb_dropdown_chat, web_search_toggle, table_format_toggle, multi_hop_toggle, chat_history_state],
            outputs=[chatbot, status_box, search_results_output],
            queue=True
        ).then(
            fn=lambda: "",
            inputs=[],
            outputs=[question_input]
        ).then(
            fn=lambda h: h,
            inputs=[chatbot],
            outputs=[chat_history_state]
        )

    return demo
