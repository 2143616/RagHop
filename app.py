"""
RagHop — 医疗知识问答系统

基于 RAG（检索增强生成）的医疗知识问答系统，
支持多知识库管理、语义向量检索和多跳推理。

启动: python app.py
"""
import warnings
# 屏蔽全部警告
warnings.filterwarnings("ignore")
from src.ui import create_ui, custom_theme, custom_css

if __name__ == "__main__":
    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        theme=custom_theme,
        css=custom_css
    )
