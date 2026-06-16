"""
文本处理模块

提供文本清洗、PDF 文本提取、语义分块、单文件处理等功能。
"""
import os
import re
from typing import List
import fitz  # PyMuPDF
import chardet
from llama_index.core.node_parser import SentenceSplitter

"""清理文本中的非法字符，控制文本长度"""
'''
  \x00-\x08：ASCII 0~8 号，空字符、退格、铃声等
  \x0B：垂直制表符
  \x0C：换页符
  \x0E-\x1F：ASCII 14~31 号，各类设备控制符、通信控制符
  \x7F：删除符 (DEL)
  \s：正则元字符，匹配所有空白：空格、\t、\n、\r 等
  +：量词，表示匹配 1 个及以上连续的空白
  '''
def clean_text(text: str) -> str:

    if not text:
        return ""
    # 移除控制字符，保留换行和制表符
    text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)
    # 移除重复的空白字符
    text = re.sub(r'\s+', ' ', text)
    # 确保文本长度在合理范围内
    return text.strip()

"""
    语义分块函数 — 先按段落组合，再按句子切分，
    返回 [{"id": "chunk0", "chunk": "...", "method": "semantic_chunk"}, ...]
"""
def semantic_chunk(text: str, chunk_size: int = 800, chunk_overlap: int = 20) -> List[dict]:
    # 继承SentenceSplitter的增强型SentenceSplitter
    class EnhancedSentenceSplitter(SentenceSplitter):
        def __init__(self, *args, **kwargs):
            custom_seps = ["；", "!", "?", "\n"]
            separators = [kwargs.get("separator", "。")] + custom_seps
            kwargs["separator"] = '|'.join(map(re.escape, separators))#re.escape,自动在特殊字符前加\转义
            super().__init__(*args, **kwargs)

        def _split_text(self, text: str, **kwargs) -> List[str]:
            splits = re.split(f'({self.separator})', text)#分割符本身也会保留到列表中
            chunks = []
            current_chunk = []
            for part in splits:
                part = part.strip()
                if not part:
                    continue
                if re.fullmatch(self.separator, part):#当前 part 就只是一个分隔符（如 "。"）
                    if current_chunk:# 如果临时块有内容 → 说明一段内容结束，存入结果
                        chunks.append("".join(current_chunk))
                        current_chunk = []
                else:
                    current_chunk.append(part)# 不是分隔符：属于正文内容，加入临时块
            if current_chunk:#最后一段内容后面没有分隔符，不会触发上面的存入逻辑，所以单独判断、收尾
                chunks.append("".join(current_chunk))
            return [chunk.strip() for chunk in chunks if chunk.strip()]

    text_splitter = EnhancedSentenceSplitter(
        separator="。",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        paragraph_separator="\n\n"
    )

    paragraphs = []
    current_para = []
    current_len = 0
    # 按两个换行符划分段落
    for para in text.split("\n\n"):
        para = para.strip()
        para_len = len(para)
        if para_len == 0:
            continue
        if current_len + para_len <= chunk_size:#新段落加进来后总长度 ≤ 上限 chunk_size → 追加到当前组
            current_para.append(para)
            current_len += para_len
        else:
            if current_para:
                paragraphs.append("\n".join(current_para))
            current_para = [para]
            current_len = para_len

    if current_para:# 最后一组未保存的段落补入列表，避免丢失
        paragraphs.append("\n".join(current_para))

    # 句子级细分割 + 构造返回数据
    chunk_data_list = []
    chunk_id = 0
    for para in paragraphs:
        chunks = text_splitter.split_text(para)
        for chunk in chunks:
            if len(chunk) < 20:# 过滤 字符数 < 20 的短碎片（语气词、单句残片等）
                continue
            chunk_data_list.append({
                "id": f'chunk{chunk_id}',
                "chunk": chunk,
                "method": "semantic_chunk"
            })
            chunk_id += 1
    return chunk_data_list

"""从 PDF 文件中提取文本"""
def extract_text_from_pdf(pdf_path: str) -> str:
    try:
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            page_text = page.get_text()
            # 清理不可打印字符
            text += page_text.encode('utf-8', errors='ignore').decode('utf-8')
        if not text.strip():
            print(f"警告：PDF文件 {pdf_path} 提取内容为空")
        return text
    except Exception as e:
        print(f"PDF文本提取失败：{str(e)}")
        return ""

"""处理单个文件（PDF 或文本文件），返回提取的文本内容"""
def process_single_file(file_path: str) -> str:
    try:
        if file_path.lower().endswith('.pdf'):
            text = extract_text_from_pdf(file_path)
            if not text:
                return f"PDF文件 {file_path} 内容为空或无法提取"
        else:
            with open(file_path, "rb") as f:
                content = f.read()
            result = chardet.detect(content)
            detected_encoding = result['encoding']
            confidence = result['confidence']

            # 尝试多种编码方式
            # 第一级解码：高置信度优先（置信度 > 0.7）
            if detected_encoding and confidence > 0.7:
                try:
                    text = content.decode(detected_encoding)
                    print(f"文件 {file_path} 使用检测到的编码 {detected_encoding} 解码成功")
                except UnicodeDecodeError:
                    text = content.decode('utf-8', errors='ignore')
                    print(f"文件 {file_path} 使用 {detected_encoding} 解码失败，强制使用 UTF-8 忽略非法字符")
            else:
                # 尝试多种常见编码
                # 当 chardet 拿不准时，手动遍历国内最常用编码
                encodings = ['utf-8', 'gbk', 'gb18030', 'gb2312', 'latin-1', 'utf-16', 'cp936', 'big5']
                text = None
                for encoding in encodings:
                    try:
                        text = content.decode(encoding)
                        print(f"文件 {file_path} 使用 {encoding} 解码成功")
                        break
                    except UnicodeDecodeError:
                        continue

                # 如果所有编码都失败，使用忽略错误的方式解码
                if text is None:
                    text = content.decode('utf-8', errors='ignore')
                    print(f"警告：文件 {file_path} 使用 UTF-8 忽略非法字符")

        # 确保文本是干净的，移除非法字符
        text = clean_text(text)
        return text
    except Exception as e:
        print(f"处理文件 {file_path} 时出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return f"处理文件 {file_path} 失败：{str(e)}"
