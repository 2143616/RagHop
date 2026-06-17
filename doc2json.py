#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Project : HiAgentSystem
Tool    : doc2json — Word 文档解析，基于 pypandoc 提取标题和正文，输出紧凑 JSON
Author  : hyl
Date    : 2026-06-15

依赖: pip install pypandoc + pandoc
"""

import json
import logging
import os
import sys
from typing import Any

import pypandoc

logger = logging.getLogger(__name__)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


# ================================================================
#  Inline 文本提取
# ================================================================

_INLINE_SKIP = {"Math", "RawInline", "Note"}
_INLINE_SPACE = {"Space", "SoftBreak", "LineBreak"}
_INLINE_RECURSE_C1 = {"Link", "Quoted", "Cite", "Span"}


def _inlines_to_text(inlines) -> str:
    """递归提取 inline 元素的纯文本。"""
    '''
    # 1. 转为空格的节点：换行、软换行、空格
            _INLINE_SPACE = {"Space", "SoftBreak", "LineBreak"}
    # 2. 直接跳过、不提取文本的节点：公式、脚注、原始代码等
            _INLINE_SKIP = {"Math", "RawInline", "Note"}
    # 3. 内容在 c[1] 位置、需要递归解析的节点：链接、引用、文献、行内容器等
            _INLINE_RECURSE_C1 = {"Link", "Quoted", "Cite", "Span"}
    '''
    # 本身是字符串，直接返回
    if isinstance(inlines, str):
        return inlines
    # 既不是字符串、也不是列表：转为字符串，空值返回空串
    if not isinstance(inlines, list):
        return str(inlines) if inlines else ""

    parts = []
    for el in inlines:
        # 元素是纯文本字符串，直接加入结果
        if isinstance(el, str):
            parts.append(el)
            continue
        # 只处理字典节点，其他类型直接丢弃
        if not isinstance(el, dict):
            continue
        t = el.get("t", "")#节点类型
        c = el.get("c", "")#节点内容

        if t == "Str":
            parts.append(str(c))
        elif t in _INLINE_SPACE:
            parts.append(" ")
        elif t in _INLINE_SKIP:
            continue
        elif t == "Image":
            continue
            #parts.append(c[0][0] if isinstance(c, list) and c and c[0] and isinstance(c[0], list) else "")
        elif t == "Code":
            continue
            #parts.append(str(c[1]) if isinstance(c, list) and len(c) > 1 else str(c))
        elif t in _INLINE_RECURSE_C1:
            continue
            #parts.append(_inlines_to_text(c[1]) if isinstance(c, list) and len(c) > 1 else "")
        else:
            # Emph, Strong, Underline, Strikeout, SmallCaps, Superscript, Subscript 等
            parts.append(_inlines_to_text(c))

    return " ".join("".join(parts).split())


# ================================================================
#  Block 文本提取
# ================================================================

def _block_to_text(block) -> str:
    """从单个 pandoc block 提取纯文本。"""
    # 字符串直接返回
    if isinstance(block, str):
        return block
    # 非字符串、非字典：转为字符串，空对象返回空串
    if not isinstance(block, dict):
        return str(block) if block else ""
    t = block.get("t", "")#类型
    c = block.get("c", [])#内容
    #普通段落 / 纯文本块
    if t in ("Para", "Plain"):
        return _inlines_to_text(c)
    #块引用 BlockQuote（整段引用）
    if t == "BlockQuote":
        return " ".join(txt for b in c if (txt := _block_to_text(b))).strip()
    #行块 LineBlock（多行文本块）
    if t == "LineBlock":
        return " ".join(_inlines_to_text(line) for line in c)
    if t == "Div":
        return " ".join(_block_to_text(b) for b in c)
    if t in ("Figure", "HorizontalRule","CodeBlock","BulletList","OrderedList"):
        return ""
    return ""


# ================================================================
#  章节树构建
# ================================================================

def _build_sections(blocks: list) -> list[dict[str, Any]]:
    """只处理 Header 和 Para，其余跳过。"""
    sections: list[dict[str, Any]] = []# 最终根节点列表（顶层标题集合
    stack: list[dict[str, Any]] = []# 栈：保存当前路径上的标题节点，用于层级挂载
    levels: list[int] = []# 栈对应标题级别，和 stack 一一对应
    #分支 1：处理 Header 标题节点
    for block in blocks:#读取块的类型
        t = block.get("t", "")
        # 1. 提取标题级别 & 标题文本
        if t == "Header":
            level = block["c"][0]
            text = _inlines_to_text(block["c"][2])
            if not text:
                continue
            # 2. 构造标题节点结构
            node = {"title": text, "content": []}
            # 3. 层级回溯：弹出栈中级别 >= 当前级别的标题（向上找父节点）
            while levels and levels[-1] >= level:
                levels.pop()
                stack.pop()
            # 4. 挂载当前标题节点
            if stack:# 栈不为空：当前节点挂载到栈顶节点的 content 下（子标题）
                stack[-1]["content"].append(node)
            else:# 栈为空：当前是顶层标题，加入根列表
                sections.append(node)
            stack.append(node)
            levels.append(level)
        #分支 2：处理 Para 普通段落
        elif t == "Para":
            text = _inlines_to_text(block["c"])
            if not text:
                continue
            # 构造段落叶子节点
            leaf = {"text": text}
            # 三种挂载优先级
            if stack:# 1. 存在标题栈 → 挂载到当前最新标题下
                stack[-1]["content"].append(leaf)
            elif sections:# 2. 无标题栈、但已有顶层节点 → 追加到最后一个顶层节点
                sections[-1].setdefault("content", []).append(leaf)
            else:# 3. 文档开头无任何标题，直接创建「前言」顶层节点
                sections.append({"title": "前言", "content": [leaf]})

    # 递归清理空 content
    def _clean(nodes):
        for n in nodes:
            if not n.get("content"):
                n.pop("content", None)
            else:
                _clean(n["content"])

    _clean(sections)
    return sections


# ================================================================
#  主函数 & 文件输出
# ================================================================

def _validate_docx(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    if not path.lower().endswith(".docx"):
        raise ValueError(f"Not a .docx file: {path}")


def convert_docx_to_json(file_path: str) -> dict[str, Any]:
    """将 .docx 通过 pandoc 转换为结构化 JSON。"""
    _validate_docx(file_path)
    ast = json.loads(pypandoc.convert_file(file_path, "json"))
    return {"sections": _build_sections(ast["blocks"])}


def docx_to_json_file(file_path: str, output_path: str = None) -> str:
    """将 .docx 转为 JSON 并写入文件。默认输出到 files/JSON/。"""
    result = convert_docx_to_json(file_path)
    if output_path is None:
        output_path = os.path.join(ROOT, "files", "JSON",
                                   f"{os.path.splitext(os.path.basename(file_path))[0]}.json")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.info("JSON 已写入: %s", output_path)
    return output_path


# ================================================================
#  测试入口
# ================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    test_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        ROOT, "files", "doc", "业务需求说明书-测试资产中心建设需求2.docx")

    print(f"📄 {test_file}")
    result = convert_docx_to_json(test_file)
    s = result["sections"]
    print(f"章节: {len(s)}")
    if s:
        print("章节:", " → ".join(x["title"] for x in s[:10]),
              f"...共{len(s)}个" if len(s) > 10 else "")

    out = docx_to_json_file(test_file,
                            sys.argv[sys.argv.index("-o") + 1] if "-o" in sys.argv else None)
    print(f"✅ {out}")
