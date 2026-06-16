"""
LLM 客户端模块

封装 OpenAI 客户端和 DeepSeekClient，提供与大语言模型交互的统一接口。
"""
from openai import OpenAI
from typing import Optional
from config import Config


# 全局 OpenAI 客户端实例
client = OpenAI(
    api_key=Config.llm_api_key,
    base_url=Config.llm_base_url
)


class DeepSeekClient:
    """LLM 客户端，用于生成回答"""

    def generate_answer(self, system_prompt: str, user_prompt: str, model: str = Config.llm_model) -> str:
        """调用 LLM 生成回答"""
        response = client.chat.completions.create(
            model=Config.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            stream=False
        )
        return response.choices[0].message.content.strip()


def generate_answer_from_deepseek(
    question: str,
    system_prompt: str = "你是一名专业医疗助手，请根据背景知识回答问题。",
    background_info: Optional[str] = None
) -> str:
    """基于问题和可选的背景信息生成回答"""
    deepseek_client = DeepSeekClient()
    user_prompt = f"问题：{question}"
    if background_info:
        user_prompt = f"背景知识：{background_info}\n\n{user_prompt}"#结合系统提示词和用户提示词
    try:
        answer = deepseek_client.generate_answer(system_prompt, user_prompt)
        return answer
    except Exception as e:
        return f"生成回答时出错：{str(e)}"
