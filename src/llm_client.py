"""
DeepSeek LLM 客户端(OpenAI 兼容)。用标准库 urllib,不额外装包。

key 优先读环境变量 DEEPSEEK_API_KEY,没有则用下面的默认值。
⚠️ 请勿把本文件分享/提交到公开仓库;建议定期在 DeepSeek 后台轮换 key。
"""
from __future__ import annotations
import os
import json
import urllib.request

API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")  # 填你自己的 key 或设环境变量 DEEPSEEK_API_KEY
BASE_URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"


def chat(messages: list[dict], json_mode: bool = True, temperature: float = 1.0,
         max_tokens: int = 4000) -> str:
    payload = {"model": MODEL, "messages": messages,
               "temperature": temperature, "max_tokens": max_tokens}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(
        BASE_URL, data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
    )
    r = urllib.request.urlopen(req, timeout=120)
    d = json.load(r)
    return d["choices"][0]["message"]["content"]
