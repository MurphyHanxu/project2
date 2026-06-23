# -*- coding: utf-8 -*-
# --------------------------------------------
# 项目名称: LLM任务型对话Agent
# 版权所有  ©2025丁师兄大模型
# 生成时间: 2025-05
# --------------------------------------------
"""
查询改写模块 (Query Rewrite)
功能: 在多轮对话中，将用户的省略句/指代句改写为语义完整的独立句子，
     解决指代消解(anaphora resolution)和省略补全(ellipsis completion)问题。

示例:
    历史: A(用户): "播放周杰伦的歌"  →  B(系统): "好的"
    当前: A(用户): "他还有什么歌"
    改写后: "周杰伦还有什么歌"

    历史: A(用户): "导航去天安门"  →  B(系统): "找到多个地点"
    当前: A(用户): "第一个"
    改写后: "导航去天安门第一个"  (根据规则判断不改写导航确认场景)
"""

import os
import json
import re
import requests
import prompts
from utils import logger
from utils.redis_tool import RedisClient


TTL = 40                        # Redis中历史记录的过期时间(秒)
MAX_HISTORY = 6                 # 最多保留最近6轮对话历史用于改写
DOUBAO_API_KEY = os.environ["API_KEY"]      # 豆包大模型API密钥
DOUBAO_URL = os.environ["BASE_URL"]          # 豆包大模型接口地址
REDIS_KEY = "voice:rewrite_history:{}"       # Redis键模板，按用户ID区分
_redis_client = RedisClient()                # Redis客户端实例


def request_rewrite(query, last_answer, sender_id):
    """
    多轮对话查询改写主函数。
    
    流程:
    1. 从Redis读取该用户的历史对话
    2. 将历史格式化为prompt，调用大模型进行指代消解和省略补全
    3. 安全校验: 如果改写结果与原query重叠字符数 < 原query的1/4，认为误改，退回原句
    4. 将改写结果存入Redis历史，供下一轮使用

    Args:
        query:       当前用户输入 (如 "他还有什么歌")
        last_answer: 上一轮系统回复 (如 "好的，正在播放周杰伦的歌")
        sender_id:   用户唯一标识，用于区分不同用户的对话历史

    Returns:
        str: 改写后的完整query (如 "周杰伦还有什么歌")，无需改写时返回原query
    """

    # ==================== 1. 请求头准备 ====================
    headers = {
        "Authorization": DOUBAO_API_KEY,
        "Content-Type": "application/json"
    }

    # ==================== 2. 从Redis读取该用户的历史对话 ====================
    history = _redis_client.get(REDIS_KEY.format(sender_id))
    if history:
        history = json.loads(history)           # 反序列化历史记录
    else:
        history = []                             # 新用户，无历史

    # 只保留最近 MAX_HISTORY 轮对话 (每轮包含 user+assistant 两条)
    history = history[-MAX_HISTORY:]

    # 将上一轮系统回复填入历史中 assistant 的位置
    if history and last_answer:
        history[-1]["content"] = last_answer

    # ==================== 3. 构造prompt并调用大模型改写 ====================
    # 系统提示词，告诉大模型改写规则 (定义在 prompts.py 的 REWRITE_SYSTEM_PROMPT)
    messages_header = [
        {"role": "system", "content": prompts.REWRITE_SYSTEM_PROMPT}
    ]

    if not history:
        # 无历史对话，不需要改写，直接返回原query
        result = "否"
    else:
        # 将历史按每2条(user, assistant)分组
        split_history = [history[i:i+2] for i in range(0, len(history), 2)]
        history_msgs = []
        for index, item in enumerate(split_history):
            # 格式化每条历史: "A：用户说的话\nB：系统回复的话"
            if item[1]["content"]:
                msg = "A：{}\nB：{}".format(item[0]["content"], item[1]["content"])
            else:
                msg = "A：{}".format(item[0]["content"])
            history_msgs.append(msg)
        history_msgs = "\n".join(history_msgs)   # 用换行拼接所有历史

        # 最终prompt: "#对话历史#\n...\nA：当前用户输入\n"
        prompt = "#对话历史#\n{}\nA：{}\n".format(history_msgs, query)
        logger.info(f"对话历史：{prompt}")
        messages_now = [
            {"role": "user", "content": prompt}
        ]
        messages = messages_header + messages_now

        # 调用豆包大模型进行改写
        data = {
            "model": "ep-20250206092527-ms2qn",    # 豆包pro 32k模型
            "messages": messages,
            "temperature": 0.001,                   # 极低温度，保证输出确定性
            "top_p": 0,
        }

        response = requests.post(
            DOUBAO_URL,
            headers=headers,
            data=json.dumps(data),
        )
        res = response.content.decode('utf-8')
        res = json.loads(res)
        result = res['choices'][0]['message']['content']   # 大模型改写结果

        # ==================== 4. 安全校验: 防止大模型"改过头" ====================
        # 如果改写结果与原query的字符重叠度 < 原query长度的1/4，
        # 说明大模型可能"编造"了内容，此时丢弃改写结果，用原query
        if len(set(result).intersection(query)) < len(query) / 4:
            result = "否"

    # 如果改写结果为"否"，表示无需改写，返回原始query
    if result == "否":
        result = query

    logger.info("改写后：{}".format(result))

    # ==================== 5. 将本轮改写结果存入Redis历史 ====================
    # 格式: [..., {"role":"user","content":改写后query}, {"role":"assistant","content":""}]
    # assistant的content先置空，等下一轮由last_answer填充
    history.append({"role": "user", "content": result})
    history.append({"role": "assistant", "content": ""})

    # 写入Redis，设置TTL过期时间
    _redis_client.set(REDIS_KEY.format(sender_id), json.dumps(history, ensure_ascii=False), ex=TTL)

    return result
