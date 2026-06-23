# -*- coding: utf-8 -*-
# --------------------------------------------
# 项目名称: LLM任务型对话Agent
# --------------------------------------------


import os
import json
import uuid
import random
import numpy as np
import requests
import base64
import time
import uvicorn
import prompts
from slot_process import intent_slot
from function import tools1
from fastapi import FastAPI, Request
from utils import logger
from dm.factory import DMFactory


## 创建FastAPI应用
app = FastAPI()


MAX_CONF = 0.98
TIMEOUT = 5
INTENT_URL = os.environ["INTENT_URL"]
DOUBAO_API_KEY = os.environ["API_KEY"]
DOUBAO_URL = os.environ["BASE_URL"]

# 构建了三个字典
id2func = {}    # 意图ID->英文函数名
func2name = {}  # 英文函数名->中文
name2id = {}    # 中文->意图ID
with open("../config/class.txt", 'r', encoding='utf-8') as mapfile:
    for line in mapfile:
        id, name, func = line.strip().split(":")
        id2func[id] = func
        func2name[func] = name
        name2id[name] = id

# Tool映射表构建
# 提取tools1中的function, 并按function分组, 相同名称的function在一个列表中
tool_map = {}
with open("../config/slot_intent.json", "r", encoding="utf-8") as slotfile:
    slot_map = json.load(slotfile)
    for item in tools1:
        name = item["function"]["name"] # "Open_Play_History"
        if name not in tool_map.keys():
            lst = [item]
            new_dict = {name: lst}
            tool_map.update(new_dict)
        else:
            tool_map.get(name).append(item)


def send_messages(messages, tool_lst):
    headers = {
        "Authorization": DOUBAO_API_KEY,
        "Content-Type": "application/json"
    }
    data = {
        "model": "ep-20250106153928-kh8t7", # 要用能支持functioncall的模型，https://www.volcengine.com/docs/82379/1330310#98fee2f1，比如kimi-k2,deepseek-v3/v3.1
        "messages": messages,
        "tools": tool_lst,
        "temperature": 1e-6,
        "top_p": 0
    }
    try:
        response = requests.post(
            DOUBAO_URL,
            headers=headers,
            data=json.dumps(data),
            timeout=TIMEOUT
        )
        res = response.content.decode('utf-8')
        res = json.loads(res)
        return res['choices'][0]['message']['tool_calls']
    except Exception as e:
        logger.error(f"Doubao error: {e}")
        return None


def intent_recall(query, trace_id):
    headers = {'Content-Type': 'application/json'}
    data = {"query": query, "trace_id": str(uuid.uuid1())}
    response = requests.post(url=INTENT_URL, headers=headers, data=json.dumps(data))
    return response.json()


def predict(query, trace_id):
    # 这段代码实现了完整的意图识别+槽位填充(NLU)流程,
    # 采用双阶段架构：先向量召回候选意图, 再用大模型做精确匹配和槽位提取。
    try:
        start = time.time()
        intent_rec = intent_recall(query, trace_id)
        results = intent_rec["data"].split(",") # 用微调后的bert-large返回TOP5的类型ID
        max_score = max([float(k) for k in intent_rec["score"].split(",")]) # 取出最高的分数
        logger.info(f"top5：{intent_rec['data']}, cost: {time.time() - start}")
        if str(results[0]) == "3" and max_score > MAX_CONF: #如果最相似的意图是拒识类（ID=3）且置信度高，直接返回未知
            return "未知-无"

        """
        转换的必要性
        1. BERT 输出 → 英文函数名
        results = ["100", "15", "23", ...]  # BERT 返回 Top5 意图ID
        # 需要转成英文函数名才能匹配 tool_map
        func = id2func.get("100")  # → "open_air_conditioner"
        tools = tool_map.get(func)  # 获取对应的工具定义
        为什么：大模型 Function Call API 的工具定义必须使用英文函数名（编程规范）。
        """
        # 工具组装
        now_tool = []
        for t in results:
            func = id2func.get(t)   # ID->函数名
            lst_a = tool_map.get(func)  # 函数名->工具定义列表
            if lst_a:
                for s in lst_a:
                    now_tool.append(s)  # 收集所有候选工具
            else:
                continue

        header = [{"role": "system", "content": prompts.NLU_SYSTEM_PROMPT}]
        context = [{"role": "user", "content": query}]
        messages = header + context
        start_time = time.time()
        result = send_messages(messages, now_tool)  # 调用大模型，让其在候选工具中选择最匹配的一个，并提取槽位
        logger.info(f"llm结果：{result}")
        logger.info(f"function调用时间:{time.time() - start_time}")
        if not result:
            return "未知-无"
        
        # 2. 大模型输出->中文业务名
        # 大模型返回: {"name": "open_air_conditioner"}
        # 返回给前端，是中文
        nlu = intent_slot(result, func2name, slot_map)  # 解析LLM返回的结构化数据，做格式转换 # 最终输出: "打开空调-温度:24"
    except:
        return "未知-无"

    logger.info(f"返回结果：{nlu}")

    return nlu


@app.post("/chatnlu-server/v1")
async def inference(request: Request):
    json_info = await request.json()

    begin = time.time()
    query = json_info.get("query")
    enable_dm = json_info.get("enable_dm", True)
    trace_id = json_info.get("trace_id", "1")

    # 抽取意图和槽位
    nlu = predict(query, trace_id)


    # NLU后处理  ！！！读到这里了
    nlu_items = nlu.split("-")
    intent = nlu_items[0]
    if len(nlu_items) > 2:
        slots_str = "-".join(nlu_items[1:])
    else:
        slots_str = nlu_items[1]

    if slots_str != "无":
        slots = {}
        for item in slots_str.split(","):
            if ":" in item:
                if len(item.split(":")) != 2:
                    continue
                k, v = item.split(":")
                slots[k] = v
    else:
        slots = {}

    # 3.最终响应，中文->ID
    # 前端可能需要 ID 做统计/路由，同时保留函数名供 DM 层执行。
    intent_id = name2id.get(intent)
    func_name = id2func.get(intent_id) 

    # 组装基础响应
    response = {
        "query": query,
        "tarce_id": trace_id,
        "intent": intent,
        "intent_id": intent_id,
        "function": func_name,
        "slots": slots,
    }

    if enable_dm:
        for name in ["weather", "music", "maps"]:
            dm_result = await DMFactory.get(name)(func_name, query, slots)
            if dm_result:
                tool_response, nlg = dm_result
                response["tool"] = tool_response
                response["nlg"] = nlg

    cost = time.time() - begin
    response["cost"] = cost

    return response

if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8009, workers=1)
