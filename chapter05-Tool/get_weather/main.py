import os

import dotenv
from langchain_core.output_parsers import JsonOutputKeyToolsParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI

from tools import get_weather

# 1. 获取当前脚本所在的目录（绝对路径）
script_dir = os.path.dirname(os.path.abspath(__file__))
# 2. 拼接 .env 文件的绝对路径（假设 env 文件和脚本同目录）
env_path = os.path.join(script_dir, "../../.env")
dotenv.load_dotenv(env_path)


chat_model = ChatOpenAI(
    model = "gpt-4o-mini",
    base_url = os.getenv("OPENAI_API_BASE_URL"),
    api_key = os.getenv("OPENAI_API_KEY"),
)

# 绑定get_weather工具
chat_model_with_tools = chat_model.bind_tools([get_weather])

weather_parser = JsonOutputKeyToolsParser(key_name=get_weather.name, first_tool_only=True)

# 获取天气chain 调用链：模型 -> 解析器 -> 工具
get_weather_chain = chat_model_with_tools | weather_parser | get_weather

# 输出prompt_template
prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            '''你将收到一段 JSON 格式的天气数据{weather_json}，请用简洁自然的方式将其转述给用户。
以下是天气 JSON 数据：
请将其转换为中文天气描述，例如：
"北京现在天气：多云，气温 28℃，体感有点闷热（约 32℃），湿度 75%，微风（东南风 2 米/秒），能见度很好，大约 10 公里。建议穿短袖短裤。适合做户外运动。"
'''
        )
    ]
)

output_parser = StrOutputParser()

output_chain = prompt_template | chat_model | output_parser

# 构建完整的chain 调用链 天气查询链 -> 转为字典格式 -> 输出链
full_chain = get_weather_chain | RunnableLambda(lambda x: {"weather_json": x}) | output_chain

print(full_chain.invoke("成都今天的天气如何？"))

