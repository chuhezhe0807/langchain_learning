import json
import os

import dotenv
import httpx
from langchain_core.tools import tool

# 1. 获取当前脚本所在的目录（绝对路径）
script_dir = os.path.dirname(os.path.abspath(__file__))
# 2. 拼接 .env 文件的绝对路径（假设 env 文件和脚本同目录）
env_path = os.path.join(script_dir, "weather_assistant.env")
dotenv.load_dotenv(env_path, verbose=True)

@tool
def get_weather(location: str) -> str:
    """
    查询即时天气函数

    :param location: 必要参数，字符串类型，用于表示查询天气的具体城市名称。
                注意，中国的城市需要用对应城市的英文名称代替，例如如果需要查询北京市天气，
                则 loc 参数需要输入 'Beijing'。
    :return: OpenWeather API 查询即时天气的结果。
             返回结果对象类型为解析之后的 JSON 格式对象，并用字符串形式进行表示，
             其中包含了全部重要的天气信息。
    """

    # 获取天气信息
    response = httpx.get(
        url=os.getenv("OPENWEATHER_BASE_URL"),
        params={
            "q": location,
            "appid": os.getenv("OPENWEATHER_API_KEY"),
            "lang": "zh_cn",
            "units": "metric" # 单位为摄氏度
        }
    )

    # 解析相应内容为JSON，并序列化字符串返回
    data = response.json()
    return json.dumps(data)