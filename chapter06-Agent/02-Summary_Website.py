from langchain_classic import hub
from langchain_classic.agents import create_openai_tools_agent, AgentExecutor
from langchain_community.agent_toolkits import PlayWrightBrowserToolkit
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_community.tools.playwright.utils import create_sync_playwright_browser
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
import dotenv
import os

# 加载环境变量
dotenv.load_dotenv()

"""
使用 同步 Playwright Agent（Jupyter 稳定版）
"""
@tool
def summarize_website(url: str) -> str:
    """
    访问指定网站并返回内容总结
    :param url: 要访问和总结的网页URL
    :return: 网页正文内容的总结，若失败则返回错误信息
    """
    sync_browser = None
    try:
        # 创建同步浏览器实例
        sync_browser = create_sync_playwright_browser()
        # 工具包/工具创建逻辑
        toolkit = PlayWrightBrowserToolkit.from_browser(sync_browser)
        tools = toolkit.get_tools()
        # 拉取提示模板
        prompt_template = hub.pull("hwchase17/openai-tools-agent")

        # 大模型实例化
        llm = ChatOpenAI(
            model="gpt-4o-mini",
            base_url=os.getenv("OPENAI_API_BASE_URL"),
            api_key=os.getenv("OPENAI_API_KEY"),
            temperature=0  # 总结更稳定
        )

        # 代理/执行器创建
        agent = create_openai_tools_agent(llm, tools, prompt_template)
        agent_executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
            handle_parsing_errors="请按要求简洁总结网页正文内容"
        )

        res = agent_executor.invoke({
            "input": f"访问这个网站 {url} 并帮我详细总结这个网页的正文内容，评论交流区、版权信息、友情链接、广告等无关内容不要总结，只保留核心功能/介绍信息。"
        })

        return res.get("output", "无法获取网页内容")
    except Exception as e:
        return f"总结网站工具调用失败：{str(e)}"
    finally:
        if sync_browser:
            sync_browser.close()

@tool
def save_file(summary: str) -> str:
    """
    将文本内容生成为md文件
    :param summary: 需要保存为文件的内容
    :return: 保存成功的文件名路径信息
    """
    # 相对路径
    filename = "summary_files/summary.md"
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w", encoding="utf-8") as f:
        f.write("# 网页内容总结\n\n")
        f.write(summary)
    # 返回绝对路径，方便直接查看
    return f"已成功保存至：{os.path.abspath(filename)}"

# MD格式优化链（逻辑完全不变）
f_prompt_template = ChatPromptTemplate.from_template(
    """请优化以下网站总结内容，使其适配Markdown文件格式：
1. 合理使用二级标题（##）、三级标题（###）区分模块
2. 核心功能用无序列表（-）展示，简洁明了
3. 去除冗余表述，保留核心信息
4. 段落之间空一行，提升可读性

原始总结：
{summary}

优化后MD格式内容："""
)

f_llm = ChatOpenAI(
    model="gpt-4o-mini",
    base_url=os.getenv("OPENAI_API_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0
)

f_parser = StrOutputParser()
f_chain = f_prompt_template | f_llm | f_parser

# 最终链式调用（逻辑不变，同步版本自动适配）
final_chain = summarize_website | RunnableLambda(lambda x: {"summary": x}) | f_chain | save_file

result = final_chain.invoke({"url": "https://www.aippt.cn"})
# 打印最终结果（保存文件的路径）
print(result)