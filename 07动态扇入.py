from typing import Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from operator import add
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
import sys

# 中文 Windows 控制台默认 GBK，打印含中文/Markdown 的结果会报 UnicodeEncodeError，先切到 UTF-8
sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()

llm = init_chat_model(model="deepseek-v4-flash")

# 用于规划章节的结构化输出模型
class Section(BaseModel):
    name: str = Field(description="报告部分的名称")
    description: str = Field(description="报告部分的描述")

class Sections(BaseModel):
    sections: list[Section] = Field(description="报告的各个部分")

# DeepSeek 思考模式禁用了强制 tool_choice（默认 function_calling 方式会报 400），
# 所以用 json_mode，并把期望的 JSON 结构写进提示词里，补足 schema 校验
planner = llm.with_structured_output(Sections, method="json_mode")

# 主图状态：sections 的数量是运行时才知道的（动态扇出的前提）
class State(TypedDict):
    topic: str
    sections: list[Section]  # 规划出的章节列表
    completed_sections: Annotated[list[str], add]  # 并行 worker 各自追加，靠 reducer 合并
    final_report: str

# 每个 worker 任务独立看到的状态：payload 只带自己的 section，不共享整个主状态
class WorkerState(TypedDict):
    section: Section
    completed_sections: Annotated[list[str], add]

# 节点

def orchestrator(state: State):
    """协调器：规划出章节列表"""
    result = planner.invoke(
        [
            SystemMessage(
                content="为下面的报告主题生成章节规划。只返回一个 JSON 对象，不要输出任何其他内容，"
                        '格式必须为 {"sections": [{"name": "章节名", "description": "章节描述"}, ...]}'
            ),
            HumanMessage(content=f"报告主题: {state['topic']}"),
        ]
    )
    return {"sections": result.sections}


def fan_out(state: State):
    """动态扇出：为每个章节派一个并行 worker 任务（数量由运行时决定）"""
    return [Send("write_section", {"section": s}) for s in state["sections"]]


def write_section(state: WorkerState):
    """工作者：只负责自己那一章（每个任务持有不同的 payload，互不干扰）"""
    content = llm.invoke(
        [
            SystemMessage(content="按照名称和描述撰写报告章节，使用 Markdown 格式，不要包含前言。"),
            HumanMessage(
                content=f"章节名称: {state['section'].name}\n描述: {state['section'].description}"
            ),
        ]
    )
    return {"completed_sections": [content.content]}  # 追加进共享 channel


def synthesizer(state: State):
    """合成器（扇入）：等所有 worker 完成后，把各章汇总成完整报告"""
    return {"final_report": "\n\n---\n\n".join(state["completed_sections"])}


# 构建工作流
builder = StateGraph(State)
builder.add_node("orchestrator", orchestrator)
builder.add_node("write_section", write_section)
builder.add_node("synthesizer", synthesizer)

builder.add_edge(START, "orchestrator")
builder.add_conditional_edges("orchestrator", fan_out, ["write_section"])  # 返回 Send 列表 → 动态扇出
builder.add_edge("write_section", "synthesizer")  # 所有 worker 完成后 synthesizer 才执行（扇入 barrier）
builder.add_edge("synthesizer", END)

workflow = builder.compile()

# 打印图结构（纯文本 Mermaid，无需网络）
print(workflow.get_graph().draw_mermaid())

# 调用
state = workflow.invoke({"topic": "创建关于 LLM 缩放定律的报告"})
print(state["final_report"])
