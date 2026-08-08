from typing import Annotated
from langgraph.graph import StateGraph, START, END
from operator import add
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
load_dotenv()
llm=init_chat_model(
    model='deepseek-v4-flash'
)
# 定义用于规划的结构化输出模型
class Section(BaseModel):
    name: str = Field(description="报告部分的名称")
    description: str = Field(description="报告部分的描述")

class Sections(BaseModel):
    sections: list[Section] = Field(description="报告的各个部分")

# 使用结构化输出增强 LLM
planner = llm.with_structured_output(Sections)

# 定义图状态
class State(TypedDict):
    topic: str  # 报告主题
    sections: list[Section]  # 报告部分列表
    completed_sections: Annotated[list, operator.add]  # 完成的部分
    final_report: str  # 最终报告

# 节点
def orchestrator(state: State):
    """协调器，为报告生成计划"""
    
    # 生成查询
    report_sections = planner.invoke(
        [
            SystemMessage(content="为报告生成一个计划。"),
            HumanMessage(content=f"这是报告主题: {state['topic']}"),
        ]
    )
    
    return {"sections": report_sections.sections}

def llm_call(state: State):
    """工作者，写入报告的一个部分"""
    
    # 生成部分内容
    results = []
    for section in state["sections"]:
        section_content = llm.invoke(
            [
                SystemMessage(
                    content="按照提供的名称和描述撰写报告部分。每个部分不要包含前言。使用 Markdown 格式。"
                ),
                HumanMessage(
                    content=f"这是部分名称: {section.name} 和描述: {section.description}"
                ),
            ]
        )
        results.append(section_content.content)
    
    return {"completed_sections": results}

def synthesizer(state: State):
    """合成器，从部分内容合成完整报告"""
    
    # 已完成部分的列表
    completed_sections = state["completed_sections"]
    
    # 格式化已完成的部分为字符串，用作最终部分的上下文
    completed_report_sections = "\n\n---\n\n".join(completed_sections)
    
    return {"final_report": completed_report_sections}

# 构建工作流
orchestrator_worker_builder = StateGraph(State)

# 添加节点
orchestrator_worker_builder.add_node("orchestrator", orchestrator)
orchestrator_worker_builder.add_node("llm_call", llm_call)
orchestrator_worker_builder.add_node("synthesizer", synthesizer)

# 添加边来连接节点
orchestrator_worker_builder.add_edge(START, "orchestrator")
orchestrator_worker_builder.add_edge("orchestrator", "llm_call")
orchestrator_worker_builder.add_edge("llm_call", "synthesizer")
orchestrator_worker_builder.add_edge("synthesizer", END)

# 编译工作流
orchestrator_worker = orchestrator_worker_builder.compile()

# 显示工作流
from IPython.display import display, Image
display(Image(orchestrator_worker.get_graph().draw_mermaid_png()))

# 调用
state = orchestrator_worker.invoke({"topic": "创建关于 LLM 缩放定律的报告"})

from IPython.display import Markdown
Markdown(state["final_report"])