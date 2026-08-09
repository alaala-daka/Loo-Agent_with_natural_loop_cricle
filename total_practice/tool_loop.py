from langgraph.graph import StateGraph,START,END
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langchain.tools import tool
from langchain.messages import HumanMessage,AIMessage,AnyMessage,SystemMessage
from langgraph.types import Send,Command,
from tavily import TavilyClient
from typing import TypedDict,Annotated
from operator import add
from pydantic import BaseModel,Field
load_dotenv()

chat_model=init_chat_model(
    model="deepseek-v4-flash"
)



class Section(BaseModel):
    name:Annotated[str,Field(description="该报告部分的名称")]
    description:Annotated[str,Field(description="该报告部分描述，包括文章架构，主要内容，文学手法与风格")]

class Sections(BaseModel):
    consistence:Annotated[list[Section],Field(description="报告的各个部分")]


class State(TypedDict):
    topic:str
    total_sections:list[Section]
    completed_section:Annotated[list[Section],add]
    summarized_content:str

class WorkerState(TypedDict):
    section:Section
    completed_section:Annotated[list[Section],add]
    messages:Annotated[AnyMessage,add]

@tool
def web_search(query:str)->str:
    """
    通过web_search进行网络搜索，返回网络搜索结果字符串
    """
    client=TavilyClient()
    answer=client.search(query=query,search_depth="basic",max_results=4)
    content=''
    for ans in answer["results"]:
        content+=ans["title"]+'\n'
        content+=ans["content"]+'\n\n'

    return content

chat_model.bind_tools([web_search])
tool_by_name={'web_search':web_search}

#结构化输出限制
orch=chat_model.with_structured_output(Sections,method='json_mode')


def orchestrator(state:State):
    result=orch.invoke(
        [
            SystemMessage(
                content="-role；你负责根据用户提供的topic拆分需要撰写的文章部分" \
                "-output-requirement:只返回一个json对象，不要输出其他任何内容"\
                "格式：{'sections':[{'name':'报告对应部分名','description':'该报告部分描述，包括文章架构，主要内容，文学手法与风格'}]}"
            ),
            HumanMessage(content=f"报告主题：{state['topic']}")
        ]
    )
    return {
        'total_sections':result.sections
    }

def fan_out(state:State):
    for s in state["total_sections"]:
        return [Send('write_section',{'section':s}) for s in state['completed_section']]

def write_section(state:WorkerState):
    result=chat_model.invoke(
        [
            SystemMessage(content="你负责根据用户提供的,你所分配到的报告部分及其描述撰写该报道部分,在撰写报道前你可以选择使用web_search工具查询相关信息，也可以直接撰写"),
            HumanMessage(content=f'-name={state['section'].name}\n'),
            HumanMessage(content=f'-description={state['section'].description}\n')
        ]
    )
    if result.tool_calls:
        
    return {'completed_section':result.content}

def tool_node()