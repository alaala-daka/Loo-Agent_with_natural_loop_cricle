from langchain.tools import tool
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
load_dotenv()

model=init_chat_model(
    model='deepseek-v4-flash',
    temperature=0,
    max_retries=3
)

#tool define

@tool
def get_weather(a:str)->str:
    """
    获得'a'处的天气情况

    参数：
        'a'是一个地名字符串
    """
    return 'sunny'

@tool
def get_location()->str:
    """
    获得当前位置信息
    """

    return 'Chongqing'

tools=[get_location,get_weather]
tools_by_name={tool.name:tool for tool in tools}
model_with_tools=model.bind_tools(tools)
from langchain.messages import AnyMessage
from typing import Annotated,TypedDict
import operator
class MessagesState(TypedDict):
    messages:Annotated[list[AnyMessage],operator.add]
    llm_call:int
from langchain.messages import SystemMessage

def llm_call(state:dict):
    """LLM决定是否调用工具"""
    return {
        "messages":[
            model_with_tools.invoke(
                [
                    {'role':'system','content':'你是一个服装穿搭大师'}
                ]
                + state['messages']
            )
        ],
        "llm_call":state.get("llm_call",0)+1
    }
from langchain.messages import ToolMessage
def tool_node(state:dict):
    """工具执行调用节点"""
    result=[]#用于存储observation
    for tool_call in state["messages"][-1].tool_calls:
        tool_func=tools_by_name[tool_call["name"]]
        observation=tool_func.invoke(tool_call['args'])
        result.append(ToolMessage(content=observation,tool_call_id=tool_call["id"]))
    return {'messages':result}
from typing import Literal
from langgraph.graph import StateGraph,START,END

#开始图构建

#01路由构建

def keep_or_out(state:MessagesState)->Literal["tool_node",END]:
    last_mes=state["messages"][-1]
    if not getattr(last_mes,'tool_calls',[]):
        return END
    else:
        return "tool_node"

#02图构建
agent_graphs=StateGraph(MessagesState)
agent_graphs.add_node("llm_call",llm_call)
agent_graphs.add_node("tool_node",tool_node)

#03边添加
agent_graphs.add_edge(START,'llm_call')
agent_graphs.add_conditional_edges('llm_call',keep_or_out,["tool_node",END])
agent_graphs.add_edge('tool_node','llm_call')

#编译代理
agent=agent_graphs.compile()

from langchain.messages import HumanMessage
messages=[HumanMessage(content="今天穿什么衣服好")]
mess=agent.invoke({'messages':messages})
for m in mess['messages']:
    m.pretty_print()
