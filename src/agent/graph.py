"""Polaris Agent Graph — command interception → needle → agent ⇄ tools."""

import logging
import threading
from langgraph.graph import StateGraph, END
from src.agent.state import AgentState
from src.agent.executor import agent_node, tool_node, should_continue
from src.session.commands import handle_command
from src.session.manager import get_session_manager
from src.core.tools.registry import ToolRegistry

logger = logging.getLogger("polaris.needle")


def command_node(state: AgentState) -> dict:
    """Pre-processing: intercept /commands, handle confirm/cancel, pass through."""
    messages = state.get("messages", [])
    if not messages:
        return {}

    last_msg = messages[-1]
    content = last_msg.content if hasattr(last_msg, "content") else ""
    # 多模态消息 content 为 list，提取文本部分
    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text_parts.append(part.get("text", ""))
        content = " ".join(text_parts)
    stripped = content.strip() if isinstance(content, str) else ""

    # Handle pending action confirmation
    pending = state.get("pending_action")
    if pending:
        if stripped in ("确认", "yes", "ok", "确定"):
            registry = ToolRegistry.get_instance()
            tool = registry.get(pending["target_tool"])
            if tool:
                try:
                    result = tool.invoke(pending["params"])
                    result_str = str(result) if not isinstance(result, str) else result
                except Exception as e:
                    from src.core.errors import format_tool_error
                    result_str = format_tool_error(e)
            else:
                from src.core.errors import NotFoundError, format_tool_error
                result_str = format_tool_error(NotFoundError(f"未找到工具：{pending['target_tool']}"))
            return {"pending_action": None, "messages": [], "final_response": result_str}
        elif stripped in ("取消", "cancel", "no"):
            return {"pending_action": None, "messages": [], "final_response": "已取消操作。"}
        else:
            # User said something else — implicit cancel, pass through
            return {"pending_action": None}

    # Handle /commands
    if stripped.startswith("/"):
        session_mgr = get_session_manager()
        channel = state.get("channel", "default")
        response = handle_command(stripped, session_mgr, channel)
        if response:
            if stripped == "/reset":
                session_mgr.reset_active(channel)
            return {"messages": [], "final_response": response}

    return {}


def needle_node(state: AgentState) -> dict:
    """Try fast tool call via needle (bypass LLM)."""
    messages = state.get("messages", [])
    if not messages:
        return {}

    # Extract query text
    last_msg = messages[-1]
    content = last_msg.content if hasattr(last_msg, "content") else ""
    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text_parts.append(part.get("text", ""))
        content = " ".join(text_parts)
    query = content.strip() if isinstance(content, str) else ""
    if not query:
        return {}

    # Skip needle for multi-turn context (need LLM reasoning)
    if len(messages) > 4:
        return {}

    from src.tools.needle_router import try_quick_call
    all_tools = ToolRegistry.get_instance().list_tools()
    call = try_quick_call(query, all_tools)
    if not call:
        return {}

    # Execute tool directly
    tool_name = call["name"]
    tool_args = call.get("arguments", {})
    tool = ToolRegistry.get_instance().get(tool_name)
    if not tool:
        return {}

    try:
        result = tool.invoke(tool_args)
        result_str = str(result) if not isinstance(result, str) else result
    except Exception as e:
        from src.core.errors import format_tool_error
        result_str = format_tool_error(e)

    logger.info(f"needle quick: {tool_name}({tool_args}) → {result_str[:80]}")
    return {"final_response": result_str}


def should_end_after_command(state: AgentState) -> str:
    if state.get("final_response"):
        return "end"
    return "needle"


def should_end_after_needle(state: AgentState) -> str:
    if state.get("final_response"):
        return "end"
    return "agent"


def build_agent_graph() -> StateGraph:
    builder = StateGraph(AgentState)

    builder.add_node("command", command_node)
    builder.add_node("needle", needle_node)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)

    builder.set_entry_point("command")

    builder.add_conditional_edges(
        "command",
        should_end_after_command,
        {"needle": "needle", "end": END},
    )

    builder.add_conditional_edges(
        "needle",
        should_end_after_needle,
        {"agent": "agent", "end": END},
    )

    builder.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "end": END},
    )
    builder.add_edge("tools", "agent")

    return builder.compile()


_compiled_agent = None
_agent_lock = threading.Lock()


def get_agent():
    global _compiled_agent
    if _compiled_agent is None:
        with _agent_lock:
            if _compiled_agent is None:
                _compiled_agent = build_agent_graph()
    return _compiled_agent
