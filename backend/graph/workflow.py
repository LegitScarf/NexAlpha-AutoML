from typing import Literal
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from ..executor import SandboxExecutor, get_executor
from .nodes import make_nodes
from .state import AutoMLState


def route_after_execution(state: AutoMLState) -> Literal["debug", "package"]:
    """
    Declarative LangGraph router replacing the imperative while-loop.
    Loops back to debugger if execution crashed or fell below threshold (up to max_attempts).
    """
    attempts = state.get("attempts", 0)
    max_attempts = state.get("max_attempts", 5)
    exit_code = state.get("exit_code", 1)

    if attempts >= max_attempts:
        return "package"

    if exit_code != 0:
        return "debug"

    score_key = "r2_score" if state.get("task_type") == "regression" else "accuracy"
    score = state.get("metrics", {}).get(score_key, 0.0)
    if score >= state.get("min_threshold", 0.90):
        return "package"

    return "debug"


def get_checkpointer() -> InMemorySaver:
    """
    Returns InMemorySaver() for v1 multi-user testing via token_id.
    Swap with AsyncPostgresSaver(DATABASE_URL) in v2 for durable persistence.
    """
    return InMemorySaver()


def build_automl_graph(executor: SandboxExecutor | None = None, checkpointer=None):
    resolved_executor = executor or get_executor()
    resolved_checkpointer = checkpointer or get_checkpointer()
    nodes = make_nodes(resolved_executor)

    builder = StateGraph(AutoMLState)
    builder.add_node("profile", nodes["profile"])
    builder.add_node("plan", nodes["plan"])
    builder.add_node("code", nodes["code"])
    builder.add_node("execute", nodes["execute"])
    builder.add_node("debug", nodes["debug"])
    builder.add_node("package", nodes["package"])

    builder.add_edge(START, "profile")
    builder.add_edge("profile", "plan")
    builder.add_edge("plan", "code")
    builder.add_edge("code", "execute")
    builder.add_conditional_edges(
        "execute",
        route_after_execution,
        {
            "debug": "debug",
            "package": "package",
        },
    )
    builder.add_edge("debug", "execute")
    builder.add_edge("package", END)

    return builder.compile(checkpointer=resolved_checkpointer)


# Shared compiled graph instance backed by InMemorySaver()
automl_graph = build_automl_graph()
