import asyncio
import json
import os
import sys

from flowllm.core.context import FlowContext

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from reme_ai.schema.memory import InsightMemory, PatternMemory, TrajectoryMemory, TrajectoryStep, WorkflowMemory
from reme_ai.summary.task.insight_extraction_op import InsightExtractionOp
from reme_ai.summary.task.pattern_extraction_op import PatternExtractionOp
from reme_ai.summary.task.trajectory_extraction_op import TrajectoryExtractionOp
from reme_ai.summary.task.workflow_extraction_op import WorkflowExtractionOp


async def main() -> None:
    """Run a proof-of-execution for new atomic memory types and ops."""
    demo_trajectory = {
        "messages": [
            {"role": "user", "content": "Search for a short overview of a company."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "name": "web_search",
                        "arguments": '{"query": "company overview"}',
                    },
                ],
                "tool_call_id": "",
            },
            {
                "role": "tool",
                "content": "Traceback (most recent call last):\nValueError: Invalid query parameter",
                "tool_calls": [],
                "tool_call_id": "call_1",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_2",
                        "type": "function",
                        "name": "web_search",
                        "arguments": '{"query": "Company overview site:example.com"}',
                    },
                ],
                "tool_call_id": "",
            },
            {
                "role": "tool",
                "content": "- Result 1: ...\n- Result 2: ...\n- Result 3: ...",
                "tool_calls": [],
                "tool_call_id": "call_2",
            },
            {"role": "assistant", "content": "Here is a concise overview based on the search results."},
        ],
        "score": 1.0,
        "metadata": {"query": "Search for a short overview of a company."},
    }

    context = FlowContext(
        workspace_id="test_workspace_new_memory",
        trajectories=[demo_trajectory],
        keep_full_history=False,
    )

    trajectory_memory_example = TrajectoryMemory(
        workspace_id="test_workspace_new_memory",
        when_to_use="When needing to audit an agent run",
        content="Trajectory example",
        is_golden_path=True,
        steps=[
            TrajectoryStep(index=0, action={"type": "tool_call", "tool_name": "web_search"}, abstracted_observation=""),
        ],
        author="system",
    )
    insight_memory_example = InsightMemory(
        workspace_id="test_workspace_new_memory",
        key="web_search|ValueError",
        when_to_use="When web_search fails with ValueError",
        content="Validate query arguments and retry with a minimal reproducible input.",
        author="system",
    )
    workflow_memory_example = WorkflowMemory(
        workspace_id="test_workspace_new_memory",
        when_to_use="When running a search-based workflow",
        content="Workflow example",
        steps=["Define query", "Run search", "Summarize results"],
        author="system",
    )
    pattern_memory_example = PatternMemory(
        workspace_id="test_workspace_new_memory",
        when_to_use="When tasks need iterative tool use",
        pattern="Decompose → Execute → Summarize → Validate",
        content="Break tasks into subgoals, use tools for each, summarize, then validate.",
        author="system",
    )

    print("=== Instantiate new Memory classes ===")
    print(trajectory_memory_example.model_dump_json(indent=2))
    print(insight_memory_example.model_dump_json(indent=2))
    print(workflow_memory_example.model_dump_json(indent=2))
    print(pattern_memory_example.model_dump_json(indent=2))

    print("\n=== Run new Ops with dummy chat history (LLM disabled) ===")
    await TrajectoryExtractionOp(enable_llm=False).async_call(context=context)
    await InsightExtractionOp(enable_llm=False).async_call(context=context)
    await WorkflowExtractionOp(enable_llm=False).async_call(context=context)
    await PatternExtractionOp(enable_llm=False).async_call(context=context)

    memory_list = context.response.metadata.get("memory_list", [])
    print(json.dumps([m.model_dump() for m in memory_list], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
