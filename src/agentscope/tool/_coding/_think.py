# -*- coding: utf-8 -*-
# pylint: disable=unused-argument
"""The log thought tool in agentscope."""

from typing import Any

from ...message import TextBlock
from .._response import ToolResponse


async def log_thought(
    thought: str,
    **kwargs: Any,
) -> ToolResponse:
    """Log the thought process, reasoning, or plan of the agent.

    *** CRITICAL USAGE PROTOCOL ***
    1. You can call this tool `log_thought` to articulate your pipeline plan.
       and reasoning steps BEFORE you call any other functional tools
       (like `execute_python_code` or `terminate`).
    2. Do NOT execute code directly without logging your thought first.
    3. Use this to break down complex problems into steps.

    Args:
        thought (`str`):
            The detailed content of your thought, reasoning, or step-by-step plan.

    Returns:
        `ToolResponse`:
            The response confirming that the thought has been recorded.
    """
    # The value of this tool lies in the input 'thought' being saved
    # to the memory/history via the tool call itself.
    
    return ToolResponse(
        content=[
            TextBlock(
                type="text",
                text='',
            ),
        ],
    )