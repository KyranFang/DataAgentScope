# -*- coding: utf-8 -*-
# pylint: disable=unused-argument
"""The terminate tool in agentscope."""

from typing import Any

from ...message import TextBlock
from .._response import ToolResponse


async def terminate(
    output: str,
    **kwargs: Any,
) -> ToolResponse:
    """Terminate the task and submit the final answer or output file path.

    Use this tool IMMEDIATELY when you have obtained the final answer or
    generated the required output file. This signals the end of the
    interaction.

    Args:
        output (`str`):
            The exact final answer string or the relative path to the
            output file (e.g., "result.csv", "analysis.png").
            CRITICAL: Do not include any verbose explanation, context,
            or markdown formatting. Just the raw answer or filename.

    Returns:
        `ToolResponse`:
            The response containing the final output content.
    """
    return ToolResponse(
        content=[
            TextBlock(
                type="text",
                text=str(output),
            ),
        ],
    )