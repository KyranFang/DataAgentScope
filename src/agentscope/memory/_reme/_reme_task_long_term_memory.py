# -*- coding: utf-8 -*-
"""Task memory implementation using ReMe library.

This module provides a task memory implementation that integrates
with the ReMe library to learn from execution trajectories and
retrieve relevant task experiences.

"""
from typing import Any

from ._reme_long_term_memory_base import ReMeLongTermMemoryBase
from ..._logging import logger
from ...message import Msg, TextBlock
from ...tool import ToolResponse

import json

class ReMeTaskLongTermMemory(ReMeLongTermMemoryBase):
    """Task memory implementation using ReMe library.

    Task memory learns from execution trajectories and provides
    retrieval of relevant task experiences.

    """

    async def record_to_memory(
        self,
        thinking: str,
        content: list[str],
        **kwargs: Any,
    ) -> ToolResponse:
        """Record task execution experiences and learnings.

        Record task execution experiences and learnings to long-term
        memory.

        Use this function to save valuable task-related knowledge that
        can help with future similar tasks. This enables learning from
        experience and improving over time.

        When to record:

        - After solving technical problems or completing tasks
        - When discovering useful techniques or approaches
        - After implementing solutions with specific steps
        - When learning best practices or important lessons

        What to record: Be detailed and actionable. Include:

        - Task description and context
        - Step-by-step execution details
        - Specific techniques and methods used
        - Results, outcomes, and effectiveness
        - Lessons learned and considerations

        Args:
            thinking (`str`):
                Your reasoning about why this task experience is valuable
                and what makes it worth remembering for future reference.
            content (`list[str]`):
                List of specific task insights to remember. Each string
                should be a clear, actionable piece of information.
                Examples: ["Add indexes on WHERE clause columns to speed
                up queries", "Use EXPLAIN ANALYZE to identify missing
                indexes"].
            **kwargs (`Any`):
                Additional keyword arguments. Can include 'score' (float)
                to indicate the quality/success of this approach
                (default: 1.0).

        Returns:
            `ToolResponse`:
                Confirmation message indicating successful memory
                recording.
        """
        logger.info(
            "[ReMeTaskMemory] Entering record_to_memory - "
            "thinking: %s, content: %s, kwargs: %s",
            thinking,
            content,
            kwargs,
        )

        if not self._app_started:
            raise RuntimeError(
                "ReMeApp context not started. "
                "Please use 'async with' to initialize the app.",
            )

        try:
            # Prepare messages for task memory recording
            messages = []

            # Add thinking as a user message if provided
            if thinking:
                messages.append(
                    {
                        "role": "user",
                        "content": thinking,
                    },
                )

            # Add content items as user-assistant pairs
            for item in content:
                messages.append(
                    {
                        "role": "user",
                        "content": item,
                    },
                )
                # Add a simple assistant acknowledgment
                messages.append(
                    {
                        "role": "assistant",
                        "content": "Task information recorded.",
                    },
                )

            result = await self.app.async_execute(
                name="summary_task_memory",
                workspace_id=self.workspace_id,
                trajectories=[
                    {
                        "messages": messages,
                        "score": kwargs.pop("score", 1.0),
                    },
                ],
                **kwargs,
            )

            # Extract metadata if available
            summary_text = (
                f"Successfully recorded {len(content)} task memory/memories."
            )

            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=summary_text,
                    ),
                ],
                metadata={"result": result},
            )

        except Exception as e:
            logger.exception("Error recording task memory: %s", str(e))
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"Error recording task memory: {str(e)}",
                    ),
                ],
            )

    async def retrieve_from_memory(
        self,
        keywords: list[str],
        limit: int = 5,
        **kwargs: Any,
    ) -> ToolResponse:
        """Search and retrieve relevant task experiences.

        Search and retrieve relevant task experiences from long-term
        memory.

        IMPORTANT: You should call this function BEFORE attempting to
        solve problems or answer technical questions. This ensures you
        leverage experiences and proven solutions rather than
        starting from scratch.

        Use this when:
        - Asked to solve a technical problem or implement a solution
        - Asked for recommendations, best practices, or approaches
        - Asked "what do you know about...?" or "have you seen this
          before?"
        - Dealing with tasks that may be similar to experiences
        - Need to recall specific techniques or methods

        Benefits of retrieving first:
        - Learn from past successes and mistakes
        - Provide more accurate, battle-tested solutions
        - Avoid reinventing the wheel
        - Give consistent, informed recommendations

        Args:
            keywords (`list[str]`):
                Keywords describing the task or problem domain. Be
                specific and use technical terms. Examples:
                ["database optimization", "slow queries"], ["API design",
                "rate limiting"], ["code refactoring", "Python"].
            limit (`int`, optional):
                The maximum number of memories to retrieve per search, i.e.,
                the number of memories to retrieve for each keyword. Defaults
                to 5.
            **kwargs (`Any`):
                Additional keyword arguments. Can include 'top_k' (int)
                to specify number of experiences to retrieve
                (default: 3).

        Returns:
            `ToolResponse`:
                Retrieved task experiences and learnings. If no relevant
                experiences found, you'll receive a message indicating
                that.
        """
        logger.info(
            "[ReMeTaskMemory] Entering retrieve_from_memory - "
            "keywords: %s, kwargs: %s",
            keywords,
            kwargs,
        )

        if not self._app_started:
            raise RuntimeError(
                "ReMeApp context not started. "
                "Please use 'async with' to initialize the app.",
            )

        try:
            results = []

            # Search for each keyword
            for keyword in keywords:
                result = await self.app.async_execute(
                    name="retrieve_task_memory",
                    workspace_id=self.workspace_id,
                    query=keyword,
                    top_k=limit,
                    **kwargs,
                )

                # Extract the answer from the result
                answer = result.get("answer", "")
                if answer:
                    results.append(f"Keyword '{keyword}':\n{answer}")

            # Combine all results
            if results:
                combined_text = "\n\n".join(results)
            else:
                combined_text = (
                    "No task experiences found for the given keywords."
                )

            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=combined_text,
                    ),
                ],
            )

        except Exception as e:
            logger.exception("Error retrieving task memory: %s", str(e))
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"Error retrieving task memory: {str(e)}",
                    ),
                ],
            )

    async def record(
        self,
        msgs: Msg | list[Msg | None] | list[list[Msg | None]],
        **kwargs: Any,
    ) -> None:
        """Record the content to the task memory.

        This method converts AgentScope messages to ReMe's format and
        records them as a task execution trajectory.

        Args:
            msgs (`Msg | list[Msg | None] | list[list[Msg | None]]`):
                The messages or trajectories to record to memory.
            **kwargs (`Any`):
                Additional keyword arguments for the recording.
                Can include 'score' (float) for trajectory scoring
                (default: 1.0).
        """
        def build_messages(msg_list: list[Msg]) -> list[dict[str, Any]]:
            messages: list[dict[str, Any]] = []
            observation_map: dict[str, str] = {}
            for m in msg_list:
                if not m or not isinstance(m.content, list):
                    continue

                for block in m.content:
                    if (
                        isinstance(block, dict)
                        and block.get("type") == "tool_result"
                    ):
                        call_id = block.get("id")
                        if not call_id:
                            continue

                        out = block.get("output", block.get("content", ""))
                        result_text = ""
                        if isinstance(out, list):
                            result_text = "\n".join(
                                [
                                    o.get("text", "")
                                    for o in out
                                    if isinstance(o, dict)
                                ],
                            )
                        else:
                            result_text = str(out)

                        observation_map[call_id] = result_text

            for m in msg_list:
                if not m:
                    continue
                if (
                    isinstance(m.content, list)
                    and any(
                        b.get("type") == "tool_result"
                        for b in m.content
                        if isinstance(b, dict)
                    )
                ):
                    continue

                item: dict[str, Any] = {
                    "role": m.role,
                    "content": "",
                    "tool_calls": [],
                }
                text_parts: list[str] = []

                raw = m.content
                if isinstance(raw, str):
                    text_parts.append(raw)
                elif isinstance(raw, list):
                    for block in raw:
                        if not isinstance(block, dict):
                            continue
                        b_type = block.get("type")

                        if b_type == "text":
                            text_parts.append(block.get("text", ""))

                        elif block.get("name") == "think":
                            thought = block.get("input", {}).get("thought", "")
                            if thought:
                                text_parts.append(
                                    f"<thinking>{thought}</thinking>",
                                )

                        elif b_type == "tool_use":
                            call_id = block.get("id")
                            tool_call_obj = {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": block.get("name"),
                                    "arguments": json.dumps(
                                        block.get("input", {}),
                                    ),
                                },
                                "output": observation_map.get(call_id, ""),
                            }
                            item["tool_calls"].append(tool_call_obj)

                item["content"] = "\n".join(text_parts)

                if not item["tool_calls"]:
                    del item["tool_calls"]

                if item.get("content") or item.get("tool_calls"):
                    messages.append(item)

            return messages

        if isinstance(msgs, Msg):
            trajectories: list[list[Msg | None]] = [[msgs]]
        elif isinstance(msgs, list):
            if not msgs:
                return
            if all(isinstance(_, Msg) or _ is None for _ in msgs):
                trajectories = [msgs]
            elif all(isinstance(_, list) for _ in msgs):
                trajectories = []
                for trajectory in msgs:
                    if isinstance(trajectory, Msg):
                        trajectories.append([trajectory])
                    elif isinstance(trajectory, list):
                        trajectories.append(trajectory)
                    else:
                        raise TypeError(
                            "Each trajectory must be a list of Msg objects.",
                        )
            else:
                raise TypeError(
                    "The input messages must be Msg, list[Msg], or list[list[Msg]].",
                )
        else:
            raise TypeError(
                "The input messages must be Msg, list[Msg], or list[list[Msg]].",
            )

        normalized_trajectories: list[list[Msg]] = []
        for trajectory in trajectories:
            msg_list = [_ for _ in trajectory if _]
            if not msg_list:
                continue
            if not all(isinstance(_, Msg) for _ in msg_list):
                raise TypeError(
                    "The input messages must be a list of Msg objects.",
                )
            normalized_trajectories.append(msg_list)

        if not normalized_trajectories:
            return

        if not self._app_started:
            raise RuntimeError(
                "ReMeApp context not started. "
                "Please use 'async with' to initialize the app.",
            )

        try:
            trajectories_payload: list[dict[str, Any]] = []
            score_input = kwargs.pop("score", None)
            if not isinstance(score_input, (list, tuple)):
                raise TypeError(
                    "score must be a list of numbers matching trajectories length.",
                )
            if len(score_input) != len(normalized_trajectories):
                raise TypeError(
                    "score list length must match trajectories length.",
                )
            scores = [float(_) for _ in score_input]

            for msg_list, score in zip(normalized_trajectories, scores):
                messages = build_messages(msg_list)
                if not messages:
                    continue
                trajectories_payload.append(
                    {
                        "messages": messages,
                        "score": score,
                    },
                )

            if not trajectories_payload:
                return

            await self.app.async_execute(
                name="summary_task_memory",
                workspace_id=self.workspace_id,
                trajectories=trajectories_payload,
                **kwargs,
            )

        except Exception as e:
            # Log the error but don't raise to maintain compatibility
            logger.exception(
                "Error recording messages to task memory: %s",
                str(e),
            )
            import warnings

            warnings.warn(
                f"Error recording messages to task memory: {str(e)}",
            )

    async def retrieve(
        self,
        msg: Msg | list[Msg] | None,
        limit: int = 5,
        **kwargs: Any,
    ) -> str:
        """Retrieve relevant task experiences from memory.

        Args:
            msg (`Msg | list[Msg] | None`):
                The message to search for relevant task experiences.
            limit (`int`, optional):
                The maximum number of memories to retrieve per search, i.e.,
                the number of memories to retrieve for the message. If the
                message is a list of messages, the limit applies to each
                message. If the message is a single message, the limit is the
                total number of memories to retrieve for that message. Defaults
                to 3.
            **kwargs (`Any`):
                Additional keyword arguments.

        Returns:
            `str`:
                The retrieved task experiences as a string.
        """
        if msg is None:
            return ""

        if isinstance(msg, Msg):
            msg = [msg]

        if not isinstance(msg, list) or not all(
            isinstance(_, Msg) for _ in msg
        ):
            raise TypeError(
                "The input message must be a Msg or a list of Msg objects.",
            )

        if not self._app_started:
            raise RuntimeError(
                "ReMeApp context not started. "
                "Please use 'async with' to initialize the app.",
            )

        try:
            # Only use the last message's content for retrieval
            last_msg = msg[-1]
            query = ""

            if isinstance(last_msg.content, str):
                query = last_msg.content
            elif isinstance(last_msg.content, list):
                # Extract text from content blocks
                content_parts = []
                for block in last_msg.content:
                    if isinstance(block, dict) and "text" in block:
                        content_parts.append(block["text"])
                    elif isinstance(block, dict) and "thinking" in block:
                        content_parts.append(block["thinking"])
                query = "\n".join(content_parts)

            if not query:
                return ""

            # Retrieve using the query from the last message
            result = await self.app.async_execute(
                name="retrieve_task_memory",
                workspace_id=self.workspace_id,
                query=query,
                top_k=limit,
                **kwargs,
            )

            return result.get("answer", "")

        except Exception as e:
            logger.exception("Error retrieving task memory: %s", str(e))
            import warnings

            warnings.warn(f"Error retrieving task memory: {str(e)}")
            return ""
