"""Success extraction operation for task memory generation.

This module provides operations to extract task memories from successful
trajectories, identifying patterns and strategies that lead to success.
"""

from typing import List

from flowllm.core.context import C
from flowllm.core.enumeration import Role
from flowllm.core.op import BaseAsyncOp
from flowllm.core.schema import Message as FlowMessage
from loguru import logger

from reme_ai.schema import Message, Trajectory
from reme_ai.schema.memory import BaseMemory, PatternMemory
from reme_ai.utils.op_utils import merge_messages_content, parse_json_experience_response, get_trajectory_context


@C.register_op()
class PatternSuccessExtractionOp(BaseAsyncOp):
    """Extract PatternMemory from workflow steps or abstracted trajectories."""

    """Extract task memories from successful trajectories.

    This operation analyzes successful trajectories (or their segments) to
    extract reusable patterns, strategies, and best practices that can be
    applied to similar future tasks.
    """

    file_path: str = __file__

    async def async_execute(self):
        """Extract task memories from successful trajectories"""
        success_trajectories: List[Trajectory] = self.context.success_trajectories

        if not success_trajectories:
            logger.info("No success trajectories found for extraction")
            return

        logger.info(f"Extracting pattern memories from {len(success_trajectories)} successful trajectories")

        success_pattern_memories = []

        # Process trajectories
        for trajectory in success_trajectories:
            pattern_memories = await self._extract_success_pattern_memory(trajectory.messages, trajectory)
            success_pattern_memories.extend(pattern_memories)

        logger.info(f"Extracted {len(success_pattern_memories)} success pattern memories")

        # Add pattern memories to context
        self.context.success_pattern_memories = success_pattern_memories

    async def _extract_success_pattern_memory(
        self,
        steps: List[Message],
        trajectory: Trajectory,
    ) -> List[BaseMemory]:
        """Extract pattern memory from successful step sequences"""
        step_content = merge_messages_content(steps)
        context = get_trajectory_context(trajectory, steps)

        prompt = self.prompt_format(
            prompt_name="success_pattern_memory_prompt",
            query=trajectory.metadata.get("query", ""),
            step_sequence=step_content,
            context=context,
            outcome="successful",
        )

        def parse_pattern_memories(message: Message) -> List[BaseMemory]:
            pattern_memories_data = parse_json_experience_response(message.content)
            pattern_memories = []

            for pm_data in pattern_memories_data:
                pattern_memory = PatternMemory(
                    workspace_id=self.context.get("workspace_id", ""),
                    when_to_use=pm_data.get("when_to_use", pm_data.get("condition", "")),
                    content=pm_data.get("experience", ""),
                    author=getattr(self.llm, "model_name", "system"),
                    metadata=pm_data,
                )
                pattern_memories.append(pattern_memory)

            return pattern_memories

        return await self.llm.achat(
            messages=[FlowMessage(role=Role.USER, content=prompt)],
            callback_fn=parse_pattern_memories,
        )
