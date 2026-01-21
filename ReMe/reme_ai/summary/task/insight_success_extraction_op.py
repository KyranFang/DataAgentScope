"""Success extraction operation for insight memory generation.

This module provides operations to extract insight memories from successful
trajectories, especiallys sub trajectories corresponding to successful sub goals, 
identifying patterns and strategies that lead to success.

"""

from typing import List

from flowllm.core.context import C
from flowllm.core.enumeration import Role
from flowllm.core.op import BaseAsyncOp
from flowllm.core.schema import Message as FlowMessage
from loguru import logger

from reme_ai.schema import Message, Trajectory
from reme_ai.schema.memory import BaseMemory, InsightMemory
from reme_ai.utils.op_utils import merge_messages_content, parse_json_experience_response, get_trajectory_context

@C.register_op()
class InsightSuccessExtractionOp(BaseAsyncOp):
    """Extract insight memories from successful trajectories.

    This operation analyzes successful trajectories (or their segments) to
    extract reusable patterns, strategies, and best practices that can be
    applied to similar future tasks.
    """

    file_path: str = __file__

    async def async_execute(self):
        """Extract insight memories from successful trajectories"""
        success_trajectories: List[Trajectory] = self.context.success_trajectories

        if not success_trajectories:
            logger.info("No success trajectories found for extraction")
            return

        logger.info(f"Extracting insight memories from {len(success_trajectories)} successful trajectories")

        success_insight_memories = []

        # Process trajectories
        for trajectory in success_trajectories:
            if "segments" in trajectory.metadata:
                # Process segmented step sequences
                for segment in trajectory.metadata["segments"]:
                    insight_memories = await self._extract_success_insight_memory_from_steps(segment, trajectory)
                    success_insight_memories.extend(insight_memories)
            else:
                # Process entire trajectory
                insight_memories = await self._extract_success_insight_memory_from_steps(trajectory.messages, trajectory)
                success_insight_memories.extend(insight_memories)

        logger.info(f"Extracted {len(success_insight_memories)} success insight memories")

        # Add insight memories to context
        self.context.success_insight_memories = success_insight_memories

    async def _extract_success_insight_memory_from_steps(
        self,
        steps: List[Message],
        trajectory: Trajectory,
    ) -> List[BaseMemory]:
        """Extract insight memory from successful step sequences"""
        step_content = merge_messages_content(steps)
        context = get_trajectory_context(trajectory, steps)

        prompt = self.prompt_format(
            prompt_name="success_step_insight_memory_prompt",
            query=trajectory.metadata.get("query", ""),
            step_sequence=step_content,
            context=context,
            outcome="successful",
        )

        def parse_insight_memories(message: Message) -> List[BaseMemory]:
            insight_memories_data = parse_json_experience_response(message.content)
            insight_memories = []

            for im_data in insight_memories_data:
                insight_memory = InsightMemory(
                    workspace_id=self.context.get("workspace_id", ""),
                    when_to_use=im_data.get("when_to_use", im_data.get("condition", "")),
                    content=im_data.get("experience", ""),
                    author=getattr(self.llm, "model_name", "system"),
                    metadata=im_data,
                )
                insight_memories.append(insight_memory)

            return insight_memories

        return await self.llm.achat(
            messages=[FlowMessage(role=Role.USER, content=prompt)],
            callback_fn=parse_insight_memories,
        )
