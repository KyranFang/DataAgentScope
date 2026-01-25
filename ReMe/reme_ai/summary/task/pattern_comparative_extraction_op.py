"""Comparative extraction operation for task memory generation.

This module provides operations to extract comparative task memories by comparing
different trajectories with varying scores or success/failure outcomes.
"""

from typing import List, Tuple, Optional

from flowllm.core.context import C
from flowllm.core.enumeration import Role
from flowllm.core.op import BaseAsyncOp
from flowllm.core.schema import Message as FlowMessage
from loguru import logger

from reme_ai.schema import Message, Trajectory
from reme_ai.schema.memory import BaseMemory, PatternMemory
from reme_ai.utils.op_utils import merge_messages_content, parse_json_experience_response


@C.register_op()
class PatternComparativeExtractionOp(BaseAsyncOp):
    """Extract comparative task memories by comparing different scoring trajectories.

    This operation performs two types of comparisons:
    1. Soft comparison: Compares highest vs lowest scoring trajectories
    2. Hard comparison: Compares similar success vs failure step sequences

    The extracted memories help identify what makes some trajectories more successful
    than others.
    """

    file_path: str = __file__

    async def async_execute(self):
        """Extract comparative insight memories by comparing different scoring trajectories"""
        all_trajectories: List[Trajectory] = self.context.get("all_trajectories", [])

        comparative_pattern_memories = []

        if len(all_trajectories) >= 2:
            highest_traj, lowest_traj = self._find_highest_lowest_scoring_trajectories(all_trajectories)
            if highest_traj and lowest_traj and highest_traj.score >= lowest_traj.score:
                logger.info(
                    f"Extracting soft comparative pattern memories: "
                    f"highest ({highest_traj.score:.2f}) vs lowest ({lowest_traj.score:.2f})",
                )
                soft_pattern_memories = await self._extract_soft_comparative_task_memory(highest_traj, lowest_traj)
                comparative_pattern_memories.extend(soft_pattern_memories)

        logger.info(f"Extracted {len(comparative_pattern_memories)} comparative pattern memories")

        # Add task memories to context
        # Before: self.context.comparative_task_memories = comparative_task_memories
        self.context.comparative_pattern_memories = comparative_pattern_memories

    @staticmethod
    def _find_highest_lowest_scoring_trajectories(trajectories: List[Trajectory]) -> Tuple[
        Optional[Trajectory],
        Optional[Trajectory],
    ]:
        """Find the highest and lowest scoring trajectories"""
        if len(trajectories) < 2:
            return None, None

        # Filter trajectories with valid scores
        valid_trajectories = [traj for traj in trajectories if traj.score is not None]

        if len(valid_trajectories) < 2:
            logger.warning("Not enough trajectories with valid scores for comparison")
            return None, None

        # Sort by score
        sorted_trajectories = sorted(valid_trajectories, key=lambda x: x.score, reverse=True)

        highest_traj = sorted_trajectories[0]
        lowest_traj = sorted_trajectories[-1]

        return highest_traj, lowest_traj

    @staticmethod
    def _get_trajectory_steps(trajectory: Trajectory) -> List[Message]:
        """Get trajectory steps, prioritizing segmented steps"""
        if hasattr(trajectory, "segments") and trajectory.segments:
            # If there are segments, merge all segments
            all_steps = []
            for segment in trajectory.segments:
                all_steps.extend(segment)
            return all_steps
        else:
            return trajectory.messages

    @staticmethod
    def _get_trajectory_score(trajectory: Trajectory) -> Optional[float]:
        """Get trajectory score"""
        return trajectory.score

    async def _extract_soft_comparative_task_memory(
        self,
        higher_traj: Trajectory,
        lower_traj: Trajectory,
    ) -> List[BaseMemory]:
        """Extract soft comparative task memory (high score vs low score)"""
        higher_steps = self._get_trajectory_steps(higher_traj)
        lower_steps = self._get_trajectory_steps(lower_traj)
        higher_score = self._get_trajectory_score(higher_traj)
        lower_score = self._get_trajectory_score(lower_traj)

        if higher_score == lower_score == 0:
            return []

        prompt = self.prompt_format(
            prompt_name="soft_comparative_step_pattern_memory_prompt",
            higher_steps=merge_messages_content(higher_steps),
            lower_steps=merge_messages_content(lower_steps),
            higher_score=f"{higher_score:.2f}",
            lower_score=f"{lower_score:.2f}",
        )

        def parse_pattern_memories(message: Message) -> List[BaseMemory]:
            pattern_memories_data = parse_json_experience_response(message.content)
            pattern_memories = []

            for tm_data in pattern_memories_data:
                pattern_memory = PatternMemory(
                    workspace_id=self.context.get("workspace_id", ""),
                    when_to_use=tm_data.get("when_to_use", tm_data.get("condition", "")),
                    content=tm_data.get("experience", ""),
                    author=getattr(self.llm, "model_name", "system"),
                    metadata=tm_data,
                )
                pattern_memories.append(pattern_memory)

            return pattern_memories

        return await self.llm.achat(
            messages=[FlowMessage(role=Role.USER, content=prompt)],
            callback_fn=parse_pattern_memories,
        )
