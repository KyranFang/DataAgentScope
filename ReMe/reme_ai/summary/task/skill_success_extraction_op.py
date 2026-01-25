from typing import List

from flowllm.core.context import C
from flowllm.core.enumeration import Role
from flowllm.core.op import BaseAsyncOp
from flowllm.core.schema import Message as FlowMessage
from loguru import logger

from reme_ai.schema import Message, Trajectory
from reme_ai.schema.memory import BaseMemory, SkillMemory
from reme_ai.utils.op_utils import merge_messages_content, parse_json_experience_response, get_trajectory_context


@C.register_op()
class SkillSuccessExtractionOp(BaseAsyncOp):
    file_path: str = __file__

    async def async_execute(self):
        success_trajectories: List[Trajectory] = self.context.success_trajectories

        if not success_trajectories:
            logger.info("No success trajectories found for extraction")
            return

        logger.info(f"Extracting skill memories from {len(success_trajectories)} successful trajectories")

        success_skill_memories = []

        for trajectory in success_trajectories:
            skill_memories = await self._extract_success_skill_memory(trajectory.messages, trajectory)
            success_skill_memories.extend(skill_memories)

        logger.info(f"Extracted {len(success_skill_memories)} success skill memories")

        self.context.success_skill_memories = success_skill_memories

    async def _extract_success_skill_memory(
        self,
        steps: List[Message],
        trajectory: Trajectory,
    ) -> List[BaseMemory]:
        step_content = merge_messages_content(steps)
        context = get_trajectory_context(trajectory, steps)

        prompt = self.prompt_format(
            prompt_name="success_skill_memory_prompt",
            query=trajectory.metadata.get("query", ""),
            step_sequence=step_content,
            context=context,
            outcome="successful",
        )

        def parse_skill_memories(message: Message) -> List[BaseMemory]:
            skill_memories_data = parse_json_experience_response(message.content)
            skill_memories = []

            for sm_data in skill_memories_data:
                skill_memory = SkillMemory(
                    workspace_id=self.context.get("workspace_id", ""),
                    when_to_use=sm_data.get("when_to_use", sm_data.get("condition", "")),
                    content=sm_data.get("experience", ""),
                    author=getattr(self.llm, "model_name", "system"),
                    metadata=sm_data,
                )
                skill_memories.append(skill_memory)

            return skill_memories

        return await self.llm.achat(
            messages=[FlowMessage(role=Role.USER, content=prompt)],
            callback_fn=parse_skill_memories,
        )
