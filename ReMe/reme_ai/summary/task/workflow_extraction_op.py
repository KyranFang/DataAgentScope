"""Workflow extraction and induction operation for agent memory generation.

This module provides operations to extract and induce a single, standardized workflow
from multiple successful trajectories of the same task, acting as a local
reducer before global deduplication.
"""

import json
from typing import List

from flowllm.core.context import C
from flowllm.core.enumeration import Role
from flowllm.core.op import BaseAsyncOp
from flowllm.core.schema import Message as FlowMessage
from loguru import logger

from reme_ai.schema import Message, Trajectory
from reme_ai.schema.memory import BaseMemory, WorkflowMemory
from reme_ai.utils.op_utils import merge_messages_content, parse_json_experience_response


@C.register_op()
class WorkflowExtractionOp(BaseAsyncOp):
    """Extract and induce workflow memories from multiple successful trajectories."""

    file_path: str = __file__

    async def async_execute(self):
        """Extract workflow memories from multiple successful trajectories."""
        success_trajectories: List[Trajectory] = self.context.success_trajectories

        if not success_trajectories:
            logger.info("No success trajectories found for workflow extraction")
            return

        top_k = self.op_params.get("max_sample_size", 3)
        selected_trajs = self._select_representative_trajectories(success_trajectories, top_k)
        
        best_score = 0.0
        if selected_trajs and selected_trajs[0].score is not None:
            best_score = float(selected_trajs[0].score)
            
        logger.info(
            f"Inducing workflow from {len(selected_trajs)} representative trajectories "
            f"(Best Score: {best_score})"
        )

        multi_traj_content = self._build_multi_trajectory_content(selected_trajs)
        query = selected_trajs[0].metadata.get("query", "")

        prompt = self.prompt_format(
            prompt_name="workflow_induction_prompt",
            query=query,
            num_samples=len(selected_trajs),
            multi_trajectory_content=multi_traj_content,
        )
        
        def parse_workflow(message: Message) -> List[BaseMemory]:
            workflows_data = parse_json_experience_response(message.content)
            memories = []
            
            for wf_data in workflows_data:
                memory = WorkflowMemory(
                    workspace_id=self.context.get("workspace_id", ""),
                    when_to_use=wf_data.get("when_to_use", f"Task: {query}"),
                    content=json.dumps(wf_data.get("experience", [])),
                    author=getattr(self.llm, "model_name", "system"),
                    metadata=wf_data,
                )
                memories.append(memory)
            return memories

        success_workflow_memories = await self.llm.achat(
            messages=[FlowMessage(role=Role.USER, content=prompt)],
            callback_fn=parse_workflow,
        )

        self.context.success_workflow_memories = success_workflow_memories
        logger.info(f"Induced {len(success_workflow_memories)} standard workflow candidate")

    def _select_representative_trajectories(
        self, 
        trajectories: List[Trajectory], 
        top_k: int
    ) -> List[Trajectory]:
        """Sort and select top-k trajectories based on Performance > Efficiency."""
        sorted_trajs = sorted(
            trajectories, 
            key=lambda x: (-(x.score if x.score is not None else 0.0), len(x.messages))
        )
        return sorted_trajs[:top_k]

    def _build_multi_trajectory_content(self, trajectories: List[Trajectory]) -> str:
        """Format multiple trajectories into a single string with scores."""
        content_buffer = []
        
        for i, traj in enumerate(trajectories):
            score_val = traj.score if traj.score is not None else 0.0
            score_info = f"Score: {score_val:.4f}"
            steps_count = len(traj.messages)
            
            steps_content = merge_messages_content(traj.messages)
            entry = (
                f"\n=== Trajectory Sample {i+1} ({score_info}, Steps: {steps_count}) ===\n"
                f"{steps_content}\n"
            )
            content_buffer.append(entry)
            
        return "".join(content_buffer)