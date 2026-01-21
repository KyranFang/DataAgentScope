"""Comparative extraction operation for insight memory generation.

This module provides operations to extract comparative insight memories by comparing
different trajectories with varying scores or success/failure outcomes.
"""

from typing import List, Tuple, Optional

from flowllm.core.context import C
from flowllm.core.enumeration import Role
from flowllm.core.op import BaseAsyncOp
from flowllm.core.schema import Message as FlowMessage
from loguru import logger

from reme_ai.schema import Message, Trajectory
from reme_ai.schema.memory import BaseMemory, InsightMemory
from reme_ai.utils.op_utils import merge_messages_content, parse_json_experience_response


@C.register_op()
class InsightComparativeExtractionOp(BaseAsyncOp):
    """Extract comparative insight memories by comparing different scoring trajectories.

    This operation performs compares similar success vs failure step sequences

    The extracted memories help identify what makes some trajectories more successful
    than others.
    """

    file_path: str = __file__

    async def async_execute(self):
        """Extract comparative insight memories by comparing different scoring trajectories"""
        success_trajectories: List[Trajectory] = self.context.get("success_trajectories", [])
        failure_trajectories: List[Trajectory] = self.context.get("failure_trajectories", [])

        comparative_insight_memories = []
        if success_trajectories and failure_trajectories:

            similar_pairs = self._find_similar_step_sequences(success_trajectories, failure_trajectories)
            logger.info(f"Found {len(similar_pairs)} similar pairs for hard comparison")

            for success_steps, failure_steps, similarity_score in similar_pairs:
                hard_insight_memories = await self._extract_hard_comparative_insight_memory(
                    success_steps,
                    failure_steps,
                    similarity_score,
                )
                comparative_insight_memories.extend(hard_insight_memories)

        logger.info(f"Extracted {len(comparative_insight_memories)} comparative insight memories")

        # Add insight memories to context
        self.context.comparative_insight_memories = comparative_insight_memories

    async def _extract_hard_comparative_insight_memory(
        self,
        success_steps: List[Message],
        failure_steps: List[Message],
        similarity_score: float,
    ) -> List[BaseMemory]:
        """Extract hard comparative insight memory (success vs failure)"""
        prompt = self.prompt_format(
            prompt_name="comparative_step_insight_memory_prompt",
            success_steps=merge_messages_content(success_steps),
            failure_steps=merge_messages_content(failure_steps),
            similarity_score=similarity_score,
        )

        def parse_insight_memories(message: Message) -> List[BaseMemory]:
            insight_memories_data = parse_json_experience_response(message.content)
            insight_memories = []

            for tm_data in insight_memories_data:
                insight_memory = InsightMemory(
                    workspace_id=self.context.get("workspace_id", ""),
                    when_to_use=tm_data.get("when_to_use", tm_data.get("condition", "")),
                    content=tm_data.get("experience", ""),
                    author=getattr(self.llm, "model_name", "system"),
                    metadata=tm_data,
                )
                insight_memories.append(insight_memory)

            return insight_memories

        return await self.llm.achat(
            messages=[FlowMessage(role=Role.USER, content=prompt)],
            callback_fn=parse_insight_memories,
        )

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

    def _find_similar_step_sequences(  # TODO: the existing implementation only compares the segments that have similar embedding. Is this really solid?
                                       # TODO: Should we let the TrajSegOp summarize the segment and then compare the summary?
        self,
        success_trajectories: List[Trajectory],
        failure_trajectories: List[Trajectory],
    ) -> List[Tuple[List[Message], List[Message], float]]:
        """Find similar step sequences for comparison"""
        if not self.op_params.get("enable_similarity_comparison", False):
            return []

        try:
            similar_pairs = []

            # Get step sequences
            success_step_sequences = []
            for traj in success_trajectories:
                if hasattr(traj.metadata, "segments") and traj.metadata["segments"]:
                    success_step_sequences.extend(traj.metadata["segments"])
                else:
                    success_step_sequences.append(traj.messages)

            failure_step_sequences = []
            for traj in failure_trajectories:
                if hasattr(traj.metadata, "segments") and traj.metadata["segments"]:
                    failure_step_sequences.extend(traj.metadata["segments"])
                else:
                    failure_step_sequences.append(traj.messages)

            # Limit comparison count to avoid computational overload
            max_sequences = self.op_params.get("max_similarity_sequences", 5)
            success_step_sequences = success_step_sequences[:max_sequences]
            failure_step_sequences = failure_step_sequences[:max_sequences]

            if not success_step_sequences or not failure_step_sequences:
                return []

            # Generate text representation for embedding
            success_texts = [merge_messages_content(seq) for seq in success_step_sequences]
            failure_texts = [merge_messages_content(seq) for seq in failure_step_sequences]

            # Get embedding vectors
            if (
                hasattr(self, "vector_store")
                and self.vector_store
                and hasattr(
                    self.vector_store,
                    "embedding_model",
                )
            ):
                success_embeddings = self.vector_store.embedding_model.get_embeddings(success_texts)
                failure_embeddings = self.vector_store.embedding_model.get_embeddings(failure_texts)

                # Calculate similarity and find most similar pairs
                similarity_threshold = self.op_params.get("similarity_threshold", 0.3)

                for i, s_emb in enumerate(success_embeddings):
                    for j, f_emb in enumerate(failure_embeddings):
                        similarity = self._calculate_cosine_similarity(s_emb, f_emb)

                        if similarity > similarity_threshold:
                            similar_pairs.append(
                                (
                                    success_step_sequences[i],
                                    failure_step_sequences[j],
                                    similarity,
                                ),
                            )

                # Return top most similar pairs
                max_pairs = self.op_params.get("max_similarity_pairs", 3)
                return sorted(similar_pairs, key=lambda x: x[2], reverse=True)[:max_pairs]

        except Exception as e:
            logger.error(f"Error finding similar step sequences: {e}")

        return []

    @staticmethod
    def _calculate_cosine_similarity(embedding1: List[float], embedding2: List[float]) -> float:
        """Calculate cosine similarity"""
        import numpy as np

        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)

        # Calculate cosine similarity
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)
