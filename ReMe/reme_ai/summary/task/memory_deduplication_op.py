from typing import List, Tuple, Optional # Added Tuple, Optional

from flowllm.core.context import C
from flowllm.core.op import BaseAsyncOp
from loguru import logger

from reme_ai.schema.memory import BaseMemory


@C.register_op()
class MemoryDeduplicationOp(BaseAsyncOp):
    """Remove duplicate task memories using embedding similarity.

    This operation identifies and removes duplicate or highly similar task
    memories by comparing their embeddings against both existing memories
    in the vector store and other memories in the current batch.
    """

    file_path: str = __file__

    async def async_execute(self):
        """Remove duplicate task memories"""
        memory_type = self.op_params.get("memory_type", "task").lower()
        task_memories: List[BaseMemory] = self.context.response.metadata.get("memory_list", [])

        if not task_memories:
            logger.info(f"No {memory_type} memories found for deduplication")
            return

        logger.info(f"Starting deduplication for {len(task_memories)} {memory_type} memories")

        # Perform deduplication
        deduplicated_task_memories = await self._deduplicate_task_memories(task_memories)

        logger.info(
            f"Deduplication complete: {len(deduplicated_task_memories)} deduplicated "
            f"{memory_type} memories out of {len(task_memories)}",
        )

        # Update context
        self.context.response.metadata["memory_list"] = deduplicated_task_memories

    async def _deduplicate_task_memories(self, task_memories: List[BaseMemory]) -> List[BaseMemory]:
        """Remove duplicate task memories"""
        if not task_memories:
            return task_memories

        memory_type = self.op_params.get("memory_type", "task").lower()
        similarity_threshold = self.op_params.get("similarity_threshold", 0.5)
        workspace_id = self.context.get("workspace_id")

        texts_to_embed = [f"{m.when_to_use} {m.content}" for m in task_memories]
        
        try:
            batch_embeddings = self.vector_store.embedding_model.get_embeddings(texts_to_embed)
        except Exception as e:
            logger.error(f"Failed to generate batch embeddings: {e}")
            return task_memories

        if not batch_embeddings or len(batch_embeddings) != len(task_memories):
            logger.warning(f"Embedding count mismatch. Skipping deduplication.")
            return task_memories
        
        unique_memory_entries: List[Tuple[BaseMemory, List[float]]] = []
        existing_embeddings = await self._get_existing_task_memory_embeddings(workspace_id)
        for task_memory, current_embedding in zip(task_memories, batch_embeddings):
            
            if current_embedding is None:
                continue

            if self._is_similar_to_existing_task_memories(current_embedding, existing_embeddings, similarity_threshold):
                logger.debug(f"Skipping similar {memory_type} memory: {str(task_memory.when_to_use)[:50]}...")
                continue

            if self._is_similar_to_current_task_memories(current_embedding, unique_memory_entries, similarity_threshold):
                logger.debug(f"Skipping duplicate in current batch {memory_type} memory: {str(task_memory.when_to_use)[:50]}...")
                continue

            unique_memory_entries.append((task_memory, current_embedding))
            logger.debug(f"Added unique {memory_type} memory: {str(task_memory.when_to_use)[:50]}...")

        return [entry[0] for entry in unique_memory_entries]

    async def _get_existing_task_memory_embeddings(self, workspace_id: str) -> List[List[float]]:
        """Get embeddings of existing task memories"""
        memory_type = self.op_params.get("memory_type", "task").lower() # Fix scope
        try:
            if not hasattr(self, "vector_store") or not self.vector_store or not workspace_id:
                return []

            # Query existing task memory nodes
            existing_nodes = await self.vector_store.async_search(
                query="...",  # Empty query to get all
                workspace_id=workspace_id,
                top_k=self.op_params.get("max_existing_task_memories", 1000),
            )

            # Extract embeddings
            existing_embeddings = []
            for node in existing_nodes:
                if hasattr(node, "vector") and node.vector:
                    existing_embeddings.append(node.vector)

            logger.debug(
                f"Retrieved {len(existing_embeddings)} existing {memory_type} memory embeddings from workspace {workspace_id}",
            )
            return existing_embeddings

        except Exception as e:
            logger.warning(f"Failed to retrieve existing {memory_type} memory embeddings: {e}")
            return []

    def _is_similar_to_existing_task_memories(
        self,
        current_embedding: List[float],
        existing_embeddings: List[List[float]],
        threshold: float,
    ) -> bool:
        """Check if current embedding is similar to existing embeddings"""
        memory_type = self.op_params.get("memory_type", "task").lower() # Fix scope
        for existing_embedding in existing_embeddings:
            similarity = self._calculate_cosine_similarity(current_embedding, existing_embedding)
            if similarity > threshold:
                logger.debug(f"Found similar existing {memory_type} memory with similarity: {similarity:.3f}")
                return True
        return False

    def _is_similar_to_current_task_memories(
        self,
        current_embedding: List[float],
        unique_memory_entries: List[Tuple[BaseMemory, List[float]]], # Modified type hint
        threshold: float,
    ) -> bool:
        """Check if current embedding is similar to other memories in current batch."""
        memory_type = self.op_params.get("memory_type", "task").lower() # Fix scope
        for _, existing_embedding in unique_memory_entries:
            similarity = self._calculate_cosine_similarity(current_embedding, existing_embedding)
            if similarity > threshold:
                logger.debug(f"Found similar {memory_type} memory in current batch with similarity: {similarity:.3f}")
                return True
        return False

    @staticmethod
    def _calculate_cosine_similarity(embedding1: List[float], embedding2: List[float]) -> float:
        """Calculate cosine similarity"""
        try:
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

        except Exception as e:
            logger.error(f"Error calculating cosine similarity: {e}")
            return 0.0