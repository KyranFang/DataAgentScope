import asyncio
from typing import Optional, Dict, Any, List

from flowllm.core.schema import FlowResponse
from loguru import logger
from pydantic import Field, BaseModel

from reme_ai.schema.memory import WorkflowMemory
from reme_ai.service.agentscope_runtime_memory_service import AgentscopeRuntimeMemoryService

class WorkflowMemoryService(AgentscopeRuntimeMemoryService):
    """Service for managing workflow memories.
    
    WorkflowMemoryService helps efficiently manage and schedule workflow memories.
    Powered by LLM capabilities, it supports flexible creation, retrieval, update, and deletion
    of workflow memories.
    """
    
    async def start(self):
        """Start the workflow memory service.
        
        Returns:
            The result of starting the underlying application.
        """
        return await self.app.async_start()
    
    async def stop(self) -> None:
        """Stop the workflow memory service. 
        
        Releases resources and stops the underlying application.
        """
        return await self.app.async_stop()
    
    async def health(self) -> bool:
        """Check the health status of the service.
        
        Returns:
            True if the service is healthy, False otherwise.
        """
        return True
    
    async def add_memory(self, user_id: str, messages: list, session_id: Optional[str] = None) -> None:
        """Add workflow memory from messages.

        Processes the provided messages and creates workflow memories using
        the summary_workflow_memory flow. The created memories are associated
        with the given session_id.

        Args:
            user_id: The user identifier.
            messages: List of messages (dict or BaseModel instances) to process.
            session_id: Optional session identifier to associate with the memory.
        """
        new_messages: List[dict] = []
        for message in messages:
            if isinstance(message, dict):
                new_messages.append(message)
            elif isinstance(message, BaseModel):
                new_messages.append(message.model_dump())
            else:
                raise ValueError(f"Invalid message type={type(message)}")

        kwargs = {
            "workspace_id": user_id,
            "trajectories": [
                {"messages": new_messages, "score": 1.0},
            ],
        }

        result: FlowResponse = await self.app.async_execute_flow(name="summary_workflow_memory", **kwargs)
        memory_list: List[WorkflowMemory] = result.metadata.get("memory_list", [])
        for memory in memory_list:
            memory_id = memory.memory_id
            self.add_session_memory_id(session_id, memory_id)
            logger.info(f"[workflow_memory_service] user_id={user_id} session_id={session_id} add memory: {memory}")
            
    async def search_memory(
        self,
        user_id: str,
        messages: list,
        filters: Optional[Dict[str, Any]] = Field(
            description="Associated filters for the messages, " "such as top_k, score etc.",
            default=None,
        ),
    ) -> list:
        """Search for workflow memories matching the given messages.

        Searches the memory store for workflow memories relevant to the provided
        messages using the retrieve_task_memory flow since its universal for all memories.

        Args:
            user_id: The user identifier.
            messages: List of messages (dict or BaseModel instances) to search with.
            filters: Optional filters including top_k for controlling search results.

        Returns:
            List containing the search result answer.
        """
        new_messages: List[dict] = []
        for message in messages:
            if isinstance(message, dict):
                new_messages.append(message)
            elif isinstance(message, BaseModel):
                new_messages.append(message.model_dump())
            else:
                raise ValueError(f"Invalid message type={type(message)}")

        kwargs = {
            "workspace_id": user_id,
            "messages": new_messages,
            "top_k": filters.get("top_k", 1) if filters else 1,
        }

        result: FlowResponse = await self.app.async_execute_flow(name="retrieve_task_memory", **kwargs) # Use retrieve task memory for now
        logger.info(f"[workflow_memory_service] user_id={user_id} add result: {result.model_dump_json()}")

        return [result.answer]

    async def list_memory(
        self,
        user_id: str,
        filters: Optional[Dict[str, Any]] = Field(
            description="Associated filters for the messages, " "such as top_k, score etc.",
            default=None,
        ),
    ) -> list:
        """List all workflow memories for the user.

        Retrieves all workflow memories stored for the given user_id.

        Args:
            user_id: The user identifier.
            filters: Optional filters including top_k for controlling search results.

        Returns:
            List of WorkflowMemory instances.
        """
        result = await self.app.async_execute_flow(name="vector_store", workspace_id=user_id, action="list")
        print("list_memory result:", result)

        result = result.metadata["action_result"]
        for i, line in enumerate(result):
            logger.info(f"[workflow_memory_service] list memory.{i}={line}")
        return result

    async def delete_memory(self, user_id: str, session_id: Optional[str] = None) -> None:
        """Delete workflow memories for a user session.

        Deletes all memories associated with the given session_id for the user.
        If no session_id is provided or no memories exist for the session,
        no deletion is performed.

        Args:
            user_id: The user identifier.
            session_id: Optional session identifier. If provided, only memories
                associated with this session will be deleted.
        """
        delete_ids = self.session_id_dict.get(session_id, [])
        if not delete_ids:
            return

        result = await self.app.async_execute_flow(
            name="vector_store",
            workspace_id=user_id,
            action="delete_ids",
            memory_ids=delete_ids,
        )
        result = result.metadata["action_result"]
        logger.info(f"[workflow_memory_service] delete memory result={result}")
