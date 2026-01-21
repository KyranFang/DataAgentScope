# -*- coding: utf-8 -*-
"""Atomic memory implementation using ReMe library.

This module provides a standardized wrapper for atomic memory operations
that integrates with the ReMe library. It fans out requests to multiple
atomic memory flows (Trajectory, Insight, Pattern, Workflow) to ensure
comprehensive memory management.
"""
import asyncio
import json
from typing import Any, List, Optional, Union

from ._reme_long_term_memory_base import ReMeLongTermMemoryBase
# Import the definitions from the neighbor file
from ._atom_memory_doc import MEMORY_DOC_DEFINITIONS

from ..._logging import logger
from ...message import Msg, TextBlock
from ...tool import ToolResponse
from ...model import DashScopeChatModel, OpenAIChatModel
from ...embedding import DashScopeTextEmbedding, OpenAITextEmbedding

class ReMeAtomicLongTermMemory(ReMeLongTermMemoryBase):
    """Atomic memory wrapper implementation using ReMe library.
    
    This class wraps the ReMe App to route requests to specific atomic
    memory flows (Trajectory, Insight, Pattern, Workflow).
    """

    def __init__(
        self,
        agent_name: str = "Jupiter",
        user_name: str = "Neon",
        run_name: str = "",
        chat_model: DashScopeChatModel | OpenAIChatModel | None = None,
        embedding_model: DashScopeTextEmbedding | OpenAITextEmbedding | None = None,
        reme_config_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            agent_name=agent_name,
            user_name=user_name,
            run_name=run_name,
            model=chat_model,
            embedding_model=embedding_model,
            reme_config_path=reme_config_path,
            **kwargs,
        )
        self.enabled_types = kwargs.get("enabled_types", "pattern")
        self.workspace_map = kwargs.get("workspace_map", {})
        self.retrieve_top_k = kwargs.get("retrieve_top_k", 5)
        self._setup_dynamic_tool_methods()

    def _setup_dynamic_tool_methods(self):
        """
        Constructs comprehensive docstrings for record/retrieve methods 
        based on the currently enabled memory types.
        """
        
        # Helper to format list items
        def fmt_list(items):
            return "\n".join([f"        - {item}" for item in items])

        # --- 1. Build the RECORD Guidelines Section ---
        record_guidelines = []
        for t in self.enabled_types:
            # Use the imported dictionary
            info = MEMORY_DOC_DEFINITIONS.get(t, {})
            if not info: 
                logger.warning(f"Memory type '{t}' not found in definitions.")
                continue
                
            section = (
                f"    [Option: '{t}']\n"
                f"    Description: {info.get('desc', '')}\n"
                f"    When to record:\n{fmt_list(info.get('record_when', []))}\n"
                f"    What to record:\n{fmt_list(info.get('record_what', []))}\n"
            )
            record_guidelines.append(section)
        
        record_guidelines_str = "\n".join(record_guidelines)
        valid_types_repr = str(self.enabled_types)

        # --- 2. Build the RETRIEVE Guidelines Section ---
        retrieve_guidelines = []
        for t in self.enabled_types:
            info = MEMORY_DOC_DEFINITIONS.get(t, {})
            if not info: 
                logger.warning(f"Memory type '{t}' not found in definitions.")
                continue

            section = (
                f"    [Option: '{t}']\n"
                f"    Description: {info.get('desc', '')}\n"
                f"    Use this when:\n{fmt_list(info.get('retrieve_when', []))}\n"
                f"    Benefits:\n{fmt_list(info.get('retrieve_benefits', []))}\n"
            )
            retrieve_guidelines.append(section)
            
        retrieve_guidelines_str = "\n".join(retrieve_guidelines)

        # --- 3. Construct record_to_memory Docstring ---
        self.record_to_memory.__func__.__doc__ = f"""Record valuable information to long-term memory.

        Use this function to save valuable knowledge that can help with future 
        similar tasks. This enables learning from experience and improving over time.
        
        You MUST specify the `target_type` to categorize the memory correctly.

        === MEMORY TYPE GUIDELINES ===
        
{record_guidelines_str}
        ==============================

        Args:
            thinking (`str`):
                Your reasoning about why this information is valuable
                and what makes it worth remembering for future reference.
            content (`list[str]`):
                List of specific insights to remember. Each string
                should be a clear, actionable piece of information.
                Examples: ["Add indexes on WHERE clause columns...", "Use EXPLAIN ANALYZE..."].
            target_type (`str`):
                The specific type of memory to record to. 
                MUST be one of: {valid_types_repr}.
            **kwargs (`Any`):
                Additional keyword arguments. Can include 'score' (float)
                to indicate the quality/success of this approach (default: 1.0).

        Returns:
            `ToolResponse`:
                Confirmation message indicating successful memory recording.
        """

        # --- 4. Construct retrieve_from_memory Docstring ---
        self.retrieve_from_memory.__func__.__doc__ = f"""Search and retrieve relevant experiences.

        IMPORTANT: You should call this function BEFORE attempting to
        solve problems or answer technical questions. This ensures you
        leverage experiences and proven solutions rather than starting from scratch.

        You MUST specify the `target_type` to search the correct memory store.

        === MEMORY TYPE GUIDELINES ===

{retrieve_guidelines_str}
        ==============================

        Args:
            keywords (`list[str]`):
                Keywords describing the task or problem domain. Be
                specific and use technical terms. Examples:
                ["database optimization", "slow queries"], ["API design"].
            limit (`int`, optional):
                The maximum number of memories to retrieve per search. Defaults to 5.
            target_type (`str`, optional):
                The specific memory type to search. Defaults to 'trajectory' if available.
                MUST be one of: {valid_types_repr}.
            **kwargs (`Any`):
                Additional keyword arguments.

        Returns:
            `ToolResponse`:
                Retrieved experiences. If no relevant experiences found, 
                you'll receive a message indicating that.
        """

    # =========================================================================
    # CORE IMPLEMENTATION (Dispatch Logic)
    # =========================================================================

    async def _dispatch_record_tasks(self, msgs: List[dict], target_type: Union[str, List[str]], **kwargs):
        """
        Internal helper to fan-out (scatter) record requests to the correct flows.
        """
        if isinstance(target_type, str):
            target_types = [target_type]
        else:
            target_types = target_type

        tasks = []
        for t_type in target_types:
            if t_type not in self.enabled_types:
                logger.warning(f"[ReMeAtomMemory] Skipping invalid target_type: {t_type}. Enabled: {self.enabled_types}")
                continue
            
            # Naming convention: summary_{type}_memory
            flow_name = f"summary_{t_type}_memory"
            score = kwargs.get("score", 1.0)
            
            logger.info(f"[ReMeAtomMemory] Dispatching to flow: {flow_name}")
            
            tasks.append(
                self.app.async_execute(
                    name=flow_name,
                    workspace_id=kwargs.get("workspace_map", self.workspace_map).get(t_type, self.workspace_id),
                    trajectories=[{"messages": msgs, "score": score}],
                    **kwargs,
                )
            )

        if not tasks:
            return 0

        # Run all selected flows in parallel
        await asyncio.gather(*tasks)
        return len(tasks)

    # =========================================================================
    # AGENT TOOLS
    # =========================================================================

    async def record_to_memory(
        self,
        thinking: str,
        content: list[str],
        target_type: str,
        **kwargs: Any,
    ) -> ToolResponse:
        # Docstring is dynamically generated in __init__
        logger.info(
            "[ReMeAtomMemory] Agent calling record_to_memory - target: %s",
            target_type,
        )

        if not self._app_started:
            raise RuntimeError("ReMeApp context not started. Please use 'async with' to initialize.")

        try:
            if target_type not in self.enabled_types:
                 return ToolResponse(
                    content=[TextBlock(type="text", text=f"Error: Invalid target_type '{target_type}'. Must be one of {self.enabled_types}")]
                )

            # 1. Format conversion: Agent inputs -> ReMe Message Format
            messages = []
            if thinking:
                messages.append({"role": "user", "content": f"[Thinking]\n{thinking}"})
            
            for item in content:
                messages.append({"role": "user", "content": item})

            # 2. Dispatch
            await self._dispatch_record_tasks(messages, target_type, **kwargs)

            return ToolResponse(
                content=[TextBlock(type="text", text=f"Successfully recorded to '{target_type}' memory.")]
            )

        except Exception as e:
            logger.exception(f"Error in record_to_memory: {e}")
            return ToolResponse(content=[TextBlock(type="text", text=f"System Error: {str(e)}")])

    async def retrieve_from_memory(
        self,
        keywords: list[str],
        limit: int = 5,
        target_type: str = 'trajectory',
        **kwargs: Any,
    ) -> ToolResponse:
        # Docstring is dynamically generated in __init__
        
        if target_type not in self.enabled_types:
             return ToolResponse(
                content=[TextBlock(type="text", text=f"Error: Invalid target_type '{target_type}'. Must be one of {self.enabled_types}")]
            )

        if not self._app_started:
            raise RuntimeError("ReMeApp context not started.")

        try:
            # Handle the specific naming exception for trajectory
            if target_type == 'reme_task':
                flow_name = "retrieve_task_memory"
            else:
                flow_name = f"retrieve_{target_type}_memory"

            logger.info(f"[ReMeAtomMemory] Retrieving from flow: {flow_name} for keywords: {keywords}")

            results_text = []
            for keyword in keywords:
                res = await self.app.async_execute(
                    name=flow_name,
                    workspace_id=kwargs.get("workspace_map", self.workspace_map).get(target_type, self.workspace_id),
                    query=keyword,
                    top_k=limit,
                    **kwargs,
                )
                answer = res.get("answer", "")
                if answer:
                    results_text.append(f"### Results for '{keyword}' ({target_type}):\n{answer}")

            final_output = "\n\n".join(results_text) if results_text else f"No relevant '{target_type}' experiences found for these keywords."
            
            return ToolResponse(content=[TextBlock(type="text", text=final_output)])

        except Exception as e:
            logger.exception(f"Error in retrieve_from_memory: {e}")
            return ToolResponse(content=[TextBlock(type="text", text=f"Error retrieving memory: {str(e)}")])

    # =========================================================================
    # DEVELOPER API
    # =========================================================================

    async def record(
        self,
        msgs: Union[list[Msg], list[list[Msg]]],
        target_type: Union[str, List[str]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Developer API to record messages.
        
        Args:
            msgs: List of Msg objects OR List of List of Msg objects.
            target_type: String or List of strings. REQUIRED.
        """
        if not target_type:
            logger.warning("[ReMeAtomMemory] record called without target_type. Ignoring.")
            return

        # Handle batch input (List[List[Msg]])
        if msgs and isinstance(msgs[0], list): 
             # This is a batch of trajectories
             # Each item in the batch should have a corresponding score if scores are provided as a list
             scores = kwargs.get("score", 1.0)
             if not isinstance(scores, list):
                 scores = [scores] * len(msgs)
             
             batch_trajectories = []
             
             for i, single_traj in enumerate(msgs):
                 # Process each trajectory
                 # Reuse the logic by calling a helper or inline processing
                 # For minimal change, we process inline here similar to original logic
                 
                 # 1. Convert to ReMe messages format
                 processed_msgs = self._convert_msgs_to_reme_format(single_traj)
                 if processed_msgs:
                     batch_trajectories.append({
                         "messages": processed_msgs,
                         "score": scores[i] if i < len(scores) else 1.0
                     })
             
             if not batch_trajectories:
                 return

             if not self._app_started:
                raise RuntimeError("ReMeApp context not started.")

             # Dispatch batch
             await self._dispatch_record_batch(batch_trajectories, target_type, **kwargs)
             return

        # Original logic for single trajectory (List[Msg])
        # Filter out None
        msg_list = [_ for _ in msgs if _]
        if not msg_list:
            return

        if not all(isinstance(_, Msg) for _ in msg_list):
            raise TypeError(
                "The input messages must be a list of Msg objects.",
            )

        if not self._app_started:
            raise RuntimeError(
                "ReMeApp context not started. "
                "Please use 'async with' to initialize the app.",
            )
        
        # Filter and Convert Msg objects to Dicts for ReMe
        try:
            messages = self._convert_msgs_to_reme_format(msg_list)
            
            # Delegate to the core dispatcher
            await self._dispatch_record_tasks(messages, target_type, **kwargs)
            
        except Exception as e:
            logger.exception("Error recording messages to task memory: %s", str(e))
            import warnings
            warnings.warn(f"Error recording messages to task memory: {str(e)}")

    def _convert_msgs_to_reme_format(self, msg_list: list[Msg]) -> list[dict]:
        """Helper to convert AgentScope Msgs to ReMe format."""
        messages = []
        observation_map = {}
        for m in msg_list:
            if not m or not isinstance(m.content, list): 
                continue
            
            for block in m.content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    call_id = block.get("id")
                    if not call_id: continue

                    out = block.get("output", block.get("content", ""))
                    result_text = ""
                    if isinstance(out, list):
                        result_text = "\n".join([o.get("text", "") for o in out if isinstance(o, dict)])
                    else:
                        result_text = str(out)
                    
                    observation_map[call_id] = result_text

        for m in msg_list:
            if not m: continue
            if isinstance(m.content, list) and any(b.get("type") == "tool_result" for b in m.content if isinstance(b, dict)):
                continue

            item = {"role": m.role, "content": "", "tool_calls": []}
            text_parts = []
            
            raw = m.content
            if isinstance(raw, str):
                text_parts.append(raw)
            elif isinstance(raw, list):
                for block in raw:
                    if not isinstance(block, dict): continue
                    b_type = block.get("type")

                    if b_type == "text":
                        text_parts.append(block.get("text", ""))
                    
                    elif block.get("name") == "think":
                        thought = block.get("input", {}).get("thought", "")
                        if thought: text_parts.append(f"<thinking>{thought}</thinking>")

                    elif b_type == "tool_use":
                        call_id = block.get("id")
                        tool_call_obj = {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": block.get("name"),
                                "arguments": json.dumps(block.get("input", {}))
                            },
                            "output": observation_map.get(call_id, "") 
                        }
                        item["tool_calls"].append(tool_call_obj)

            item["content"] = "\n".join(text_parts)
            
            if not item["tool_calls"]: del item["tool_calls"]
            
            if item.get("content") or item.get("tool_calls"):
                messages.append(item)
        
        return messages

    async def _dispatch_record_batch(
        self,
        batch_trajectories: list[dict],
        target_type: Union[str, List[str]],
        **kwargs: Any
    ) -> None:
        """Internal dispatcher for batch recording."""
        target_types = [target_type] if isinstance(target_type, str) else target_type
        
        tasks = []
        for t_type in target_types:
            if t_type not in self.enabled_types:
                continue
            
            flow_name = f"summary_{t_type}_memory"
            # Pass the whole batch to the flow
            tasks.append(
                self.app.async_execute(
                    name=flow_name,
                    workspace_id=kwargs.get("workspace_map", self.workspace_map).get(t_type, self.workspace_id),
                    trajectories=batch_trajectories, 
                    **kwargs,
                )
            )

        if tasks:
            await asyncio.gather(*tasks)

    async def retrieve(
        self,
        msg: Union[Msg, List[Msg]],
        target_type: str = 'trajectory',
        limit: int = 5,
        **kwargs: Any,
    ) -> str:
        """
        Developer API to retrieve memory.
        """
        if isinstance(msg, list):
            msg = msg[-1]
        
        query = ""
        if isinstance(msg.content, str):
            query = msg.content
        elif isinstance(msg.content, list):
            query = " ".join([str(b.get('text', '')) for b in msg.content if isinstance(b, dict)])
        
        if not query:
            return ""

        if target_type == 'reme_task':
            flow_name = "retrieve_task_memory"
        else:
            flow_name = "retrieve_atom_memory"
            
        res = await self.app.async_execute(
            name=flow_name,
            workspace_id=self.workspace_id,
            query=query,
            top_k=limit,
            **kwargs,
        )
        return res.get("answer", "")