# -*- coding: utf-8 -*-
"""ReAct-style Data Agent built on ReActAgent with ReMe integration."""
import os
import functools
import sqlite3
import pandas as pd
import contextlib
import asyncio
import logging

from io import StringIO
from pydantic import BaseModel, ValidationError, Field
from typing import Type, Any, AsyncGenerator, Literal, List, Optional, Set, Dict

from agentscope.agent._react_agent import ReActAgent
from agentscope.formatter import OpenAIChatFormatter, FormatterBase
from agentscope.memory import InMemoryMemory, LongTermMemoryBase, MemoryBase
from agentscope.message import Msg, ToolUseBlock, ToolResultBlock, TextBlock
from agentscope.model import ChatModelBase
from agentscope.tool import Toolkit
from agentscope.tool import execute_python_in_docker, execute_bash_in_docker, execute_sql_in_docker, log_thought
from agentscope.tool._response import ToolResponse
from agentscope.rag import KnowledgeBase
from agentscope.plan import PlanNotebook
from agentscope.tracing import trace_reply

logger = logging.getLogger("agentscope")


class _QueryRewriteModel(BaseModel):
    """The structured model used for query rewriting."""
    rewritten_query: str = Field(
        description="The rewritten query, which should be specific and concise.",
    )


class MemoryStrategy(BaseModel):
    """
    The strategy for custom atomic memory retrieval.

    Attributes:
        retrieval_triggers: The triggers for memory retrieval.
        memory_types: The types of memory to retrieve.
        max_retrieved_items: The maximum number of items to retrieve.
        verbose_retrieval: Whether to log the detailed retrieval process.
    """
    retrieval_triggers: Set[Literal[
        "task_start",
        "step_start",
        "subtask_start",
        "on_error",
        "on_success",
        "agent_control"
    ]] = Field(default_factory=lambda: {"task_start"})
    memory_types: List[str] = Field(default_factory=lambda: ["trajectory"])
    max_retrieved_items: int = Field(default=10)
    verbose_retrieval: bool = False


class AgentRuntimeContext(BaseModel):
    """
    Encapsulates the dynamic execution history of the agent.
    Maintains lists of states to support history tracking and easy access to the latest state.
    """
    original_query: str = ""
    
    # Execution History Logs
    actions: List[str] = Field(default_factory=list)
    observations: List[str] = Field(default_factory=list)
    subtask_contents: List[str] = Field(default_factory=list)
    error_msgs: List[str] = Field(default_factory=list)
    failed_codes: List[str] = Field(default_factory=list)

    # --- Properties to safely access the latest (-1) element ---

    @property
    def last_observation(self) -> str:
        """Returns the most recent observation or empty string."""
        return self.observations[-1] if self.observations else ""

    @property
    def last_subtask_content(self) -> str:
        """Returns the most recent subtask query context or empty string."""
        return self.subtask_contents[-1] if self.subtask_contents else ""

    @property
    def last_error_msg(self) -> str:
        """Returns the most recent error message or empty string."""
        return self.error_msgs[-1] if self.error_msgs else ""
    
    @property
    def last_failed_code(self) -> str:
        """Returns the most recent failed code or empty string."""
        return self.failed_codes[-1] if self.failed_codes else ""

    @property
    def last_action(self) -> str:
        """Return the most recent action or empty string. """
        return self.actions[-1] if self.actions else ''

class DataAgentResult(BaseModel):
    """
    The structured result for finishing a task.
    Supports both textual answers and file outputs, depending on the requirement.
    """
    answer: Optional[str] = Field(
        default='',
        description="The exact final answer string required in the query. CRITICAL: Do not include any verbose explanation, context, or markdown formatting. Just the raw answer. Leave blank if only file answers are explicitly required."
    )
    result_files: Optional[List[str]] = Field(
        default=[],
        description="A list of file paths (e.g., .csv, .jpg, .png) generated during the task. Use this if the user asks for files or visualizations. Leave blank if only textual answers are explicitly required."
    )
    finish_reason: str = Field(
        description="Brief reason for finishing the task (e.g., 'Task Completed', 'Error Encountered', 'Visualization Generated')."
    )

class ReActDataAgent(ReActAgent):
    
    finish_function_name: str = "terminate"
    
    def __init__(
        self,
        name: str,
        sys_prompt: str,
        model: ChatModelBase,
        formatter: FormatterBase,
        toolkit: Toolkit | None = None,
        memory: MemoryBase | None = None,
        long_term_memory: LongTermMemoryBase | None = None,
        long_term_memory_strategy: MemoryStrategy | None = None,
        enable_meta_tool: bool = False,
        parallel_tool_calls: bool = False,
        knowledge: KnowledgeBase | list[KnowledgeBase] | None = None,
        enable_rewrite_query: bool = False,
        enable_rewrite_memory_query: bool = False,
        plan_notebook: PlanNotebook | None = None,
        print_hint_msg: bool = False,
        max_iters: int = 10,
        docker_env: Any = None,
    ) -> None:
        super().__init__(
            name=name,
            sys_prompt=sys_prompt,
            model=model,
            formatter=formatter,
            toolkit=toolkit,
            memory=memory,
            long_term_memory=None,
            enable_meta_tool=enable_meta_tool,
            parallel_tool_calls=parallel_tool_calls,
            knowledge=knowledge,
            enable_rewrite_query=enable_rewrite_query,
            plan_notebook=plan_notebook,
            print_hint_msg=print_hint_msg,
            max_iters=max_iters,
        )
        
        self.long_term_memory = long_term_memory
        self.enable_rewrite_memory_query = enable_rewrite_memory_query
        self.memory_strategy = long_term_memory_strategy or MemoryStrategy()
        
        if self.memory_strategy.retrieval_triggers == "agent_control":
            # Adding two tool functions into the toolkit to allow self-control
            self.toolkit.register_tool_function(
                long_term_memory.record_to_memory,
            )
            self.toolkit.register_tool_function(
                long_term_memory.retrieve_from_memory,
            )
        
        self.docker_env = docker_env
        assert self.docker_env is not None, "Docker environment must be provided if using Docker tools."
        
        self._expand_toolkit()
        self.runtime_context: Optional[AgentRuntimeContext] = AgentRuntimeContext()

    def _expand_toolkit(self) -> None:
        async def _execute_sql_in_docker(
            query: str,
            database_path: str = ":memory:",
            parameters: Optional[Dict | List] = None,
            timeout: float = 300,
            **kwargs: Any,
        ) -> ToolResponse:
            """
            Execute a SQL query in a Docker container.

            Args:
                query (`str`):
                    The SQL query to execute.
                database_path (`str`, defaults to `":memory:"`):
                    The path to the SQLite database file. If `":memory:"`,
                    a temporary in-memory database will be used.
                parameters (`Optional[Dict | List]`, defaults to `None`):
                    The parameters to bind to the query.
                timeout (`float`, defaults to `300`):
                    The maximum time (in seconds) allowed for the query to run.

            Returns:
                `ToolResponse`:
                    The tool response containing the query result.
            """
            return await execute_sql_in_docker(
                query=query,
                database_path=database_path,
                parameters=parameters,
                docker_env=self.docker_env,
                timeout=timeout,
                **kwargs,
            )

        async def _execute_python_in_docker(code: str, timeout: float = 300, **kwargs) -> ToolResponse:
            """
            Execute given Python code in a Docker container and return the
            standard output and error.

            Args:
                code (`str`):
                    The Python code to execute.
                timeout (`float`, defaults to `300`):
                    The maximum time (in seconds) allowed for the code to run.

            Returns:
                `ToolResponse`:
                    The tool response containing the standard output, and
                    standard error of the executed code.
            """
            return await execute_python_in_docker(code, docker_env=self.docker_env, timeout=timeout, **kwargs)
        
        async def _execute_bash_in_docker(command: str, timeout: int = 300, **kwargs) -> ToolResponse:
            """
            Execute given bash command in a Docker container and return the
            return code, standard output and error.

            Args:
                command (`str`):
                    The bash command to execute.
                timeout (`int`, defaults to `300`):
                    The maximum time (in seconds) allowed for the command to run.

            Returns:
                `ToolResponse`:
                    The tool response containing the return code, standard output, and
                    standard error of the executed command.
            """
            return await execute_bash_in_docker(command, docker_env=self.docker_env, timeout=timeout, **kwargs)
        
        self.toolkit.register_tool_function(_execute_sql_in_docker)
        self.toolkit.register_tool_function(log_thought)
        self.toolkit.register_tool_function(_execute_python_in_docker)
        self.toolkit.register_tool_function(_execute_bash_in_docker)

            
    async def _generate_retrieval_query_context(self, trigger: str) -> str:
        """
        Determines the best search query context based on 
        the current self.runtime_context. The return variable
        woule be the input to the query_rewrite agent to 
        generate a best 
        """
        if not self.runtime_context:
            return ""

        ctx = self.runtime_context
        
        if trigger == "task_start":
            return ctx.original_query

        elif trigger == "subtask_start":
            # Use the latest subtask content, fallback to original query
            return ctx.last_subtask_content or ctx.original_query

        elif trigger == "step_start":
            # Use the latest observation
            last_obs = ctx.last_observation
            return f"{ctx.original_query}. Current state: {last_obs}"

        elif trigger == "on_error":
            return f"Error fix: {ctx.last_error_msg} {ctx.last_failed_code}"
        
        elif trigger == "on_seccess":
            raise NotImplementedError("on_seccess trigger is not implemented.")
        
        else:
            raise ValueError(f"Unknown trigger: {trigger}")

        return ctx.original_query

    async def _rewrite_query(self, query: str) -> str:
        try:
            rewrite_prompt = await self.formatter.format(
                msgs=[
                    Msg("system", self.sys_prompt, "system"),
                    Msg("user", 
                    f"Rewrite this query for better retrieval: {query}", 
                    "user"),
                ],
            )
            stream_tmp = self.model.stream
            self.model.stream = False
            
            res = await self.model(
                rewrite_prompt,
                structured_model=_QueryRewriteModel,
            )
            
            self.model.stream = stream_tmp
            
            if res.metadata and res.metadata.get("rewritten_query"):
                return res.metadata["rewritten_query"]
                
            return query

        except Exception as e:
            logger.warning(f"Skipping query rewriting due to error: {e}")
            return query

    async def _handle_memory_trigger(self, trigger: str) -> None:
        """
        Central Handler for Memory Strategy.
        Uses self.runtime_context to generate queries.
        """
        if not self.long_term_memory:
            return
        if trigger not in self.memory_strategy.retrieval_triggers:
            return
        # 1. Generate Query (from Runtime Context)

        query_str = await self._generate_retrieval_query_context(trigger)
        print("query_str", query_str)
        # 2. Rewrite Query
        if self.enable_rewrite_memory_query:
            query_str = await self._rewrite_query(query_str)
        print("rewritten_query", query_str)
        # 3. Retrieve
        retrieved_contexts = []
        for mem_type in self.memory_strategy.memory_types:
            try:
                query_msg = Msg(name=self.name, content=query_str, role="user")
                
                result = await self.long_term_memory.retrieve(
                    msg=query_msg,
                    memory_type=mem_type,
                    limit=self.memory_strategy.max_retrieved_items
                )
                if result and "No relevant" not in str(result):
                    text_result = result
                    if hasattr(result, 'content'):
                        text_result = str(result.content)
                    retrieved_contexts.append(f"[{mem_type.upper()} MEMORY]:\n{text_result}")
                    
            except Exception as e:
                logger.warning(f"Failed to retrieve {mem_type} memory: {e}")

        # 4. Inject Hint
        if retrieved_contexts:
            full_memory_text = "\n\n".join(retrieved_contexts)
            
            retrieved_msg = Msg(
                name="long_term_memory",
                content="<long_term_memory>The content below are "
                "retrieved from long-term memory, which maybe "
                f"useful:\n{full_memory_text}</long_term_memory>",
                role="user",
            )
            await self.print(retrieved_msg, True)
            await self.memory.add(retrieved_msg)

    @trace_reply
    async def reply(  # pylint: disable=too-many-branches
        self,
        msg: Msg | list[Msg] | None = None,
        structured_model: Type[BaseModel] | None = None,
    ) -> Msg:
        """Generate a reply based on the current state and input arguments.

        Args:
            msg (`Msg | list[Msg] | None`, optional):
                The input message(s) to the agent.
            structured_model (`Type[BaseModel] | None`, optional):
                The required structured output model. If provided, the agent
                is expected to generate structured output in the `metadata`
                field of the output message.

        Returns:
            `Msg`:
                The output message generated by the agent.
        """
        # Record the input message(s) in the memory
        await self.memory.add(msg)
        original_query = msg[-1].content if isinstance(msg, list) else msg.content
        self.runtime_context = AgentRuntimeContext(
            original_query=original_query
        )
        # [Memory Hook] Task Start
        await self._handle_memory_trigger("task_start")
        await self._retrieve_from_knowledge(msg)

        # Tool & Structured Output Setup
        tool_choice: Literal["auto", "none", "any", "required"] | None = None
        self._required_structured_model = structured_model
        if structured_model:
            if self.finish_function_name not in self.toolkit.tools:
                self.toolkit.register_tool_function(getattr(self, self.finish_function_name))
            self.toolkit.set_extended_model(self.finish_function_name, structured_model)
            tool_choice = "required"
        else:
            self.toolkit.remove_tool_function(self.finish_function_name)

        # Loop Variables
        last_subtask_identifier = None
        return_msg: Msg | None = None
        for _ in range(self.max_iters):
            
            # ==================================================================
            # [Memory Hook] Sub-Task Start
            # ==================================================================
            if self.plan_notebook and self.plan_notebook.current_plan:
                active_subtask = next(
                    (
                        t
                        for t in self.plan_notebook.current_plan.subtasks
                        if t.state == "in_progress"
                    ),
                    None,
                )
                if not active_subtask:
                    active_subtask = next(
                        (
                            t
                            for t in self.plan_notebook.current_plan.subtasks
                            if t.state == "todo"
                        ),
                        None,
                    )
                if not active_subtask:
                    logger.warning("No active subtask found.") 
                current_identifier = f"{self.plan_notebook.current_plan.id}_{active_subtask.name}" if active_subtask else None
                if active_subtask and current_identifier != last_subtask_identifier:
                    subtask_context = (
                        f"Subtask description: {active_subtask.description}. "
                        f"Expected outcome: {active_subtask.expected_outcome}. "
                        f"Previous observation: {self.runtime_context.last_observation}"
                    )
                    self.runtime_context.subtask_contents.append(subtask_context)
                    await self._handle_memory_trigger("subtask_start")
                    last_subtask_identifier = current_identifier

            # ==================================================================
            # [Memory Hook] Step Start
            # ==================================================================
            # await self._handle_memory_trigger("step_start")
            
            # Reasoning
            msg_reasoning = await self._reasoning(tool_choice)
            
            # Acting
            futures = [self._acting(tool_call) for tool_call in msg_reasoning.get_content_blocks("tool_use")]
            
            if self.parallel_tool_calls:
                structured_outputs = await asyncio.gather(*futures)
            else:
                structured_outputs = [await _ for _ in futures]

            # ==================================================================
            # [Context Update] Update Observation History
            # ==================================================================
            # current_history = await self.memory.get_memory()
            # if current_history and len(current_history) >= 2:
            #     last_msg = current_history[-1]
            #     observation_text = ""
                
            #     if isinstance(last_msg.content, str):
            #         observation_text = last_msg.content
            #     elif isinstance(last_msg.content, list):
            #         texts = [
            #             str(b.get("text", "")) if isinstance(b, dict) else str(getattr(b, "text", str(b))) 
            #             for b in last_msg.content
            #         ]
            #         observation_text = "\n".join(texts)
                
            #     self.runtime_context.observations.append(observation_text)

            #     last_action = current_history[-2]
            #     if last_action.has_content_blocks("tool_use"):
            #         tool_calls = last_action.get_content_blocks("tool_use")
            #         if tool_calls:
            #             action_name = tool_calls[-1].get("name", "unknown")
            #             self.runtime_context.actions.append(action_name)
            #     else:
            #         self.runtime_context.actions.append("No tool use")
            
            # ==================================================================
            # [Context Update & Memory Hook] On Error
            # ==================================================================
            # if "Error" in self.runtime_context.last_observation or "Exception" in self.runtime_context.last_observation:
                # self.runtime_context.error_msgs.append(self.runtime_context.last_observation)
                # (TODO: 未来可以解析代码填充 failed_codes)
                
                # await self._handle_memory_trigger("on_error")

            if self._required_structured_model:
                msg_hint = None
                structured_outputs = [_ for _ in structured_outputs if _]
                if structured_outputs:
                    structured_output_data = structured_outputs[-1]
                    if structured_output_data:
                        return_msg = Msg(
                                self.name,
                                msg_reasoning.get_content_blocks("text"),
                                "assistant",
                                metadata=structured_output_data,
                            )
                        break 

                elif not msg_reasoning.has_content_blocks("tool_use"):
                    msg_hint = Msg(
                        "user",
                        "<system-hint>Structured output is "
                        f"required, go on to finish your task or call "
                        f"'{self.finish_function_name}' to generate the "
                        f"required structured output.</system-hint>",
                        "user",
                    )
                    await self._reasoning_hint_msgs.add(msg_hint)
                    tool_choice = "required"

                if msg_hint and self.print_hint_msg:
                    await self.print(msg_reasoning)
                    await self.print(msg_hint)

            elif not msg_reasoning.has_content_blocks("tool_use"):
                # No tool use, assume finished for non-structured tasks
                return_msg = msg_reasoning
                break

        if return_msg is None:
            return_msg = await self._summarizing()

        await self.memory.add(return_msg)
        return return_msg
    
    def terminate(
        self,
        **kwargs: Any,
    ) -> ToolResponse:
        """Terminate the task and submit the final results: answer content and/or output file path.
        CRITICAL: Use this tool when you have obtained and checked the final answer and/ or
        generated the required output file. This signals the end of the interaction with enviroment
        Do not use this for intermediate steps.

        Args:
            The specific arguments (e.g., 'answer_content', 'result_files') will be 
            determined by the required output format of the current task.
        Returns:
            `ToolResponse`:
                The response containing the final output content, the file path of required output file.
        """
        structured_output = None
        # Prepare structured output
        if self._required_structured_model:
            try:
                # Use the metadata field of the message to store the
                # structured output
                structured_output = (
                    self._required_structured_model.model_validate(
                        kwargs,
                    ).model_dump()
                )

            except ValidationError as e:
                return ToolResponse(
                    content=[
                        TextBlock(
                            type="text",
                            text=f"Arguments Validation Error: {e}",
                        ),
                    ],
                    metadata={
                        "success": False,
                        "structured_output": {},
                    },
                )
        else:
            logger.warning(
                "The terminate function is called when no structured "
                "output model is required.",
            )

        return ToolResponse(
            content=[
                TextBlock(
                    type="text",
                    text="Successfully terminate the task.",
                ),
            ],
            metadata={
                "success": True,
                "structured_output": structured_output,
            },
            is_last=True,
        )
