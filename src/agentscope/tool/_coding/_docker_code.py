# -*- coding: utf-8 -*-
# pylint: disable=unused-argument
"""The Docker-based code execution tools in agentscope."""

import ast
import os
from typing import Any

from ...message import TextBlock
from ._sql import execute_sql_query
from .._response import ToolResponse


def _wrap_with_print(command: str) -> str:
    """
    Wrap the last line of the code with print if it is an expression.
    Optimized for scripts: It prints the last line if it's an expression,
    regardless of previous assignments or imports.
    """
    try:
        parsed = ast.parse(command.strip())
        if not parsed.body:
            return command

        last_node = parsed.body[-1]

        if isinstance(last_node, ast.Expr):
            is_print = (
                isinstance(last_node.value, ast.Call)
                and isinstance(last_node.value.func, ast.Name)
                and last_node.value.func.id == "print"
            )
            
            if not is_print:
                lines = command.strip().split("\n")
                if lines:
                    return "\n".join(lines[:-1] + [f"print({lines[-1]})"])
                    
    except Exception:
        pass
    return command


async def execute_python_in_docker(
    code: str,
    docker_env: Any,
    timeout: float = 300,
    **kwargs: Any,
) -> ToolResponse:
    """Execute the given python code in a Docker container and capture the
    return code, standard output and error. Note you must `print` the output
    to get the result.

    Args:
        code (`str`):
            The Python code to be executed.
        docker_env (`Any`):
            The Docker environment instance to execute code in.
        timeout (`float`, defaults to `300`):
            The maximum time (in seconds) allowed for the code to run.

    Returns:
        `ToolResponse`:
            The response containing the return code, standard output, and
            standard error of the executed code.
    """
    code = _wrap_with_print(code)
    returncode, output = docker_env.execute_code(
        code,
        language="python",
        timeout=int(timeout),
    )

    if returncode != 0:
        output = f"Error (Return Code {returncode}):\n{output}"

    return ToolResponse(
        content=[
            TextBlock(
                type="text",
                text=output,
            ),
        ],
    )


async def execute_bash_in_docker(
    command: str,
    docker_env: Any,
    timeout: float = 300,
    **kwargs: Any,
) -> ToolResponse:
    """Execute given bash command in a Docker container and return the
    return code, standard output and error.

    Args:
        command (`str`):
            The bash command to execute.
        docker_env (`Any`):
            The Docker environment instance to execute command in.
        timeout (`float`, defaults to `300`):
            The maximum time (in seconds) allowed for the command to run.

    Returns:
        `ToolResponse`:
            The tool response containing the return code, standard output, and
            standard error of the executed command.
    """
    returncode, output = docker_env.execute_code(
        command,
        language="bash",
        timeout=int(timeout),
    )

    if returncode != 0:
        output = f"Error (Return Code {returncode}):\n{output}"

    return ToolResponse(
        content=[
            TextBlock(
                type="text",
                text=output,
            ),
        ],
    )


async def execute_sql_in_docker(
    query: str,
    docker_env: Any,
    database_path: str = ":memory:",
    parameters: Any = None,
    timeout: float = 300,
    **kwargs: Any,
) -> ToolResponse:
    """Execute the given SQL query in a Docker-aware context.

    Args:
        query (`str`):
            The SQL query to execute.
        docker_env (`Any`):
            The Docker environment instance to resolve paths with.
        database_path (`str`, defaults to `":memory:"`):
            The path to the SQLite database file. If `":memory:"`,
            a temporary in-memory database will be used.
        parameters (`Any`, defaults to `None`):
            The parameters to bind to the query.
        timeout (`float`, defaults to `300`):
            The maximum time (in seconds) allowed for the query to run.

    Returns:
        `ToolResponse`:
            The tool response containing the query result.
    """
    resolved_path = database_path or ":memory:"
    if resolved_path != ":memory:" and docker_env and not os.path.isabs(resolved_path):
        resolved_path = os.path.join(docker_env.mnt_dir, resolved_path)
    return await execute_sql_query(
        query=query,
        database_path=resolved_path,
        parameters=parameters,
        timeout=timeout,
        **kwargs,
    )
