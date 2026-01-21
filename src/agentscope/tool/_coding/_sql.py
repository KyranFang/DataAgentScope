# -*- coding: utf-8 -*-
# pylint: disable=unused-argument
"""The SQL query execution tool in agentscope."""

import asyncio
import json
import sqlite3
from typing import Any, Dict, List, Optional, Union

from ...message import TextBlock
from .._response import ToolResponse


async def execute_sql_query(
    query: str,
    database_path: str = ":memory:",
    parameters: Optional[Union[List, Dict]] = None,
    timeout: float = 300,
    **kwargs: Any,
) -> ToolResponse:
    """Execute the given SQL query and return the results, return code, and
    any errors within <returncode></returncode>, <stdout></stdout> and
    <stderr></stderr> tags.

    Args:
        query (`str`):
            The SQL query to be executed.
        database_path (`str`, defaults to `:memory:`):
            Path to the SQLite database file. Use `:memory:` for in-memory
            database.
        parameters (`Optional[Union[List, Dict]]`, defaults to `None`):
            Parameters to bind to the query. Can be a list for positional
            parameters or a dict for named parameters.
        timeout (`float`, defaults to `300`):
            The maximum time (in seconds) allowed for the query execution.

    Returns:
        `ToolResponse`:
            The response containing the return code, query results, and
            any error messages.
    """

    def _execute_query():
        """Synchronous function to execute SQL query."""
        conn = None
        try:
            conn = sqlite3.connect(database_path, timeout=timeout)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            # Check if query contains multiple statements
            statements = [stmt.strip() for stmt in query.split(';') if stmt.strip()]
            if len(statements) > 1:
                return {
                    "success": False,
                    "error": "You can only execute one statement at a time.",
                    "error_type": "ProgrammingError",
                    "data": [],
                    "columns": [],
                    "row_count": 0,
                    "last_insert_rowid": None,
                    "rowcount": -1,
                }

            if parameters:
                cursor.execute(query, parameters)
            else:
                cursor.execute(query)

            if query.strip().upper().startswith(("SELECT", "PRAGMA", "WITH")):
                results = cursor.fetchall()
                columns = [desc[0] for desc in cursor.description] if cursor.description else []
                
                result_data = []
                for row in results:
                    result_data.append(dict(row))
                
                return {
                    "success": True,
                    "data": result_data,
                    "columns": columns,
                    "row_count": len(result_data),
                    "last_insert_rowid": None,
                    "rowcount": cursor.rowcount,
                }
            else:
                conn.commit()
                return {
                    "success": True,
                    "data": [],
                    "columns": [],
                    "row_count": 0,
                    "last_insert_rowid": cursor.lastrowid,
                    "rowcount": cursor.rowcount,
                }

        except sqlite3.Error as e:
            if conn:
                conn.rollback()
            return {
                "success": False,
                "error": str(e),
                "error_type": type(e).__name__,
                "data": [],
                "columns": [],
                "row_count": 0,
                "last_insert_rowid": None,
                "rowcount": -1,
            }
        except Exception as e:
            if conn:
                conn.rollback()
            return {
                "success": False,
                "error": str(e),
                "error_type": type(e).__name__,
                "data": [],
                "columns": [],
                "row_count": 0,
                "last_insert_rowid": None,
                "rowcount": -1,
            }
        finally:
            if conn:
                conn.close()

    try:
        result = await asyncio.wait_for(
            asyncio.get_event_loop().run_in_executor(None, _execute_query),
            timeout=timeout,
        )

        if result["success"]:
            stdout_data = {
                "query": query,
                "database": database_path,
                "results": result["data"],
                "columns": result["columns"],
                "row_count": result["row_count"],
                "last_insert_rowid": result["last_insert_rowid"],
                "rowcount": result["rowcount"],
            }
            stdout_str = json.dumps(stdout_data, indent=2, ensure_ascii=False)
            stderr_str = ""
            returncode = 0
        else:
            stdout_str = ""
            stderr_str = json.dumps({
                "error": result["error"],
                "error_type": result["error_type"],
                "query": query,
                "database": database_path,
            }, indent=2, ensure_ascii=False)
            returncode = 1

    except asyncio.TimeoutError:
        stderr_str = (
            f"TimeoutError: The SQL query execution exceeded "
            f"the timeout of {timeout} seconds."
        )
        stdout_str = ""
        returncode = -1

    except Exception as e:
        stderr_str = json.dumps({
            "error": str(e),
            "error_type": type(e).__name__,
            "query": query,
            "database": database_path,
        }, indent=2, ensure_ascii=False)
        stdout_str = ""
        returncode = 1

    return ToolResponse(
        content=[
            TextBlock(
                type="text",
                text=f"<returncode>{returncode}</returncode>"
                f"<stdout>{stdout_str}</stdout>"
                f"<stderr>{stderr_str}</stderr>",
            ),
        ],
    )