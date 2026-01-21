# -*- coding: utf-8 -*-
"""Post-processing utilities for DA-Code benchmark."""
import os
import json5
import re
import json
import sys
import logging
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "da-code"))

try:
    from da_agent.configs import post_process as da_post_process
except ImportError:
    da_post_process = None

logger = logging.getLogger(__name__)

def execute_post_process(
    mnt_dir: str,
    post_process_funcs: list[str],
    docker_env,
) -> tuple[list[str], list[str]]:
    """Execute post-processing functions.

    Args:
        mnt_dir (`str`):
            Mount directory containing task outputs.
        post_process_funcs (`list[str]`):
            List of post-processing function names.
        docker_env:
            Docker environment instance for code execution.

    Returns:
        `tuple[list[str], list[str]]`:
            Tuple of (post_process_files, errors).
    """
    post_process_files = []
    errors = []
    
    if not post_process_funcs or not da_post_process:
        return post_process_files, errors
    
    for func_name in post_process_funcs:
        try:
            process_function = getattr(da_post_process, func_name, None)
            if process_function is None:
                logger.warning(f"Post-process function not found: {func_name}")
                errors.append(f"Function not found: {func_name}")
                continue
            
            controller = PythonControllerWrapper(docker_env)
            post_files, error = process_function(mnt_dir, controller)
            
            if post_files:
                post_files = (
                    post_files if isinstance(post_files, list) else [post_files]
                )
                post_process_files.extend(post_files)
            
            if error:
                errors.append(error)
                
        except Exception as e:
            logger.error(f"Error in post-process {func_name}: {e}")
            errors.append(str(e))
    
    return post_process_files, errors


class PythonControllerWrapper:
    """Wrapper to adapt DockerEnvironment to PythonController interface."""
    
    def __init__(self, docker_env):
        """Initialize wrapper with docker environment.
        
        Args:
            docker_env: DockerEnvironment instance.
        """
        self.docker_env = docker_env
        self.container = docker_env.container if docker_env else None
    
    def run_code(self, code: str, timeout: int = 60) -> tuple[int, str]:
        """Run Python code in the container.
        
        Args:
            code (`str`):
                Python code to execute.
            timeout (`int`):
                Execution timeout in seconds.
        
        Returns:
            `tuple[int, str]`:
                Exit code and output.
        """
        if self.docker_env:
            return self.docker_env.execute_code(code, "python", timeout)
        return -1, "Docker environment not available"