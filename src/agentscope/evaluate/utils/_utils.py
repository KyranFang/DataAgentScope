# -*- coding: utf-8 -*-
"""Generic utility functions for evaluation."""
import json
import os
import re
import json5


def _extract_answer_from_output(output):
    """Extract answer from output."""
    answer = []
    if isinstance(output, list):
        for i in output:
            if isinstance(i, dict) and 'text' in i:
                text_content = i['text']
                text_content = text_content.strip()
                match = re.search(r'\{.*\}', text_content, re.DOTALL)
                if match:
                    json_str = match.group()
                    answer.append(json5.loads(json_str))
                else:
                    answer.append(json5.loads(text_content))
    return answer


def _extract_trajectory(memory_msgs: list) -> list[dict]:
    """Extract trajectory from memory messages."""
    traj = []
    for msg in memory_msgs:
        traj.extend(msg.get_content_blocks("tool_use"))
    return traj


def _collect_result_files(output_dir: str) -> dict[str, str]:
    """Collect result files from output directory."""
    result_files = {}

    if os.path.exists(output_dir):
        for root, _, files in os.walk(output_dir):
            for filename in files:
                filepath = os.path.join(root, filename)
                relative_name = os.path.relpath(filepath, output_dir)
                result_files[relative_name] = filepath

    return result_files
