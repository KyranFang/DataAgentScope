"""Trajectory processing operation for task memory generation.

This module provides operations to process trajectories into TrajectoryMemory objects,
adapting to specific upstream data sources and structures.
"""
import json
from typing import Any, Dict, List

from flowllm.core.context import C
from flowllm.core.op import BaseAsyncOp
from loguru import logger

from reme_ai.schema import Trajectory
from reme_ai.schema.memory import TrajectoryMemory


@C.register_op()
class TrajectoryExtractionOp(BaseAsyncOp):
    """Process trajectories into TrajectoryMemory by storing raw trajectory strings."""

    file_path: str = __file__

    async def async_execute(self):
        """Process success trajectories and build TrajectoryMemory instances."""
        # 1. Modify data input source: get from success_trajectories
        trajectories: List[Trajectory] = self.context.success_trajectories
        raw_trajectories: List[Any] = self.context.get("trajectories", []) or []

        max_observation_length = int(self.op_params.get("max_observation_length", 1000))

        trajectory_memories: List[TrajectoryMemory] = []
        raw_lookup = self._build_raw_trajectory_lookup(raw_trajectories)

        for traj_idx, trajectory in enumerate(trajectories):
            raw_candidate = self._pop_raw_candidate(raw_lookup, trajectory)
            sanitized = self._sanitize_trajectory(raw_candidate or trajectory, max_observation_length)
            raw_trajectory_str = json.dumps(sanitized, ensure_ascii=False)
            when_to_use = self._get_first_message_content(raw_candidate or trajectory)
            trajectory_memory = self._build_trajectory_memory(
                trajectory=trajectory,
                traj_idx=traj_idx,
                raw_trajectory_str=raw_trajectory_str,
                when_to_use=when_to_use,
            )
            trajectory_memories.append(trajectory_memory)

        existing: List[Any] = self.context.response.metadata.get("memory_list", [])
        self.context.response.metadata["memory_list"] = [*existing, *trajectory_memories]

        self.context.response.answer = json.dumps(
            [x.model_dump() for x in self.context.response.metadata["memory_list"]]
        )

        logger.info(f"TrajectoryExtractionOp processed {len(trajectory_memories)} trajectories")

    def _truncate_observation(self, text: str, max_len: int) -> str:
        """Truncate observation text if it exceeds the threshold."""
        if len(text) > max_len:
            return text[:max_len] + "...[truncated]"
        return text

    def _sanitize_trajectory(self, trajectory: Trajectory, max_obs_len: int) -> Dict[str, Any]:
        data: Dict[str, Any]
        if isinstance(trajectory, dict):
            data = trajectory
        elif hasattr(trajectory, "model_dump"):
            data = trajectory.model_dump()
        else:
            data = {"trajectory": str(trajectory)}

        raw_messages = data.get("messages", []) or []
        sanitized_messages: List[Dict[str, Any]] = []
        for m in raw_messages:
            msg = self._message_to_dict(m)
            role = (msg.get("role") or "").lower()

            if role == "tool":
                msg["content"] = self._truncate_observation(str(msg.get("content", "") or ""), max_obs_len)

            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list):
                sanitized_calls: List[Any] = []
                for call in tool_calls:
                    if isinstance(call, dict):
                        call_copy = dict(call)
                        if "output" in call_copy:
                            call_copy["output"] = self._truncate_observation(
                                str(call_copy.get("output", "") or ""),
                                max_obs_len,
                            )
                        sanitized_calls.append(call_copy)
                    else:
                        sanitized_calls.append(call)
                msg["tool_calls"] = sanitized_calls

            sanitized_messages.append(msg)

        data["messages"] = sanitized_messages
        return data

    def _build_trajectory_memory(
        self,
        trajectory: Trajectory,
        traj_idx: int,
        raw_trajectory_str: str,
        when_to_use: str,
    ) -> TrajectoryMemory:
        """Build a TrajectoryMemory instance from sanitized raw trajectory string."""
        workspace_id: str = self.context.get("workspace_id", "") or ""
        when_to_use = when_to_use or "Trajectory memory"

        return TrajectoryMemory(
            workspace_id=workspace_id,
            when_to_use=when_to_use,
            content=raw_trajectory_str,
            score=float(getattr(trajectory, "score", 0) or 0),
            author="system",
            metadata={
                "trajectory_index": traj_idx,
                "source_score": float(getattr(trajectory, "score", 0) or 0),
                "source_metadata": getattr(trajectory, "metadata", {}) or {},
            },
        )

    def _build_raw_trajectory_lookup(self, raw_trajectories: List[Any]) -> Dict[str, List[Dict[str, Any]]]:
        lookup: Dict[str, List[Dict[str, Any]]] = {}
        for raw in raw_trajectories:
            if not isinstance(raw, dict):
                continue
            key = self._trajectory_match_key(
                task_id=raw.get("task_id", "") or "",
                score=raw.get("score", None),
                first_message_content=self._get_first_message_content(raw),
            )
            lookup.setdefault(key, []).append(raw)
        return lookup

    def _pop_raw_candidate(self, raw_lookup: Dict[str, List[Dict[str, Any]]], trajectory: Trajectory) -> Dict[str, Any] | None:
        task_id = getattr(trajectory, "task_id", "") or ""
        score = getattr(trajectory, "score", None)
        first_message_content = self._get_first_message_content(trajectory)
        key = self._trajectory_match_key(task_id=task_id, score=score, first_message_content=first_message_content)
        candidates = raw_lookup.get(key)
        if not candidates:
            return None
        return candidates.pop(0)

    @staticmethod
    def _trajectory_match_key(task_id: str, score: Any, first_message_content: str) -> str:
        return json.dumps(
            {
                "task_id": str(task_id or ""),
                "score": score,
                "first_message_content": str(first_message_content or ""),
            },
            ensure_ascii=False,
            sort_keys=True,
        )

    def _get_first_message_content(self, trajectory: Any) -> str:
        messages = getattr(trajectory, "messages", None)
        if not messages and isinstance(trajectory, dict):
            messages = trajectory.get("messages")
        if not isinstance(messages, list) or not messages:
            return ""
        first = messages[0]
        first_dict = self._message_to_dict(first)
        return str(first_dict.get("content", "") or "").strip()

    @staticmethod
    def _message_to_dict(message: Any) -> Dict[str, Any]:
        """Normalize a message or dict into a plain dict."""
        if isinstance(message, dict):
            return message
        if hasattr(message, "model_dump"):
            return message.model_dump()
        role = getattr(message, "role", "")
        role_value = role.value if hasattr(role, "value") else str(role)
        return {
            "role": role_value,
            "content": getattr(message, "content", "") or "",
            "tool_calls": getattr(message, "tool_calls", []) or [],
            "tool_call_id": getattr(message, "tool_call_id", "") or "",
            "metadata": getattr(message, "metadata", {}) or {},
        }
