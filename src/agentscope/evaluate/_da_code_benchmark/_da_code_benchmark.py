# -*- coding: utf-8 -*-
"""The DA-Code benchmark class in agentscope."""
import json
import os
from typing import Generator
from pathlib import Path

from ._da_code_metric import DACodeAccuracy
from .._benchmark_base import BenchmarkBase
from .._task import Task


class DACodeBenchmark(BenchmarkBase):
    """The DA-Code benchmark for evaluating data analysis agents."""

    def __init__(
        self,
        data_dir: str | None = None,
        task_config_files: list[str] | None = None,
        start_index: int = 0,
        end_index: int | None = None,
    ) -> None:
        """Initialize the DACodeBenchmark

        Args:
            data_dir (`str | None`):
                The directory where the DA-Code dataset is located. If not
                provided, defaults to the da-code subdirectory.
            task_config_files (`list[str] | None`):
                List of task configuration JSONL filenames to load. If not
                provided, defaults to loading all.jsonl.
            start_index (`int`, defaults to `0`):
                The starting index of tasks to evaluate.
            end_index (`int | None`, defaults to `None`):
                The ending index of tasks to evaluate. If None, evaluates all tasks.
        """
        super().__init__(
            name="DACodeBench",
            description="The DA-Code benchmark for evaluating data analysis agents.",
        )

        if data_dir is None:
            data_dir = os.path.join(
                os.path.dirname(__file__),
                "da-code",
                "da_code",
            )
        
        self.data_dir = os.path.abspath(data_dir)
        self.config_dir = os.path.join(self.data_dir, "configs", "task")
        self.source_dir = os.path.join(self.data_dir, "source")
        self.gold_dir = os.path.join(self.data_dir, "gold")
        self.eval_config_dir = os.path.join(self.data_dir, "configs", "eval")

        if not os.path.exists(self.data_dir):
            raise RuntimeError(
                f"The data directory `{self.data_dir}` does not exist.",
            )

        if task_config_files is None:
            task_config_files = ["all.jsonl"]
        
        self.task_config_files = task_config_files
        self.start_index = start_index
        self.end_index = end_index
        self.dataset = self._load_data()

    def _load_data(self) -> list[dict]:
        """Load the dataset from the task configuration files."""
        dataset = []
        
        for config_file in self.task_config_files:
            config_path = os.path.join(self.config_dir, config_file)
            
            if not os.path.exists(config_path):
                raise FileNotFoundError(
                    f"Task config file not found: {config_path}",
                )
            
            with open(config_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        task_data = json.loads(line)
                        
                        eval_config = self._load_eval_config(task_data["id"])
                        task_data["eval_config"] = eval_config
                        
                        source_files = self._get_source_files(task_data["id"])
                        task_data["source_files"] = source_files
                        
                        gold_files = self._get_gold_files(task_data["id"])
                        task_data["gold_files"] = gold_files
                        
                        dataset.append(task_data)
        
        # Apply index filtering
        end_index = self.end_index if self.end_index is not None else len(dataset)
        if end_index > len(dataset):
            end_index = len(dataset)
        if self.start_index < 0 or self.start_index >= len(dataset):
            raise ValueError(f"start_index {self.start_index} is out of range [0, {len(dataset)})")
        if end_index < self.start_index:
            raise ValueError(f"end_index should be greater than start_index")
        
        filtered_dataset = dataset[self.start_index:end_index]
        print(f"Loaded {len(filtered_dataset)} tasks from index {self.start_index} to {end_index} (total: {len(dataset)})")
        
        return filtered_dataset

    def _load_eval_config(self, task_id: str) -> dict | None:
        """Load evaluation configuration for a specific task."""
        for eval_file in os.listdir(self.eval_config_dir):
            if not eval_file.endswith(".jsonl"):
                continue
            
            eval_path = os.path.join(self.eval_config_dir, eval_file)
            with open(eval_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        eval_data = json.loads(line)
                        if eval_data.get("id") == task_id:
                            return eval_data
        
        return None

    def _get_source_files(self, task_id: str) -> dict[str, str]:
        """Get source file paths for a specific task."""
        task_source_dir = os.path.join(self.source_dir, task_id)
        source_files = {}
        
        if os.path.exists(task_source_dir):
            for filename in os.listdir(task_source_dir):
                file_path = os.path.join(task_source_dir, filename)
                if os.path.isfile(file_path):
                    source_files[filename] = file_path
        
        return source_files

    def _get_gold_files(self, task_id: str) -> dict[str, str]:
        """Get gold standard file paths for a specific task."""
        task_gold_dir = os.path.join(self.gold_dir, task_id)
        gold_files = {}
        
        if os.path.exists(task_gold_dir):
            for filename in os.listdir(task_gold_dir):
                file_path = os.path.join(task_gold_dir, filename)
                if os.path.isfile(file_path):
                    gold_files[filename] = file_path
        
        return gold_files

    @staticmethod
    def _data_to_task(item: dict) -> Task:
        """Convert a dataset item to a Task object."""
        task_type = item.get("type", "unknown")
        hardness = item.get("hardness", "unknown")
        
        tags = {
            "type": task_type,
            "hardness": hardness,
        }
        
        metrics = []
        if item.get("eval_config"):
            eval_config = item["eval_config"]
            metrics.append(DACodeAccuracy(eval_config=eval_config, gold_files=item.get("gold_files", {}),))
        
        return Task(
            id=item["id"],
            input=item["instruction"],
            ground_truth={
                "gold_files": item.get("gold_files", {})
            },
            tags=tags,
            metrics=metrics,
            metadata={
                "eval_config": item.get("eval_config"),
                "source_files": item.get("source_files", {}),
                "gold_files": item.get("gold_files", {}),
                "post_process": item.get("post_process", []),
                "type": task_type,
                "hardness": hardness,
            },
        )

    def __iter__(self) -> Generator[Task, None, None]:
        """Iterate over the benchmark."""
        for item in self.dataset:
            yield self._data_to_task(item)

    def __getitem__(self, index: int) -> Task:
        """Get a task by index."""
        return self._data_to_task(self.dataset[index])

    def get_task_ids(self) -> list[str]:
        """Get a list of task IDs from the filtered dataset."""
        return [item["id"] for item in self.dataset]

    def __len__(self) -> int:
        """Get the length of the benchmark."""
        return len(self.dataset)
