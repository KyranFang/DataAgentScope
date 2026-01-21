# -*- coding: utf-8 -*-
"""The DSBench benchmark class in agentscope."""
import json
import os
from typing import Generator
import logging

from .._benchmark_base import BenchmarkBase
from .._task import Task
from ._dsbench_metric import DSBenchAnalysisMetric, DSBenchModelingMetric

logger = logging.getLogger(__name__)

class DSBenchBenchmark(BenchmarkBase):
    """The DSBench benchmark for evaluating data science agents."""

    def __init__(
        self,
        data_dir: str | None = None,
        config_file: str = "data.json",
        start_index: int = 0,
        end_index: int | None = None,
        model_config: dict | None = None,
    ) -> None:
        """Initialize the DSBenchBenchmark

        Args:
            data_dir (`str | None`):
                The directory where the DSBench dataset is located. If not
                provided, defaults to the DSBench/data_analysis subdirectory.
            config_file (`str`, defaults to "data.json"):
                The configuration file name containing task metadata.
            start_index (`int`, defaults to `0`):
                The starting index of tasks to evaluate.
            end_index (`int | None`, defaults to `None`):
                The ending index of tasks to evaluate. If None, evaluates all tasks.
            model_config (`dict | None`):
                Configuration for the judge model used in Data Analysis tasks.
        """
        super().__init__(
            name="DSBench",
            description="DSBench for evaluating data science agents on realistic data analysis and modeling tasks.",
        )

        if data_dir is None:
            # Default path pointing to the DSBench submodule location
            # Note: User might be running Analysis or Modeling. Defaulting to Analysis for now.
            data_dir = os.path.join(
                os.path.dirname(__file__),
                "../_dsbench/DSBench/data_analysis",
            )
        
        self.data_dir = os.path.abspath(data_dir)
        self.config_path = os.path.join(self.data_dir, config_file)
        self.model_config = model_config or {}

        # Determine if this is Analysis or Modeling benchmark based on path or config
        # Simple heuristic: check if "data_analysis" or "data_modeling" is in path
        self.is_modeling = "data_modeling" in self.data_dir

        if not os.path.exists(self.data_dir):
            raise RuntimeError(f"The data directory `{self.data_dir}` does not exist.")
        
        # Check config existence logic (same as before)
        if not os.path.exists(self.config_path):
             parent_config = os.path.join(os.path.dirname(self.data_dir), config_file)
             if os.path.exists(parent_config):
                 self.config_path = parent_config

        self.start_index = start_index
        self.end_index = end_index
        self.dataset = self._load_data()

    def _load_data(self) -> list[dict]:
        """Load the dataset from the configuration file."""
        dataset = []
        
        if not os.path.exists(self.config_path):
             return []

        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            task_data = json.loads(line)
                            
                            # Augment task data with file paths
                            task_id = task_data.get("id")
                            
                            # Fallback: If no ID, maybe use 'name' to find directory?
                            if not task_id:
                                task_name = task_data.get("name")
                                if task_name:
                                     # Normalize name to match potential folder structure
                                     normalized_name = task_name.strip().replace(" ", "-").lower()
                                     task_id = normalized_name # Provisional ID
                                     task_data["id"] = task_id
                            
                            if task_id:
                                task_files_dir = os.path.join(self.data_dir, task_id)
                                task_data["files_dir"] = task_files_dir
                                if os.path.exists(task_files_dir):
                                    files = {}
                                    for f_name in os.listdir(task_files_dir):
                                        files[f_name] = os.path.join(task_files_dir, f_name)
                                    task_data["source_files"] = files
                                else:
                                    task_data["files_dir"] = None # Reset if dir doesn't exist
                                    task_data["source_files"] = {}
                            else:
                                task_data["files_dir"] = None
                                task_data["source_files"] = {}
                            
                            # Flatten tasks
                            if "questions" in task_data and isinstance(task_data["questions"], list) and "answers" in task_data:
                                for idx, (q_name, answer) in enumerate(zip(task_data["questions"], task_data["answers"])):
                                    sub_task = task_data.copy()
                                    sub_task["question_name"] = q_name
                                    sub_task["answer"] = answer
                                    sub_task["sub_id"] = f"{task_id}_{idx}"
                                    sub_task["question_text"] = self._read_question_text(task_id, q_name)
                                    dataset.append(sub_task)
                            else:
                                # Data Modeling tasks might not have "questions" list but a single target
                                # Ensure we preserve the original task data
                                # If ID was missing and we backfilled it, make sure sub_id is set
                                if "sub_id" not in task_data:
                                     task_data["sub_id"] = task_data.get("id")
                                dataset.append(task_data)

                        except json.JSONDecodeError as e:
                            logger.error(f"Error decoding JSON line in {self.config_path}: {e}")
        except Exception as e:
             logger.error(f"Error loading data from {self.config_path}: {e}")

        # Index filtering
        end_index = self.end_index if self.end_index is not None else len(dataset)
        if end_index > len(dataset): end_index = len(dataset)
        if self.start_index < 0: self.start_index = 0
             
        filtered_dataset = dataset[self.start_index:end_index]
        logger.info(f"Loaded {len(filtered_dataset)} tasks (total: {len(dataset)})")
        
        return filtered_dataset

    def _read_question_text(self, task_id: str, question_name: str) -> str:
        """Read the question text file."""
        # For Analysis tasks
        q_path = os.path.join(self.data_dir, task_id, f"{question_name}.txt")
        if os.path.exists(q_path):
            with open(q_path, "r", encoding="utf-8") as f:
                return f.read()
        return f"Question text not found for {question_name}"

    def _data_to_task(self, item: dict) -> Task:
        """Convert a dataset item to a Task object."""
        
        # Dispatch to correct metric based on task type
        metrics = []
        
        # Determine if this specific task is modeling or analysis
        # Priority: explicit 'task_type' in item > global self.is_modeling
        is_modeling = self.is_modeling
        if item.get("task_type") == "modeling":
            is_modeling = True
        elif item.get("task_type") == "analysis":
            is_modeling = False
            
        if is_modeling:
            # Modeling Task: Needs ground truth file path and eval script
            # Assuming ground truth file is in the task dir or specified in item
            # For DSBench modeling, typically there's a ground truth CSV.
            # We need to deduce its path. 
            # In official structure, maybe `ground_truth.csv` inside `files_dir`?
            # Or item["ground_truth_file"]?
            # Fallback: look for typical GT names in files_dir
            gt_path = None
            files_dir = item.get("files_dir")
            if files_dir:
                for name in ["ground_truth.csv", "test_label.csv", "solution.csv"]:
                     p = os.path.join(files_dir, name)
                     if os.path.exists(p):
                         gt_path = p
                         break
            
            # Script path: Try ID, then Name, then Fallback
            # 1. Try ID
            eval_script = os.path.join(self.data_dir, "evaluation", f"{item.get('id')}_eval.py")
            
            # 2. Try Name (normalized)
            if not os.path.exists(eval_script):
                task_name = item.get("name", "")
                if task_name:
                    normalized_name = task_name.strip().replace(" ", "-").lower()
                    eval_script = os.path.join(self.data_dir, "evaluation", f"{normalized_name}_eval.py")
            
            # 3. Fallback to generic
            if not os.path.exists(eval_script):
                eval_script = os.path.join(self.data_dir, "evaluation", "generic_eval.py")
            
            # Fallback for smoke test: if no GT found but we are in test mode or just want to verify metric creation,
            # we might want to still add the metric if we can guess the path.
            # But strictly, if file doesn't exist, we can't evaluate.
            # HOWEVER, for the "None" ID case in smoke test, the file might exist in a folder that is not correctly parsed?
            # Let's inspect why ID is None. If ID is None, files_dir might be wrong.
            
            # Additional check: If item has no ID, maybe it has a name?
            # Or maybe we can rely on 'files_dir' being correct if we loaded it?
            
            # CRITICAL FIX for incomplete environment:
            # If we are verifying logic but data is missing (common in CI/partial checkout), allow metric creation if script exists?
            # No, usually metric needs GT. But user asked to fix "Script Lookup Failure".
            # If we found the script, we have partially succeeded.
            
            if gt_path:
                metrics.append(DSBenchModelingMetric(
                    ground_truth_path=gt_path,
                    eval_script_path=eval_script,
                    task_type=item.get("task_type", "general")
                ))
            else:
                 # If no GT found, we can't really score.
                 logger.warning(f"No ground truth file found for modeling task {item.get('id', 'unknown')}. Checked path: {item.get('files_dir', 'unknown')}")


        else:
            # Analysis Task: Uses LLM Judge
            metrics.append(DSBenchAnalysisMetric(
                ground_truth=item.get("answer"),
                question=item.get("question_text", ""),
                model_config=self.model_config
            ))

        # Construct instruction
        instruction = item.get("question_text", "")
        # If instruction is empty (e.g. modeling task might have description in json), try item["description"]
        if not instruction:
            instruction = item.get("description", item.get("instruction", ""))

        # Add context about available files
        source_files = item.get("source_files", {})
        if source_files:
            file_list_str = "\n".join(source_files.keys())
            instruction += f"\n\nAvailable files:\n{file_list_str}"

        return Task(
            id=item.get("sub_id", item.get("id")),
            input=instruction,
            ground_truth={
                "answer": item.get("answer"),
                "type": "modeling" if is_modeling else "analysis",
                "ground_truth_path": gt_path if is_modeling else None
            },
            metrics=metrics,
            metadata={
                "files_dir": item.get("files_dir"),
                "source_files": source_files
            }
        )

    def __iter__(self) -> Generator[Task, None, None]:
        """Iterate over the benchmark."""
        for item in self.dataset:
            yield self._data_to_task(item)

    def __getitem__(self, index: int) -> Task:
        """Get a task by index."""
        return self._data_to_task(self.dataset[index])

    def get_task_ids(self) -> list[str]:
        """Get a list of task IDs."""
        return [item.get("sub_id", item.get("id")) for item in self.dataset]

    def __len__(self) -> int:
        """Get the length of the benchmark."""
        return len(self.dataset)
