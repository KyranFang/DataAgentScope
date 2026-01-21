# -*- coding: utf-8 -*-
"""Metrics for DSBench benchmark evaluation."""
import logging
import os
import pandas as pd
import asyncio

from typing import Any, Optional

from .._metric_base import MetricBase, MetricResult, MetricType
from .._solution import SolutionOutput

from agentscope.model import OpenRouterChatModel
from agentscope.formatter import OpenAIChatFormatter
from agentscope.message import Msg

logger = logging.getLogger(__name__)

class DSBenchAnalysisMetric(MetricBase):
    """Metric for DSBench Data Analysis tasks using LLM Judge."""

    def __init__(
        self,
        ground_truth: Any,
        question: str,
        model_config: dict,
    ) -> None:
        super().__init__(
            name="DSBench Analysis Accuracy",
            metric_type=MetricType.NUMERICAL,
            description="Evaluates data analysis tasks using an LLM judge",
        )
        self.ground_truth = ground_truth
        self.question = question
        self.model_config = model_config
        
        model_name = model_config.get("model_name")
            
        self.judge_model = OpenRouterChatModel(
                model_name=model_name,
            )
        self.formatter = OpenAIChatFormatter()

    def _construct_judge_prompt(self, question: str, answer: str, prediction: str) -> str:
        """Construct the prompt strictly following DSBench official logic."""
        prompt = (
            f"Please judge whether the generated answer is right or wrong. We require that the correct answer "
            f"to the prediction gives a clear answer, not just a calculation process or a disassembly of ideas. "
            f"The question is {question}. The true answer is \n {answer}. \n The predicted answer is \n {prediction}.\n "
            f"If the predicted answer is right, please output True. Otherwise output Flase. "
            f"Don't output any other text content. You only can output True or False."
        )
        return prompt

    async def _call_llm_judge(self, prompt: str) -> bool:
        """Call the LLM to judge the answer."""
        if not self.judge_model:
            logger.warning("Judge model not initialized. Returning False.")
            return False

        msg = Msg("user", prompt, role="user")      
        response = await self.judge_model(msg)
        content = response.text if hasattr(response, "text") else str(response)
        
        # Simple parsing as per prompt instruction (True/False)
        content_lower = content.strip().lower()
        if "true" in content_lower:
            return True
        elif "false" in content_lower:
            return False

    async def __call__(self, solution: SolutionOutput, *args: Any, **kwargs: Any) -> MetricResult:
        try:
            # 1. Extract Prediction
            pred_answer = ""
            if isinstance(solution.output, dict):
                pred_answer = solution.output.get("answer", solution.output.get("output", ""))
            else:
                pred_answer = str(solution.output)

            # 2. Construct Prompt
            prompt = self._construct_judge_prompt(self.question, str(self.ground_truth), pred_answer)

            # 3. Call Judge
            # In a real run, we need the model. 
            # We will try to use a model passed in kwargs if available, or self.model_config.
            
            # Use await self._call_llm_judge(prompt) which can be mocked
            judge_response = await self._call_llm_judge(prompt)
            
            judge_result = False
            if isinstance(judge_response, bool):
                judge_result = judge_response
            elif isinstance(judge_response, str) and "true" in judge_response.lower():
                judge_result = True
            
            score = 1.0 if judge_result else 0.0

            return MetricResult(
                name=self.name,
                result=score,
                message=f"Judge result: {judge_result}",
                metadata={
                    "prompt": prompt,
                    "judge_raw_output": judge_response
                },
            )
        except Exception as e:
            return MetricResult(
                name=self.name,
                result=0.0,
                message=f"Evaluation failed: {str(e)}",
                metadata={"error": str(e)},
            )


class DSBenchModelingMetric(MetricBase):
    """Metric for DSBench Data Modeling tasks using execution-based evaluation."""

    def __init__(
        self,
        ground_truth_path: str,
        eval_script_path: str,
        task_type: str = "general", 
    ) -> None:
        """
        Args:
            ground_truth_path: Path to the ground truth CSV file.
            eval_script_path: Path to the specific evaluation script (e.g., titanic_eval.py).
            task_type: Type of modeling task (classification, regression, etc.) to select default metric if script is missing.
        """
        super().__init__(
            name="DSBench Modeling Accuracy",
            metric_type=MetricType.NUMERICAL,
            description="Evaluates data modeling tasks by executing official evaluation scripts",
        )
        self.ground_truth_path = ground_truth_path
        self.eval_script_path = eval_script_path
        self.task_type = task_type

    def _load_module_from_path(self, path: str):
        """Dynamic import of the evaluation script."""
        import importlib.util
        spec = importlib.util.spec_from_file_location("dsbench_eval_module", path)
        if spec and spec.loader:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
        return None

    def _evaluate_solution(self, solution: SolutionOutput) -> float:
        """Evaluate by running the task-specific eval script."""
        
        # 1. Locate User Submission File
        # The agent should have produced a file (e.g., submission.csv) and put its path in solution.output or meta.
        submission_path = None
        if isinstance(solution.output, dict):
            submission_path = solution.output.get("file_path")
        elif isinstance(solution.output, str) and os.path.exists(solution.output):
            submission_path = solution.output
            
        if not submission_path:
            # Try looking in the output directory if provided in meta
            output_dir = solution.meta.get("output_dir") if solution.meta else None
            if output_dir:
                # Look for common submission filenames
                for name in ["submission.csv", "result.csv", "predict.csv"]:
                    p = os.path.join(output_dir, name)
                    if os.path.exists(p):
                        submission_path = p
                        break
        
        if not submission_path or not os.path.exists(submission_path):
            raise FileNotFoundError("Submission file not found in solution output.")

        # 2. Run Evaluation Logic
        # Case A: We have a specific eval script (e.g., titanic_eval.py)
        if self.eval_script_path and os.path.exists(self.eval_script_path):
            eval_module = self._load_module_from_path(self.eval_script_path)
            if hasattr(eval_module, "evaluate"):
                # Assuming the standard interface is evaluate(truth_path, submission_path)
                # We might need to adapt arguments based on inspection of specific scripts
                return eval_module.evaluate(self.ground_truth_path, submission_path)
            elif hasattr(eval_module, "score"):
                return eval_module.score(self.ground_truth_path, submission_path)
        
        # Case B: Fallback / General Evaluation (using sklearn directly)
        # This handles cases where we just have a metric name like "Accuracy" or "RMSE"
        
        # Load Data
        df_gt = pd.read_csv(self.ground_truth_path)
        df_sub = pd.read_csv(submission_path)
        
        # Basic alignment check
        if len(df_gt) != len(df_sub):
            logger.warning("Submission length mismatch.")
            # Depending on task, might intersect indices or fail
            # For strictness, fail or return 0
            return 0.0

        # Select Metric based on task_type or default
        # TODO: Implement specific metric calculations (F1, Accuracy, MSE)
        # For now, simple accuracy on the last column (common in Kaggle style)
        
        y_true = df_gt.iloc[:, -1]
        y_pred = df_sub.iloc[:, -1]
        
        from sklearn.metrics import accuracy_score, mean_squared_error
        
        if "regression" in self.task_type.lower():
            return -mean_squared_error(y_true, y_pred) # Negative MSE so higher is better? Or just return MSE.
        else:
            # Default to accuracy
            # Ensure types match
            if y_true.dtype != y_pred.dtype:
                try:
                    y_pred = y_pred.astype(y_true.dtype)
                except:
                    pass
            return accuracy_score(y_true, y_pred)

    async def __call__(self, solution: SolutionOutput, *args: Any, **kwargs: Any) -> MetricResult:
        try:
            score = self._evaluate_solution(solution)
            return MetricResult(
                name=self.name,
                result=score,
                message=f"Modeling Score: {score}",
                metadata={
                    "ground_truth_path": self.ground_truth_path,
                    "submission_path": str(solution.output)
                },
            )
        except Exception as e:
            return MetricResult(
                name=self.name,
                result=0.0,
                message=f"Evaluation failed: {str(e)}",
                metadata={"error": str(e)},
            )
