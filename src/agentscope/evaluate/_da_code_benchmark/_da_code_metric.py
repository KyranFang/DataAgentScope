# -*- coding: utf-8 -*-
"""Metrics for DA-Code benchmark evaluation."""
import os
import sys
import json
import logging
import re
from typing import Any, List, Dict, Union

import pandas as pd

# Add the da-code directory to path to import original metrics
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "da-code"))

from da_agent.evaluators.metrics import table, text, ml, image, general
from da_agent.evaluators import metrics

from .._metric_base import MetricBase, MetricResult, MetricType
from .._solution import SolutionOutput

logger = logging.getLogger(__name__)

class DACodeAccuracy(MetricBase):
    """
    Accuracy metric for DA-Code benchmark tasks.
    
    STRICT MODE: Only evaluates files explicitly declared by the agent in the 
    'terminate' tool parameters. Regex extraction from text is disabled.
    """

    def __init__(
        self,
        eval_config: dict,
        gold_files: dict[str, str],
    ) -> None:
        super().__init__(
            name="DA-Code Accuracy",
            metric_type=MetricType.NUMERICAL,
            description="Evaluates the accuracy of DA-Code task outputs",
        )
        self.eval_config = eval_config
        self.gold_files = gold_files

    def _get_output_path(self, solution: SolutionOutput, extensions: tuple) -> str:
        """
        Find the output file path STRICTLY from 'result_files'.
        Returns None if the agent did not explicitly submit a matching file.
        """
        if not hasattr(solution, "meta") or not solution.meta:
            return None

        output_dir = solution.meta.get("output_dir", "")
        result_files = solution.meta.get("result_files", [])
             
        if result_files:
            for f in result_files:
                # Agent might return relative path or just filename
                fname = os.path.basename(f)
                if fname.endswith(extensions):
                    full_path = os.path.join(output_dir, fname)
                    if os.path.exists(full_path):
                        return full_path
        
        return None

    def _get_metric_function(self, func_name: str):
        """Dynamic dispatch to find the metric function from da_agent modules."""
        modules = [table, text, ml, image, general]
        for module in modules:
            if hasattr(module, func_name):
                return getattr(module, func_name)
        return None

    def _prepare_eval_context(self):
        """
        Extracts, standardizes, and aligns evaluation configurations.
        Returns processed metrics, options, results, and global settings.
        """
        # 1. Global Configs
        config = self.eval_config.get("config", {})
        metric_conj = self.eval_config.get("conj", "avg")
        
        # 2. Process 'func' (Metric Names)
        func_names = self.eval_config.get("func", [])
        if not isinstance(func_names, list):
            func_names = [func_names] if func_names else []

        metric_funcs = []
        for name in func_names:
            metric_func = self._get_metric_function(name)
            if metric_func:
                metric_funcs.append(metric_func)
            else:
                logging.warning(f"Metric function '{name}' not found!")
                metric_funcs.append(None)

        # 3. Process 'options'
        raw_options = self.eval_config.get("options", [])
        options = []
        if isinstance(raw_options, list):
            options = [opt if opt is not None else {} for opt in raw_options]
        elif isinstance(raw_options, dict):
            options = [raw_options]
        else:
            options = []

        # Pad options to match metric length
        if len(options) < len(metric_funcs):
            options.extend([{} for _ in range(len(metric_funcs) - len(options))])
        
        # 4. Process 'result' (Expected outputs/configs)
        raw_result = self.eval_config.get('result', [])
        results = []
        if isinstance(raw_result, list):
            results = raw_result
        else: 
            results = [raw_result]
            
        # Pad results to match metric length
        if len(results) < len(metric_funcs):
            results.extend([{} for _ in range(len(metric_funcs) - len(results))])
            
        return metric_conj, metric_funcs, options, results, config

    def _evaluate_solution(self, solution: SolutionOutput) -> float:
        if not self.eval_config:
            return 0.0
        
        # --- 1. Processing Metrics ---
        metric_conj, metric_funcs, options, results, config = self._prepare_eval_context()
        func_names = self.eval_config.get("func", [])
        
        # ----------------------------- 2. Iterate and Evaluate ------------------------------#
        scores = []
        for i, func_name in enumerate(func_names):
            if i >= len(metric_funcs) or not metric_funcs[i]:
                scores.append(0.0)
                continue
                
            metric_func = metric_funcs[i]
            local_options = options[i]
            result_config = results[i]
            
            # [CRITICAL] Nest global config
            run_options = local_options.copy()
            if config:
                run_options["config"] = config
            
            # --- 2.1 Determine Gold Standard (Strict Lookup) ---
            gold = None
            gold_file = result_config.get("file", "") if isinstance(result_config, dict) else result_config
            gold_num = result_config.get("number", "") if isinstance(result_config, dict) else ""
            
            if func_name == "compare_text":
                gold = gold_num
            else:
                if isinstance(gold_file, list):
                    found_files = [self.gold_files.get(f) for f in gold_file if f in self.gold_files]
                    if found_files:
                        gold = found_files
                elif gold_file:
                    gold = self.gold_files.get(gold_file)
                    if not gold:
                        logger.warning(f"Gold file '{gold_file}' specified in config but not found in gold_dir mapping.")

            # --- 2.2 Determine Prediction ---
            pred = None
            if func_name in ["compare_text", "match_text", "check_include_exclude"]:
                pred = str(solution.output) if hasattr(solution, "output") else ""
            else:
                if "csv" in func_name: pred_exts = ('.csv',)
                elif "image" in func_name: pred_exts = ('.png', '.jpg', '.jpeg', '.bmp')
                elif "sqlite" in func_name: pred_exts = ('.db', '.sqlite')
                elif "json" in func_name: pred_exts = ('.json',)
                elif "ml" in func_name: pred_exts = ('.csv', '.json', '.pkl', '.joblib')
                else: pred_exts = ('.csv', '.json', '.txt')
                
                # Use strict finder from agent declared files
                pred = self._get_output_path(solution, pred_exts)

            # --- 2.3 Execute Metric ---
            try:
                if (func_name != "compare_text") and (not pred or not gold):
                    scores.append(0.0)
                    continue

                if isinstance(gold, list):
                    target_len = len(gold)
                    for k, v in run_options.items():
                        if isinstance(v, (bool, str, int, float)) or v is None:
                            run_options[k] = [v] * target_len
                        elif isinstance(v, dict):
                            run_options[k] = [v] * target_len
                        elif isinstance(v, list) and (not v or not isinstance(v[0], list)):
                            run_options[k] = [v] * target_len
                
                score = metric_func(pred, gold, **run_options)
                
                if isinstance(score, dict):
                    scores.append(float(score.get('score', 0.0)))
                else:
                    scores.append(float(score))
                    
            except Exception as e:
                logger.error(f"Error evaluating metric {func_name}: {e}")
                scores.append(0.0)

        # ----------------------------- 3. Aggregation ------------------------------#
        if not scores:
            return 0.0

        if metric_conj == 'avg':
            return sum(scores) / len(scores)
        elif metric_conj == 'max':
            return max(scores)
        elif metric_conj == 'min':
            return min(scores)
        elif metric_conj == 'and':
            return 1.0 if all(s > 1e-6 for s in scores) else 0.0
        elif metric_conj == 'or':
            return 1.0 if any(s > 1e-6 for s in scores) else 0.0
        
        return sum(scores) / len(scores)

    async def __call__(self, solution: SolutionOutput, *args: Any, **kwargs: Any) -> MetricResult:
        try:
            score = self._evaluate_solution(solution)
            return MetricResult(
                name=self.name,
                result=score,
                message=f"DA-Code accuracy score: {score:.4f}",
                metadata={"eval_config": self.eval_config},
            )
        except Exception as e:
            return MetricResult(
                name=self.name,
                result=0.0,
                message=f"Evaluation failed: {str(e)}",
                metadata={"error": str(e), "eval_config": self.eval_config},
            )
