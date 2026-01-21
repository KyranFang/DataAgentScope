# -*- coding: utf-8 -*-
"""General evaluator implementation in AgentScope, which is easy to debug
compared to the RayEvaluator."""
import logging
from typing import Callable, Awaitable, Coroutine, Any

from ._evaluator_base import EvaluatorBase
from .._evaluator_storage import EvaluatorStorageBase
from .._task import Task
from .._solution import SolutionOutput
from .._benchmark_base import BenchmarkBase

logger = logging.getLogger(__name__)


class GeneralEvaluator(EvaluatorBase):
    """The general evaluator that support users to debug their evaluation"""

    def __init__(
        self,
        name: str,
        benchmark: BenchmarkBase,
        n_repeat: int,
        storage: EvaluatorStorageBase,
        n_workers: int,
        generate_only: bool = False,
        evaluate_only: bool = False,
        overwrite_evaluation: bool = False,
        on_task_all_repeats_done: Callable[[Task, list], Awaitable[None]] = None,
    ) -> None:
        """Initialize the evaluator."""
        super().__init__(
            name=name,
            benchmark=benchmark,
            n_repeat=n_repeat,
            storage=storage,
        )

        assert isinstance(benchmark, BenchmarkBase)

        assert n_repeat >= 1, "n_repeat must be at least 1"

        assert n_workers >= 1, "n_workers must be at least 1"

        self.benchmark = benchmark
        self.n_repeat = n_repeat
        self.n_workers = n_workers
        self.generate_only = generate_only
        self.evaluate_only = evaluate_only
        self.overwrite_evaluation = overwrite_evaluation
        self.on_task_all_repeats_done = on_task_all_repeats_done

    async def run_evaluation(
        self,
        task: Task,
        repeat_id: str,
        solution_output: SolutionOutput,
    ) -> None:
        """Run the evaluation for a task and solution result."""
        evaluation_results = await task.evaluate(solution_output)
        # store the evaluation result
        for result in evaluation_results:
            self.storage.save_evaluation_result(
                task_id=task.id,
                repeat_id=repeat_id,
                evaluation=result,
            )

    async def run_solution(
        self,
        repeat_id: str,
        task: Task,
        solution: Callable[[Task, Callable], Awaitable[SolutionOutput]],
    ) -> None:
        """Generate a solution to a task and evaluate."""
        solution_exists = self.storage.solution_result_exists(task.id, repeat_id,)

        if self.evaluate_only and not solution_exists:
            logger.warning(
                f"Solution for task {task.id} (repeat {repeat_id}) "
                f"does not exist and evaluate_only is set. Skipping.",
            )
            return

        if solution_exists:
            solution_result = self.storage.get_solution_result( task.id, repeat_id, )
        else:
            # Run the solution
            solution_result = await solution(
                task,
                self.storage.get_agent_pre_print_hook(
                    task.id,
                    repeat_id,
                ),
            )
            self.storage.save_solution_result(
                task.id,
                repeat_id,
                solution_result,
            )

        if self.generate_only:
            return

        # Evaluate the solution with the
        for metric in task.metrics:
            if self.overwrite_evaluation or not self.storage.evaluation_result_exists(task.id,repeat_id,metric.name,):
                await self.run_evaluation(
                    task,
                    repeat_id,
                    solution_result,
                )

    async def run(
        self,
        solution: Callable[
            [Task, Callable],
            Coroutine[Any, Any, SolutionOutput],
        ],
    ) -> None:
        """Run the ray-based distributed and parallel evaluation, and get the
        results.

        Args:
            solution (`Callable[[Task, Callable], Coroutine[Any, Any, \
            SolutionOutput]]`):
                A async function that takes a `Task` instance and a pre-print
                hook function as input, returns a `SolutionOutput` instance.
        """

        await self._save_evaluation_meta()
        for task in self.benchmark:
            task_results_buffer = []

            for repeat_id in range(self.n_repeat):
                await self.run_solution(
                    str(repeat_id),
                    task,
                    solution,
                )

                # 2. Retrieve the result we just computed (or loaded)
                # TODO: Duplicate IO: store then retrieve, could optimize
                if self.on_task_all_repeats_done:
                    # We only need to load if the callback is enabled
                    sol_res = self.storage.get_solution_result(task.id, str(repeat_id))
                    # need evaluation results
                    eval_res = []
                    for metric in task.metrics:
                        if self.storage.evaluation_result_exists(task.id, str(repeat_id), metric.name):
                            eval_res.append(
                                self.storage.get_evaluation_result(task.id, str(repeat_id), metric.name)
                            )
                    
                    task_results_buffer.append({
                        "repeat_id": str(repeat_id),
                        "solution": sol_res,
                        "evaluation": eval_res
                    })

            # 3. Trigger aggregation callback
            if self.on_task_all_repeats_done:
                await self.on_task_all_repeats_done(task, task_results_buffer)

        await self.aggregate()
