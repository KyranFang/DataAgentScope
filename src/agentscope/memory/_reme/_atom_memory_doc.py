
# -*- coding: utf-8 -*-
"""
Documentation definitions for ReMe Atomic Memory types.
This file contains the detailed prompts and guidelines used to generate
dynamic tool descriptions for the Agent.
"""

MEMORY_DOC_DEFINITIONS = {
    "trajectory": {
        "desc": "Record detailed task execution experiences and debugging logs.",
        "record_when": [
            "After solving technical problems or completing tasks",
            "When discovering useful techniques or approaches",
            "After implementing solutions with specific steps"
        ],
        "record_what": [
            "Step-by-step execution details",
            "Specific techniques and methods used",
            "Results, outcomes, and effectiveness"
        ],
        "retrieve_when": [
            "Asked to solve a technical problem or implement a solution",
            "Dealing with tasks that may be similar to past experiences",
            "Need to recall specific techniques or methods"
        ],
        "retrieve_benefits": [
            "Learn from past successes and mistakes",
            "Avoid reinventing the wheel",
            "Provide battle-tested solutions"
        ]
    },
    "insight": {
        "desc": "Record high-level realizations, strategic reflections, or abstract lessons.",
        "record_when": [
            "When understanding the 'why' behind a problem",
            "Distilling complex observations into simple truths",
            "Reflecting on strategic mistakes or successes"
        ],
        "record_what": [
            "General principles and rules of thumb",
            "Strategic advice for future agents",
            "The core logic or 'Aha!' moment"
        ],
        "retrieve_when": [
            "Planning a high-level strategy",
            "Need guidance on decision making principles",
            "When facing ambiguous or novel situations"
        ],
        "retrieve_benefits": [
            "Apply higher-level wisdom to new contexts",
            "Improve reasoning quality",
            "Avoid repeating strategic errors"
        ]
    },
    "pattern": {
        "desc": "Record recurring error patterns, data structures, or workflows observed.",
        "record_when": [
            "Noticing the same error occurring multiple times",
            "Identifying a consistent data structure or format",
            "Observing a recurring user behavior or request style"
        ],
        "record_what": [
            "The trigger condition for the pattern",
            "The structure of the data or error",
            "The standard solution or handling method"
        ],
        "retrieve_when": [
            "Analyzing a new dataset that looks familiar",
            "Debugging a recurring error message",
            "Identifying user intent from partial signals"
        ],
        "retrieve_benefits": [
            "Quickly identify known issues",
            "Predict future states based on history",
            "Standardize handling of common inputs"
        ]
    },
    "workflow": {
        "desc": "Record standardized operating procedures (SOPs) or code recipes.",
        "record_when": [
            "Establishing a standard procedure for a task",
            "Defining a successful code template or snippet",
            "Creating a checklist for complex operations"
        ],
        "record_what": [
            "Ordered list of actions",
            "Standardized code templates",
            "Validation checklists"
        ],
        "retrieve_when": [
            "Starting a standard task (e.g., 'setup env', 'deploy')",
            "Writing code that follows a strict template",
            "Verifying if a process is complete"
        ],
        "retrieve_benefits": [
            "Ensure consistency and compliance",
            "Speed up routine code generation",
            "Reduce missing steps in complex processes"
        ]
    },
    "skill": {
        "desc": "Record invocable, testable executable skills as functions or scripts.",
        "record_when": [
            "A successful trajectory yields a reusable function or script",
            "A complex behavior can be decomposed into a callable module",
            "A procedure benefits from a stable input/output contract"
        ],
        "record_what": [
            "Callable implementation with clear signature",
            "Input/output and side effect specification",
            "Dependencies and runtime assumptions"
        ],
        "retrieve_when": [
            "Need a verified executable to perform an operation",
            "Composing multiple reusable functions into a workflow",
            "Automating a recurring procedural task"
        ],
        "retrieve_benefits": [
            "Enable direct execution and validation",
            "Improve reuse and composability",
            "Reduce ambiguity in action planning"
        ]
    },
    "reasoningbank":{
        "desc": "",
        "record_when": [
            ""
        ],
        "record_what": [
            ""
        ],
        "retrieve_when": [
            ""
        ],
        "retrieve_benefits": [
            ""
        ]
    },
}
