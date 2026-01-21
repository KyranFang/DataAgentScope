# ReMe (Retrieval Memory) 代码库深度解析

## 1. 简介
ReMe (Retrieval Memory) 是一个基于检索的增强记忆系统，旨在为 AI Agent 提供长期的、基于经验的记忆能力。

**核心理念**：
与传统的“日志式记忆”（简单存储所有对话历史）不同，ReMe 采用**“经验式记忆”**。它通过 LLM 对原始交互数据（Trajectories）进行提炼，提取出结构化的**经验（Insights）**，并建立索引以便在未来的类似场景中检索使用。

---

## 2. 核心目录结构概览

```bash
reme_ai/
├── schema/          # [数据层] 定义记忆的数据结构 (Memory, Trajectory 等)
├── service/         # [服务层] 对外暴露的 API 接口 (增删改查)
├── summary/         # [写入流水线] 负责从原始对话中提炼经验 (Ingestion & Extraction)
├── retrieve/        # [读取流水线] 负责检索相关记忆 (Query Building & Reranking)
├── vector_store/    # [存储层] 负责与向量数据库交互
└── agent/           # [应用层] 内置的 Agent 实现示例
```

---

## 3. 核心数据模型 (`reme_ai/schema`)

所有记忆类型均继承自 `BaseMemory`，其核心设计思想是将**索引（Index）**与**内容（Content）**分离。

### 3.1 `BaseMemory` (`memory.py`)
这是所有记忆的基类。

*   **`when_to_use` (Index)**:
    *   **定义**: 描述该记忆适用的场景或触发条件。
    *   **作用**: 用于向量检索（Embedding）。当新任务的 Query 与此字段语义相似时，该记忆被召回。
    *   *例子*: "When analyzing a complex company in dynamic industries like tech or EVs."
*   **`content` (Payload)**:
    *   **定义**: 实际的经验、教训或知识。
    *   **作用**: 检索后注入到 Agent 的 Context 中，指导当前决策。
    *   *例子*: "Decompose the query into historical, financial, and operational subtasks..."
*   **`metadata`**: 存储额外属性（如 `score`, `author`, `tags`）。

### 3.2 主要子类
*   **`TaskMemory`**: 存储任务执行的经验（成功/失败的教训）。
*   **`PersonalMemory`**: 存储关于用户的个性化信息（偏好、习惯）。
*   **`ToolMemory`**: 存储工具调用的统计信息和结果摘要。

---

## 4. 服务层架构 (`reme_ai/service`)

服务层采用 **Service-Flow** 模式：Service 类负责接口定义，底层的业务逻辑（如提炼、检索）通过 **Flow** (基于 `flowllm` 框架) 编排执行。

### 4.1 `AgentscopeRuntimeMemoryService`
抽象基类，定义了标准接口：
*   `add_memory(user_id, messages)`: 写入记忆。
*   `search_memory(user_id, messages)`: 检索记忆。
*   `delete_memory(...)`: 删除记忆。

### 4.2 `TaskMemoryService` (`task_memory_service.py`)
针对任务记忆的具体实现。

*   **写入流程 (`add_memory`)**:
    1.  接收原始对话 (`messages`)。
    2.  包装为 `Trajectory` 对象。
    3.  调用 Flow: `summary_task_memory`。
    4.  该 Flow 会运行一系列 Ops（如 `SimpleSummaryOp`）来提炼经验。
    
*   **读取流程 (`search_memory`)**:
    1.  接收当前对话上下文。
    2.  调用 Flow: `retrieve_task_memory`。
    3.  该 Flow 运行 `BuildQueryOp` -> `VectorSearch` -> `RerankOp` 等步骤。

---

## 5. 写入流水线 (`reme_ai/summary`)

这是 ReMe 的“大脑”，负责将非结构化数据转化为结构化记忆。

### 关键组件：`SimpleSummaryOp` (`summary/task/simple_summary_op.py`)
这个 Operator 展示了记忆提炼的核心逻辑：

1.  **输入**: 一个完整的对话轨迹 (`Trajectory`)。
2.  **判断**: 根据 `trajectory.score` 判断是成功经验还是失败教训。
3.  **LLM 处理**:
    *   构建 Prompt（包含对话历史）。
    *   要求 LLM 输出 JSON 格式，包含 `when_to_use` 和 `memory` (content) 字段。
4.  **输出**: 生成 `TaskMemory` 对象列表。

**代码片段示意**:
```python
# 伪代码逻辑
prompt = f"""
Review the following interaction:
{execution_process}

Extract key insights. Output format:
[
  {
    "when_to_use": "Describe the scenario where this insight is applicable",
    "memory": "The specific advice or insight"
  }
]
"""
result = llm.chat(prompt)
return parse_json(result)
```

---

## 6. 读取流水线 (`reme_ai/retrieve`)

负责精准地找到相关记忆。

### 关键组件：`BuildQueryOp` (`retrieve/task/build_query_op.py`)
检索的第一步是构建一个高质量的查询（Query）。

1.  **策略 A (LLM Build)**:
    *   将最近的对话历史发给 LLM。
    *   Prompt: "Based on the conversation, generate a search query to find relevant past experiences."
    *   优点: 语义更准确，能理解上下文意图。
2.  **策略 B (Rule-based)**:
    *   简单拼接最后几条消息。
    *   优点: 速度快，省 Token。

---

## 7. 实战：如何新增一种 Memory 类型

假设我们要新增 **`KnowledgeMemory`**（用于存储从文档中提取的静态知识）。

### 步骤 1: 定义 Schema
修改 `reme_ai/schema/memory.py`:
```python
class KnowledgeMemory(BaseMemory):
    memory_type: str = Field(default="knowledge")
    source_url: str = Field(default="")
    
    def to_vector_node(self):
        # 定义如何存入向量库
        return VectorNode(
            content=self.content,  # 知识直接作为索引
            metadata={"source": self.source_url, ...}
        )
```

### 步骤 2: 实现 Service
新建 `reme_ai/service/knowledge_memory_service.py`:
*   继承 `AgentscopeRuntimeMemoryService`。
*   实现 `add_memory`: 逻辑可能是 "Text Split -> Summary -> Embedding"。

### 步骤 3: 定义 Flow/Op
*   在 `reme_ai/summary/knowledge/` 下创建 Op，定义如何从长文本中提取知识点。

---

## 8. 数据样例分析

查看 `cookbook/simple_demo/task_memory.jsonl` 可以看到实际存储的数据：

```json
{
  "memory_type": "task",
  "when_to_use": "When analyzing a complex, multi-faceted company...",
  "content": "The agent successfully decomposed the broad query... into four distinct subtasks...",
  "score": 0.92,
  "metadata": {
    "tags": ["decomposition", "strategy"],
    "tools_used": ["web_search"]
  }
}
```

*   **Search**: 当用户问 "How to analyze Apple?" 时，向量数据库会计算这个问题与 `when_to_use` 的相似度。
*   **Retrieve**: 命中上述记忆。
*   **Apply**: Agent 看到 `content` 中的建议（"拆解为子任务"），从而模仿这个优秀的策略。