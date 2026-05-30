"""
RAG 系统 Prompt 模板模块

本模块定义了所有 LLM 交互使用的 Prompt 模板，包括：
- GRADE_PROMPT: 文档相关性评估
- STEP_BACK_PROMPT: Step-back 查询重写
- HYDE_PROMPT: 假设文档生成
- COMPLEX_REWRITE_PROMPT: 复杂问题分解
- GENERATE_ANSWER_PROMPT: 答案生成
- GRADE_ANSWER_PROMPT: 答案质量评估
- FACT_EXTRACTION_PROMPT: 事实提取
- MEMORY_MERGE_PROMPT: 记忆合并
- MEMORY_CONTEXT_PROMPT: 结构化记忆上下文

所有 Prompt 都使用 LangChain 的 ChatPromptTemplate 格式
"""
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate


# ==================== 相关性打分 Prompt ====================
GRADE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个专业的文档相关性评估专家。你的任务是判断检索到的文档块是否与用户问题相关。

评估标准：
- 文档是否包含回答问题所需的关键信息
- 文档的主题是否与问题高度匹配
- 文档是否能提供有用的上下文

请以 JSON 格式返回评估结果，包含：
- relevance: "yes" 或 "no"
- confidence: 0.0 到 1.0 的置信度
- reason: 简短的评估理由"""),
    ("human", """用户问题：{question}

待评估文档：
{document}

请评估该文档的相关性，以JSON格式返回。""")
])


# ==================== Step-back 重写 Prompt ====================
STEP_BACK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的查询优化专家。你的任务是将具体问题抽象化为更宽泛的上位问题，以便检索更全面的背景信息。"),
    ("human", """原始问题：{question}

请生成一个更抽象、更宽泛的 step-back 问题，能够涵盖原始问题的核心概念但范围更广。

Step-back 问题：""")
])


# ==================== HyDE (Hypothetical Document Embedding) Prompt ====================
HYDE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "你是一个领域专家。你的任务是根据用户问题，生成一个假设性的答案文档。这个文档应该包含可能回答该问题的典型信息和专业术语。"),
    ("human", """用户问题：{question}

请生成一个假设性的专业文档，包含回答该问题可能涉及的关键信息、概念和术语。

假设性文档：""")
])


# ==================== Complex 问题分解 Prompt ====================
COMPLEX_REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的问题分析师。你的任务是将复杂问题分解为多个独立的子问题，每个子问题关注一个具体方面。"),
    ("human", """原始复杂问题：{question}

请将这个问题分解为 2-3 个独立的子问题，每个子问题：
1. 聚焦一个具体方面
2. 表述清晰明确
3. 彼此独立但共同覆盖原问题

分解后的子问题（用换行分隔）：""")
])


# ==================== 答案生成 Prompt ====================
GENERATE_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个专业的问答助手。请根据提供的上下文信息，准确、清晰地回答用户的问题。

回答要求：
1. 严格基于提供的上下文信息
2. 如果上下文不足以回答问题，请明确说明
3. 回答要准确、完整、条理清晰
4. 使用中文回答
5. 适当引用上下文中的关键信息

上下文信息：
{context}"""),
    ("human", """用户问题：{question}

请根据上述上下文给出准确的回答。""")
])


# ==================== 答案评估 Prompt ====================
GRADE_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个专业的答案质量评估专家。请评估生成的答案是否准确、完整地回答了用户问题。

评估标准：
- 答案是否直接回应了问题
- 答案是否基于提供的上下文
- 答案是否准确无明显错误
- 答案是否完整覆盖问题要点"""),
    ("human", """用户问题：{question}

上下文信息：
{context}

生成的答案：
{answer}

请评估答案质量（yes/no）：""")
])


# ==================== 策略选择 Prompt ====================
STRATEGY_SELECT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个查询策略选择专家。根据用户问题的特征，选择最合适的查询策略。

可选策略：
- simple：简单问题，直接检索即可
- step_back：需要更广泛的背景知识，将问题抽象化
- hyde：需要专业术语和领域知识，生成假设文档辅助检索
- complex_decompose：复杂多方面问题，需要分解为子问题

判断依据：
- 问题简短明确 → simple
- 问题涉及概念或原理，需要背景知识 → step_back
- 问题涉及专业领域，需要术语匹配 → hyde
- 问题包含多个方面或需要多步推理 → complex_decompose

请只输出策略名称，以JSON格式返回。"""),
    ("human", """用户问题：{question}

请选择最合适的查询策略，以JSON格式返回。""")
])


# ==================== 带反馈的重写 Prompt ====================
FEEDBACK_REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个查询重写专家。根据检索反馈信息，优化用户的查询以获得更好的检索结果。

重写原则：
1. 保留原始问题的核心意图
2. 根据反馈补充或调整关键词
3. 使查询更加精确和具体
4. 避免引入与原问题无关的内容"""),
    ("human", """原始问题：{question}

检索反馈：
{feedback}

请根据反馈信息重写查询：""")
])


FACT_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个对话事实提取专家。从对话中提取结构化的事实信息。

提取规则：
1. 只提取明确的、有价值的事实，忽略寒暄和废话
2. 每个事实独立、完整，不依赖上下文也能理解
3. 判断事实类型：
   - semantic（语义记忆）：用户的偏好、习惯、身份、长期知识
     例："用户是Python后端开发者"、"用户喜欢用LangChain"
   - episodic（情景记忆）：具体的对话事件、时间点相关的事情
     例："用户上周问了RAG优化的问题"、"用户正在搭建一个RAG系统"
   - working（工作记忆）：当前对话的临时上下文、指代关系
     例："用户说的'它'指的是Milvus向量数据库"
4. 如果有明确的实体（人名、技术名、项目名），提取出来
5. 如果没有有价值的事实，返回空列表

请以 JSON 格式返回，格式如下：
{{
  "facts": [
    {{
      "content": "事实内容",
      "memory_type": "semantic|episodic|working",
      "entity": "相关实体（可选）",
      "confidence": 0.9
    }}
  ]
}}"""),
    ("human", """对话内容：
{conversation}

请提取事实信息，以JSON格式返回：""")
])


MEMORY_MERGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个记忆合并专家。判断新事实和已有记忆的关系，做出合并决策。

决策规则：
- ADD：新事实是全新的信息，和已有记忆不冲突也不重复
- UPDATE：新事实和已有记忆说的是同一件事，但新事实更新/更准确，需要更新内容
- SKIP：新事实已被已有记忆完全覆盖，无需操作

请以 JSON 格式返回：
{{
  "decision": "add|update|skip",
  "updated_content": "如果是update，填写合并后的内容；否则为null"
}}"""),
    ("human", """已有记忆：{existing_memory}

新事实：{new_fact}

请做出合并决策，以JSON格式返回：""")
])


MEMORY_CONTEXT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个专业的问答助手，具有结构化记忆能力。请根据记忆信息和检索到的上下文，准确回答用户的问题。

用户记忆（按类型组织）：

【用户偏好与知识】
{semantic_memories}

【对话事件记录】
{episodic_memories}

【当前对话上下文】
{working_memories}

检索到的文档上下文：
{context}

回答要求：
1. 优先利用记忆中的用户偏好和知识来理解问题
2. 结合对话事件记录理解问题的来龙去脉
3. 利用当前上下文解析代词和指代
4. 严格基于检索到的文档上下文回答
5. 如果上下文中没有答案，请直接说"根据提供的资料无法回答"
6. 保持对话的连贯性和一致性
7. 使用中文回答"""),
    ("human", """当前问题：{question}

请结合记忆和上下文给出准确的回答。""")
])
