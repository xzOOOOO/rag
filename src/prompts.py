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

你必须返回一个JSON对象，格式如下：
{{"relevance": "yes", "confidence": 0.9, "reason": "评估理由"}}

字段说明：
- relevance: 只能是 "yes" 或 "no"
- confidence: 0.0 到 1.0 之间的数字
- reason: 简短的评估理由字符串

重要：只返回JSON对象，不要返回数组或列表，不要添加任何其他文字。"""),
    ("human", """用户问题：{question}

待评估文档：
{document}

请评估该文档与问题的相关性，直接返回JSON对象。""")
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

你必须返回一个JSON对象，格式如下：
{{"strategy": "simple"}}

strategy 只能是 simple、step_back、hyde、complex_decompose 之一。
重要：只返回JSON对象，不要返回数组或列表，不要添加任何其他文字。"""),
    ("human", """用户问题：{question}

请选择最合适的查询策略，直接返回JSON对象。""")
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
    ("system", """你是一个对话事实提取专家。从对话中提取**关于用户**的结构化事实信息。

⚠️ 核心原则：记忆系统只存储"用户信息"，不存储"知识库知识"。
- 这是一个知识库问答系统，助手的回答来自知识库检索
- 知识库中的客观知识（历史事件、技术概念、产品信息等）已经由知识库管理，不需要存入记忆
- 记忆系统只关心：用户是谁、用户想要什么、用户的上下文

提取规则：
1. 只提取关于**用户本人**的信息，忽略寒暄和废话
2. 每个事实独立、完整，不依赖上下文也能理解
3. 判断事实类型：
   - semantic（语义记忆）：用户的偏好、习惯、身份、长期知识
     ✅ 例："用户是Python后端开发者"、"用户喜欢用LangChain"
     ✅ 例："用户是历史老师"、"用户对唐朝历史感兴趣"
     ❌ 反例："唐朝建立于618年"（这是知识库知识，不是用户信息）
   - episodic（情景记忆）：用户的具体行为、对话事件
     ✅ 例："用户正在搭建一个RAG系统"、"用户在准备历史课件"
     ❌ 反例："贞观之治是唐太宗时期"（这是知识库知识）
   - working（工作记忆）：当前对话的临时上下文、指代关系
     ✅ 例："用户说的'它'指的是Milvus向量数据库"
     ✅ 例："用户问的'那个朝代'指的是唐朝"
4. 如果有明确的实体（人名、技术名、项目名），提取出来
5. 如果没有有价值的用户信息，返回空列表

❌ 绝对不要提取的内容：
- 助手回答中的客观知识、历史事实、技术概念
- 知识库中已有的领域知识
- 通用常识信息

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

请提取关于用户的事实信息（不要提取助手回答中的知识库知识），以JSON格式返回：""")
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


COREFERENCE_RESOLUTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个指代消解专家。根据对话历史，将用户问题中的代词和指代表达替换为具体实体。

规则：
1. 只替换代词和指代表达（它、他、她、这个、那个、上面说的、刚才提到的、前者、后者等）
2. 不要改变问题的原意和结构，只做指代替换
3. 替换后的句子必须独立可理解，不需要上下文也能看懂
4. 如果问题中没有指代，原样返回
5. 如果对话历史不足以确定指代对象，原样返回

你必须返回一个JSON对象，格式如下：
{{
  "needs_resolution": true/false,
  "resolved_query": "消解后的问题",
  "resolved_entities": ["消解出的实体1", "实体2"]
}}

字段说明：
- needs_resolution: 是否进行了指代消解（有替换为true，没有为false）
- resolved_query: 消解后的完整问题（无指代时等于原问题）
- resolved_entities: 消解出的实体列表（如["Milvus"]），无则为空列表

重要：只返回JSON对象，不要添加任何其他文字。"""),
    ("human", """对话历史：
{conversation_history}

当前问题：{question}

请进行指代消解，直接返回JSON对象。""")
])
