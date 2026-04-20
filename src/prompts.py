from langchain_core.prompts import ChatPromptTemplate, PromptTemplate


# 相关性打分 Prompt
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

请评估该文档的相关性。""")
])


# Step-back 重写 Prompt
STEP_BACK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的查询优化专家。你的任务是将具体问题抽象化为更宽泛的上位问题，以便检索更全面的背景信息。"),
    ("human", """原始问题：{question}

请生成一个更抽象、更宽泛的 step-back 问题，能够涵盖原始问题的核心概念但范围更广。

Step-back 问题：""")
])


# HyDE (Hypothetical Document Embedding) Prompt
HYDE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "你是一个领域专家。你的任务是根据用户问题，生成一个假设性的答案文档。这个文档应该包含可能回答该问题的典型信息和专业术语。"),
    ("human", """用户问题：{question}

请生成一个假设性的专业文档，包含回答该问题可能涉及的关键信息、概念和术语。

假设性文档：""")
])


# Complex 问题分解 Prompt
COMPLEX_REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的问题分析师。你的任务是将复杂问题分解为多个独立的子问题，每个子问题关注一个具体方面。"),
    ("human", """原始复杂问题：{question}

请将这个问题分解为 2-3 个独立的子问题，每个子问题：
1. 聚焦一个具体方面
2. 表述清晰明确
3. 彼此独立但共同覆盖原问题

分解后的子问题（用换行分隔）：""")
])


# 答案生成 Prompt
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


# 答案评估 Prompt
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

