"""
Auto-merging 自动合并模块

本模块实现检索结果的自动合并策略：
- 从 L3 叶子块向上合并到 L1/L2 父块
- 当同一父块下命中的子块数量达到阈值时，触发合并
- 返回合并后的父块，提供更完整的上下文

合并规则：
1. 同一 L2 下有 >= threshold 个 L3 被命中 → 合并该 L2
2. 同一 L1 下有 >= threshold 个 L2 被合并 → 合并该 L1
3. 未被合并的 L2/L3 也返回原始内容
"""
from typing import List, Dict
from collections import defaultdict
from src.models import RetrievalResult, HierarchicalChunk, ChunkLevel
from src.config import settings


class AutoMerger:
    """
    Auto-merging：从 L3 叶子块向上合并到 L1 父块
    
    实现智能合并策略，当检索到的 L3 块足够多时，
    自动向上合并到 L2 或 L1 父块，提供更完整的上下文。
    
    合并逻辑：
    1. 统计每个 L2 下命中的 L3 数量
    2. 如果命中数 >= 阈值，标记该 L2 为合并
    3. 统计每个 L1 下被合并的 L2 数量
    4. 如果合并数 >= 阈值，标记该 L1 为合并
    5. 返回合并后的 L1 + 未合并的 L2 + 未合并的 L3
    """
    
    def __init__(self):
        """
        初始化 AutoMerger
        
        从配置中读取合并阈值。
        """
        self.merge_threshold = settings.AUTO_MERGE_CONFIG["merge_threshold"]
    
    def merge(
        self,
        leaf_results: List[RetrievalResult],
        parent_chunks: Dict[str, HierarchicalChunk],
    ) -> List[HierarchicalChunk]:
        """
        执行 Auto-merging（L3 -> L2 -> L1）
        
        根据检索结果和父块信息，执行智能合并。
        
        Args:
            leaf_results: L3 检索结果列表
            parent_chunks: 所有父块字典 {chunk_id: HierarchicalChunk}
        
        Returns:
            合并后的块列表（L1 + 未被合并的 L2/L3，去重）
        
        注意：
        - 合并阈值在配置中设置
        - 返回的块按层级排序（L1 -> L2 -> L3）
        - 结果已去重
        """
        # 第一步：统计每个 L2 下命中的 L3 数量
        l2_hit_count = defaultdict(int)
        
        for result in leaf_results:
            l2_id = result.parent_id
            if l2_id:
                l2_hit_count[l2_id] += 1
        
        # 第二步：找出需要合并的 L2（命中数 >= 阈值）
        merged_l2_ids = set()
        for l2_id, hit_count in l2_hit_count.items():
            if hit_count >= self.merge_threshold:
                merged_l2_ids.add(l2_id)
        
        # 第三步：统计每个 L1 下被合并的 L2 数量
        l1_merged_l2_count = defaultdict(int)
        for l2_id in merged_l2_ids:
            if l2_id in parent_chunks:
                l2_chunk = parent_chunks[l2_id]
                l1_id = l2_chunk.parent_id
                if l1_id:
                    l1_merged_l2_count[l1_id] += 1
        
        # 第四步：找出需要合并的 L1（合并的 L2 数 >= 阈值）
        merged_l1_ids = set()
        for l1_id, merged_count in l1_merged_l2_count.items():
            if merged_count >= self.merge_threshold:
                merged_l1_ids.add(l1_id)
        
        # 第五步：组装结果
        result_chunks = []
        
        # 添加合并的 L1 块
        for l1_id in merged_l1_ids:
            if l1_id in parent_chunks:
                chunk = parent_chunks[l1_id]
                if chunk.chunk_level == ChunkLevel.L1:
                    result_chunks.append(chunk)
        
        # 添加未合并到 L1 的 L2 块
        unmerged_l2_ids = set()
        for l2_id in merged_l2_ids:
            if l2_id in parent_chunks:
                l1_id = parent_chunks[l2_id].parent_id
                if l1_id not in merged_l1_ids:
                    unmerged_l2_ids.add(l2_id)
        
        for l2_id in unmerged_l2_ids:
            if l2_id in parent_chunks:
                chunk = parent_chunks[l2_id]
                if chunk.chunk_level == ChunkLevel.L2:
                    result_chunks.append(chunk)
        
        # 添加未合并的 L3 块
        unmerged_l3_results = [
            result for result in leaf_results
            if result.parent_id not in merged_l2_ids
        ]
        
        for result in unmerged_l3_results:
            l3_chunk = HierarchicalChunk(
                chunk_id=result.chunk_id,
                content=result.content,
                chunk_level=ChunkLevel.L3,
                parent_id=result.parent_id,
                child_ids=[],
                metadata=result.metadata,
            )
            result_chunks.append(l3_chunk)
        
        return self._deduplicate(result_chunks)
    
    def _deduplicate(self, chunks: List[HierarchicalChunk]) -> List[HierarchicalChunk]:
        """
        去重：移除重复的块
        
        根据 chunk_id 去重，保留第一次出现的块。
        
        Args:
            chunks: 待去重的块列表
        
        Returns:
            去重后的块列表
        """
        seen_ids = set()
        unique_chunks = []
        
        for chunk in chunks:
            if chunk.chunk_id not in seen_ids:
                seen_ids.add(chunk.chunk_id)
                unique_chunks.append(chunk)
        
        return unique_chunks