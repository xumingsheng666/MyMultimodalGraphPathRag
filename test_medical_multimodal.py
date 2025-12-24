import os
import sys
import json
import asyncio
from pathlib import Path

# 清除代理
for var in ['http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY']:
    os.environ.pop(var, None)

sys.path.insert(0, '/mnt/nvme_data/mygrapgrag/PathRAG')

from PathRAG.multimodal_pathrag import AdvancedMultiModalPathRAG
from PathRAG.base import MultiModalQueryParam
from PathRAG.custom_llm import gemini_pro_complete, qwen3_embedding
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def load_medical_dataset(json_path, max_samples=10):
    """加载医学数据集"""
    print(f"\n📂 加载数据集: {json_path}")
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"  总数据量: {len(data)} 条")
    print(f"  测试样本: {max_samples} 条\n")
    
    # 验证图像是否存在
    valid_samples = []
    for i, sample in enumerate(data[:max_samples]):
        img_path = sample['image_path']
        if os.path.exists(img_path):
            valid_samples.append(sample)
            print(f"  ✓ [{i+1}] {sample['title'][:50]}...")
        else:
            print(f"  ✗ [{i+1}] 图像不存在: {img_path}")
    
    print(f"\n✓ 有效样本: {len(valid_samples)} 条")
    return valid_samples

async def test_medical_multimodal():
    print("="*70)
    print("医学影像多模态PathRAG测试")
    print("Gemini 2.5 Pro (Vision) + Qwen3-8B (4096维)")
    print("="*70)
    
    # 1. 加载数据集
    dataset = await load_medical_dataset(
        "/mnt/nvme_data/data1/GENERAL_cleaned.json",
        max_samples=50
    )
    
    if len(dataset) == 0:
        print("❌ 没有有效数据！")
        return
    
    # 2. 初始化多模态系统
    WORKING_DIR = "/mnt/nvme_data/medical_mm_workspace"
    if os.path.exists(WORKING_DIR):
        import shutil
        shutil.rmtree(WORKING_DIR)
    os.makedirs(WORKING_DIR)
    
    print("\n" + "="*70)
    print("【步骤1】初始化多模态PathRAG系统...")
    print("="*70)
    
    mm_rag = AdvancedMultiModalPathRAG(
        working_dir=WORKING_DIR,
        llm_model_func=gemini_pro_complete,
        embedding_func=qwen3_embedding,
        use_clip=True,
        chunk_token_size=600,
        log_level="INFO"
    )
    print("✓ 系统初始化完成\n")
    
    # 3. 准备文本和图像数据
    print("="*70)
    print("【步骤2】准备数据...")
    print("="*70)
    
    # 提取文本描述
    texts = []
    for sample in dataset:
        text = f"""
标题: {sample['title']}
类别: {sample['category']} - {sample['subcategory']}
疾病: {sample['disease']}
描述: {sample['description']}
"""
        texts.append(text.strip())
    
    # 提取图像路径
    images = [sample['image_path'] for sample in dataset]
    
    print(f"  文本数量: {len(texts)}")
    print(f"  图像数量: {len(images)}")
    
    # 4. 插入数据
    print("\n" + "="*70)
    print("【步骤3】构建多模态知识图谱...")
    print("="*70)
    print("  ⏳ 这可能需要5-10分钟（调用Vision API）...\n")
    
    try:
        await mm_rag.insert_multimodal_enhanced(
            texts=texts,
            images=images,
            extract_visual_details=True
        )
        print("\n✓ 知识图谱构建完成！")
    except Exception as e:
        print(f"\n❌ 构建失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 5. 测试查询
    print("\n" + "="*70)
    print("【步骤4】测试多模态查询...")
    print("="*70)
    
    test_queries = [
        {
            "text": "What causes atherosclerosis and how does it develop?",
            "image": None,
            "description": "纯文本查询 - 病理机制"
        },
        {
            "text": "Show me images of coronary artery thrombosis",
            "image": None,
            "description": "文本查询图像内容"
        },
        {
            "text": "Describe the plaque and thrombus formation",
            "image": images[1] if len(images) > 1 else None,
            "description": "图文结合查询 - 斑块血栓"
        },
        {
            "text": None,
            "image": images[0],
            "description": "纯图像查询 - 理解图像内容"
        },
        {
            "text": "Compare atherosclerosis and arteriolosclerosis",
            "image": None,
            "description": "对比查询"
        }
    ]
    
    for i, query_data in enumerate(test_queries, 1):
        print(f"\n{'='*60}")
        print(f"查询 {i}: {query_data['description']}")
        print(f"{'='*60}")
        
        if query_data['text']:
            print(f"📝 文本: {query_data['text']}")
        if query_data['image']:
            print(f"🖼️ 图像: {os.path.basename(query_data['image'])}")
        
        try:
            response = await mm_rag.query_multimodal_advanced(
                text_query=query_data['text'],
                image_query=query_data['image'],
                use_clip_retrieval=True,
                param=MultiModalQueryParam(
                    mode="hybrid",
                    top_k=20,
                    modality_weight={
                        "text": 0.4,
                        "visual": 0.4,
                        "cross_modal": 0.2
                    }
                )
            )
            
            print(f"\n💬 回答:")
            # 显示答案（限制长度）
            if len(response) > 400:
                print(response[:400] + "...")
            else:
                print(response)
                
        except Exception as e:
            print(f"❌ 查询失败: {e}")
            import traceback
            traceback.print_exc()
    
    # 6. 系统统计
    print("\n" + "="*70)
    print("【步骤5】系统统计")
    print("="*70)
    
    try:
        graph = mm_rag.chunk_entity_relation_graph._graph
        print(f"\n📊 知识图谱规模:")
        print(f"  - 总节点数: {graph.number_of_nodes()}")
        print(f"  - 总边数: {graph.number_of_edges()}")
        
        # 统计节点类型
        visual_nodes = 0
        text_nodes = 0
        for node, data in graph.nodes(data=True):
            if node.startswith('VISUAL_'):
                visual_nodes += 1
            else:
                text_nodes += 1
        
        print(f"\n📈 节点类型分布:")
        print(f"  - 文本实体: {text_nodes} 个")
        print(f"  - 视觉实体: {visual_nodes} 个")
        print(f"  - 总关系数: {graph.number_of_edges()} 条")
        
    except Exception as e:
        print(f"⚠️ 无法获取统计: {e}")
    
    print("\n" + "="*70)
    print("🎉 医学影像多模态测试完成！")
    print("="*70)
    print("\n✅ 测试总结:")
    print(f"  - 数据集: GENERAL (动脉硬化/血栓)")
    print(f"  - 样本数: {len(dataset)}")
    print(f"  - LLM: Gemini 2.5 Pro (Vision)")
    print(f"  - Embedding: Qwen3-8B (4096维)")
    print(f"  - CLIP: ViT-B/32 (512维)")
    print(f"  - 跨模态检索: 已启用")

if __name__ == "__main__":
    asyncio.run(test_medical_multimodal())
