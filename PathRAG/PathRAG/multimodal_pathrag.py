import os
import asyncio
import numpy as np
from typing import Dict, List, Optional, Union, Tuple
from tqdm.asyncio import tqdm as tqdm_async
import logging

from .PathRAG import PathRAG
from .base import QueryParam, MultiModalQueryParam
from .multimodal_processor import MultiModalProcessor, ImageEntity
from .clip_processor import CLIPProcessor
from .multimodal_processor import EnhancedMultiModalProcessor
from .utils import compute_mdhash_id

logger = logging.getLogger("PathRAG")

class MultiModalPathRAG(PathRAG):
    """多模态PathRAG扩展"""
    
    def __init__(self, *args, vision_model_func=None, **kwargs):
        super().__init__(*args, **kwargs)
        
        # 初始化多模态处理器
        self.mm_processor = MultiModalProcessor(
            vision_model_func=vision_model_func or self._create_vision_model(),
            text_model_func=self.llm_model_func,
            embedding_func=self.embedding_func
        )
        
        # 存储图像元数据
        self.image_metadata = {}
        
    def _create_vision_model(self):
        """创建默认的视觉模型（使用Gemini Vision）"""
        async def gemini_vision(image_base64: str, prompt: str) -> str:
            import aiohttp
            import json
            
            # 确保有API密钥
            api_key = os.getenv('OPENROUTER_API_KEY', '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')
            
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "http://localhost:8000",
                "X-Title": "PathRAG Vision"
            }
            
            # 简化prompt，确保返回JSON
            simple_prompt = f"{prompt}\n\nIMPORTANT: Return ONLY valid JSON, no other text."
            
            data = {
                "model": "google/gemini-2.5-flash",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": simple_prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_base64}"
                            }
                        }
                    ]
                }],
                "max_tokens": 2048,
                "temperature": 0.3
            }
            
            try:
                logger.info("Calling Vision API...")
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        headers=headers,
                        json=data,
                        timeout=60
                    ) as response:
                        response_text = await response.text()
                        
                        if response.status == 200:
                            try:
                                result = json.loads(response_text)
                                if "choices" in result and len(result["choices"]) > 0:
                                    content = result["choices"][0]["message"]["content"]
                                    logger.info(f"Vision API returned: {content[:100]}...")
                                    return content
                                else:
                                    logger.error(f"No choices in response: {result}")
                                    return '{"entities": [], "scene_context": "No response from API"}'
                            except json.JSONDecodeError as e:
                                logger.error(f"Failed to parse API response: {e}")
                                return '{"entities": [], "scene_context": "Failed to parse API response"}'
                        else:
                            logger.error(f"API error status {response.status}: {response_text[:200]}")
                            return '{"entities": [], "scene_context": "API error"}'
                            
            except aiohttp.ClientTimeout:
                logger.error("Vision API timeout")
                return '{"entities": [], "scene_context": "API timeout"}'
            except Exception as e:
                logger.error(f"Vision API exception: {e}")
                return f'{{"entities": [], "scene_context": "Error: {str(e)}"}}'
        
        return gemini_vision
    
    async def insert_multimodal(self, 
                               texts: Optional[List[str]] = None,
                               images: Optional[List[str]] = None) -> None:
        """插入多模态数据"""
        
        all_visual_entities = []
        all_visual_relations = []
        text_entities = []
        
        # 1. 处理文本（如果有）
        if texts:
            logger.info(f"Processing {len(texts)} text documents...")
            for text in texts:
                await self.ainsert(text)
            
        # 2. 处理图像
        if images:
            logger.info(f"Processing {len(images)} images...")
            
            for img_path in tqdm_async(images, desc="Processing images"):
                if not os.path.exists(img_path):
                    logger.warning(f"Image not found: {img_path}")
                    continue
                
                # 提取图像实体和关系
                image_data = await self.mm_processor.process_image(img_path)
                
                # 生成图像文档ID
                img_doc_id = compute_mdhash_id(img_path, prefix="img-doc-")
                
                # 存储图像元数据
                self.image_metadata[img_doc_id] = {
                    "path": img_path,
                    "scene_context": image_data["scene_context"],
                    "description": image_data["description_text"]
                }
                
                # 处理视觉实体
                for entity in image_data["entities"]:
                    visual_entity = {
                        "entity_name": f"VISUAL_{entity['entity_name']}",
                        "entity_type": entity["entity_type"],
                        "description": entity["description"],
                        "modality": "visual",
                        "source_id": img_doc_id,
                        "position": entity.get("position", "")
                    }
                    all_visual_entities.append(visual_entity)
                    logger.debug(f"Added visual entity: {visual_entity['entity_name']}")
                
                # 处理视觉关系
                for rel in image_data["relationships"]:
                    visual_relation = {
                        "src_id": f"VISUAL_{rel['source']}",
                        "tgt_id": f"VISUAL_{rel['target']}",
                        "weight": 1.0,
                        "description": rel["relation"],
                        "keywords": f"visual_{rel['relation']}",
                        "source_id": img_doc_id,
                        "modality": "visual"
                    }
                    all_visual_relations.append(visual_relation)
                
                # 将图像描述作为文本块存储（用于检索）
                chunk_data = {
                    compute_mdhash_id(image_data["description_text"], prefix="img-chunk-"): {
                        "content": image_data["description_text"],
                        "full_doc_id": img_doc_id,
                        "chunk_order_index": 0,
                        "modality": "visual"
                    }
                }
                await self.chunks_vdb.upsert(chunk_data)
        
        # 3. 插入视觉实体（只调用一次！）
        if all_visual_entities:
            logger.info(f"Inserting {len(all_visual_entities)} visual entities to knowledge graph...")
            await self._insert_visual_entities(all_visual_entities)
        
        # 4. 插入视觉关系
        if all_visual_relations:
            logger.info(f"Inserting {len(all_visual_relations)} visual relations...")
            await self._insert_visual_relations(all_visual_relations)
        
        # 5. 创建跨模态链接（如果同时有文本和图像）
        if texts and images and text_entities and all_visual_entities:
            cross_links = await self.mm_processor.create_cross_modal_links(
                all_visual_entities, 
                text_entities
            )
            
            if cross_links:
                await self._insert_cross_modal_links(cross_links)
        
        # 6. 保存所有更改
        await self._insert_done()
        logger.info("Multimodal insertion completed")
        
    async def _insert_visual_entities(self, entities: List[Dict]):
        """插入视觉实体到知识图谱"""
        inserted_count = 0
        for entity in entities:
            node_name = entity["entity_name"]
            node_data = {
                "entity_type": entity["entity_type"],
                "description": entity["description"],
                "source_id": entity["source_id"],
                "modality": entity["modality"],  # 确保设置modality
                "position": entity.get("position", "")
            }
            
            await self.chunk_entity_relation_graph.upsert_node(node_name, node_data=node_data)
            inserted_count += 1
        
        logger.info(f"Successfully inserted {inserted_count} visual entities to graph")
        
        # 更新向量数据库
        if self.entities_vdb:
            data_for_vdb = {
                compute_mdhash_id(e["entity_name"], prefix="vent-"): {
                    "content": e["entity_name"] + " " + e["description"],
                    "entity_name": e["entity_name"],
                    "modality": "visual"
                }
                for e in entities
            }
            await self.entities_vdb.upsert(data_for_vdb)
            logger.info(f"Updated vector DB with {len(data_for_vdb)} visual entities")
    
    async def _insert_visual_relations(self, relations: List[Dict]):
        """插入视觉关系到知识图谱"""
        inserted_count = 0
        for rel in relations:
            # 确保节点存在
            for node_id in [rel["src_id"], rel["tgt_id"]]:
                if not await self.chunk_entity_relation_graph.has_node(node_id):
                    await self.chunk_entity_relation_graph.upsert_node(
                        node_id,
                        node_data={
                            "entity_type": "UNKNOWN",
                            "description": "Visual entity",
                            "source_id": rel["source_id"],
                            "modality": "visual"
                        }
                    )
            
            # 插入边
            await self.chunk_entity_relation_graph.upsert_edge(
                rel["src_id"],
                rel["tgt_id"],
                edge_data={
                    "weight": rel["weight"],
                    "description": rel["description"],
                    "keywords": rel["keywords"],
                    "source_id": rel["source_id"],
                    "modality": rel["modality"]
                }
            )
            inserted_count += 1
        
        logger.info(f"Successfully inserted {inserted_count} visual relations to graph")
    
    async def _insert_cross_modal_links(self, links: List[Dict]):
        """插入跨模态链接"""
        for link in links:
            await self.chunk_entity_relation_graph.upsert_edge(
                link["source"],
                link["target"],
                edge_data={
                    "weight": link["weight"],
                    "description": "cross_modal_match",
                    "keywords": "cross_modal",
                    "source_id": "cross_modal",
                    "modality": "cross_modal"
                }
            )
    
    async def query_multimodal(self, 
                              text_query: Optional[str] = None,
                              image_query: Optional[str] = None,
                              param: Optional[MultiModalQueryParam] = None) -> str:
        """多模态查询"""
        
        if param is None:
            param = MultiModalQueryParam(mode="hybrid")
        
        contexts = []
        
        # 1. 文本查询
        if text_query:
            text_response = await self.aquery(text_query, param)
            contexts.append(("text", text_response, param.modality_weight["text"]))
        
        # 2. 图像查询
        if image_query and os.path.exists(image_query):
            # 理解查询图像
            image_data = await self.mm_processor.process_image(image_query)
            
            # 基于图像内容构建查询
            image_text_query = image_data["description_text"]
            
            # 执行查询
            visual_response = await self.aquery(image_text_query, param)
            contexts.append(("visual", visual_response, param.modality_weight["visual"]))
        
        # 3. 融合多模态结果
        if len(contexts) > 1:
            final_response = await self._fuse_multimodal_results(contexts)
        elif contexts:
            final_response = contexts[0][1]
        else:
            final_response = "No results found for the query."
        
        return final_response
    
    async def _fuse_multimodal_results(self, contexts: List[Tuple]) -> str:
        """融合多模态查询结果"""
        
        # 构建融合提示
        fusion_prompt = "Combine the following multi-modal search results into a comprehensive answer:\n\n"
        
        for modality, response, weight in contexts:
            fusion_prompt += f"[{modality.upper()} - Weight: {weight}]\n{response[:500]}...\n\n"
        
        fusion_prompt += "Provide a unified, coherent answer that integrates information from all modalities."
        
        # 使用LLM融合
        final_response = await self.llm_model_func(fusion_prompt)
        
        return final_response


class AdvancedMultiModalPathRAG(MultiModalPathRAG):
    """高级多模态PathRAG，集成CLIP和增强功能"""
    
    def __init__(self, *args, use_clip=True, **kwargs):
        # 先初始化父类
        super().__init__(*args, **kwargs)
        
        self.use_clip = use_clip
        
        # 升级到增强版处理器
        self.mm_processor = EnhancedMultiModalProcessor(
            vision_model_func=self._create_vision_model(),
            text_model_func=self.llm_model_func,
            embedding_func=self.embedding_func,
            use_clip=use_clip
        )
        
        # CLIP向量存储（在父类初始化完成后创建）
        if use_clip:
            # 导入需要的类
            from nano_vectordb import NanoVectorDB
            import os
            
            # 创建CLIP向量存储文件路径
            clip_vdb_file = os.path.join(self.working_dir, "vdb_clip_embeddings.json")
            
            # 创建CLIP向量数据库 - 使用512维（CLIP ViT-B/32的维度）
            self.clip_vdb = NanoVectorDB(
                embedding_dim=512,  # CLIP ViT-B/32 是512维
                storage_file=clip_vdb_file,
                metric="cosine"
            )
            
            logger.info(f"CLIP vector database initialized with dim=512 at {clip_vdb_file}")
    
    async def insert_multimodal_enhanced(self, 
                                        texts: Optional[List[str]] = None,
                                        images: Optional[List[str]] = None,
                                        extract_visual_details: bool = True,
                                        use_fallback: bool = True) -> None:
        """增强版多模态插入，添加失败恢复"""
        
        # 收集所有实体用于后续对齐
        all_text_entities = []
        all_visual_entities = []
        all_visual_relations = []  # 添加这行！用于收集视觉关系
        clip_embeddings = []
        
        # 1. 处理文本
        if texts:
            logger.info(f"Processing {len(texts)} texts with enhanced features...")
            for text in texts:
                # 原有的文本处理
                await self.ainsert(text)
                
                # 提取文本实体并生成CLIP特征
                if hasattr(self.mm_processor, 'clip_processor'):
                    text_clip_feature = self.mm_processor.clip_processor.encode_text(text)
                    clip_embeddings.append({
                        "id": compute_mdhash_id(text, prefix="clip-text-"),
                        "embedding": text_clip_feature.squeeze(),
                        "modality": "text",
                        "content": text[:200]
                    })
        
        # 2. 处理图像（增强版）
        if images:
            logger.info(f"Processing {len(images)} images with enhanced error handling...")
            
            successful_images = 0
            failed_images = 0
            
            for img_path in images:
                try:
                    # 使用增强版处理
                    image_data = await self.mm_processor.process_image_enhanced(img_path)
                    
                    # 检查处理结果
                    if image_data.get("error", False):
                        failed_images += 1
                        if use_fallback:
                            # 使用CLIP作为备用
                            logger.info(f"Using CLIP fallback for {img_path}")
                            image_data = await self._process_with_clip_fallback(img_path)
                    
                    # 存储CLIP特征
                    if "clip_global_feature" in image_data:
                        clip_embeddings.append({
                            "id": compute_mdhash_id(img_path, prefix="clip-img-"),
                            "embedding": image_data["clip_global_feature"],
                            "modality": "visual",
                            "content": image_data["scene_context"]
                        })
                        
                        # 存储区域特征（用于细粒度检索）
                        for i, region_feature in enumerate(image_data.get("clip_region_features", [])):
                            clip_embeddings.append({
                                "id": compute_mdhash_id(f"{img_path}_region_{i}", prefix="clip-region-"),
                                "embedding": region_feature,
                                "modality": "visual_region",
                                "content": f"Region {i} of {os.path.basename(img_path)}"
                            })
                    
                    # 处理视觉实体
                    for entity in image_data.get("entities", []):
                        visual_entity = {
                            "entity_name": entity.get("entity_name", "Unknown"),
                            "entity_type": entity.get("entity_type", "OBJECT"),
                            "description": entity.get("description", ""),
                            "modality": "visual",
                            "source_id": f"img_{img_path}"
                        }
                        all_visual_entities.append(visual_entity)
                    
                    # 重要！处理视觉关系
                    relationships = image_data.get("relationships", [])
                    logger.info(f"Image {img_path} returned {len(relationships)} relationships from Vision API")
                    for rel in relationships:
                        visual_relation = {
                            "src_id": f"VISUAL_{rel.get('source', 'Unknown')}",
                            "tgt_id": f"VISUAL_{rel.get('target', 'Unknown')}",
                            "weight": 1.0,
                            "description": rel.get("relation", "related_to"),
                            "keywords": f"visual_{rel.get('relation', 'relation')}",
                            "source_id": f"img_{img_path}",
                            "modality": "visual"
                        }
                        all_visual_relations.append(visual_relation)
                        logger.debug(f"Added visual relation: {visual_relation['src_id']} -> {visual_relation['tgt_id']}")
                    
                    logger.info(f"Total visual relations collected so far: {len(all_visual_relations)}")
                    successful_images += 1
                    
                except Exception as e:
                    logger.error(f"Failed to process image {img_path}: {e}")
                    failed_images += 1
                    
                    if use_fallback:
                        # 创建最小实体以保持系统运行
                        minimal_entity = {
                            "entity_name": f"Image_{os.path.basename(img_path)}",
                            "entity_type": "IMAGE",
                            "description": "Fallback entity",
                            "modality": "visual",
                            "source_id": f"img_{img_path}"
                        }
                        all_visual_entities.append(minimal_entity)
            
            logger.info(f"Image processing complete: {successful_images} successful, {failed_images} failed")
        
        # 3. 跨模态对齐（使用CLIP）
        if texts and images and hasattr(self.mm_processor, 'clip_processor'):
            logger.info("Performing cross-modal alignment with CLIP...")
            
            # 计算所有文本-图像对的相似度矩阵
            text_clip_embeds = [e for e in clip_embeddings if e["modality"] == "text"]
            image_clip_embeds = [e for e in clip_embeddings if e["modality"] == "visual"]
            
            if text_clip_embeds and image_clip_embeds:
                similarity_matrix = []
                for text_emb in text_clip_embeds:
                    row = []
                    for img_emb in image_clip_embeds:
                        sim = np.dot(text_emb["embedding"], img_emb["embedding"])
                        row.append(sim)
                    similarity_matrix.append(row)
                
                # 基于相似度创建强关联
                similarity_matrix = np.array(similarity_matrix)
                high_similarity_pairs = np.where(similarity_matrix > 0.5)
                
                for text_idx, img_idx in zip(high_similarity_pairs[0], high_similarity_pairs[1]):
                    logger.info(f"Found high similarity ({similarity_matrix[text_idx, img_idx]:.3f})")
        
        # 4. 存储CLIP嵌入到专用向量数据库
        if hasattr(self, 'clip_vdb') and clip_embeddings:
            clip_storage_list = []
            for emb_data in clip_embeddings:
                # 确保embedding是numpy数组
                embedding_array = emb_data["embedding"]
                if not isinstance(embedding_array, np.ndarray):
                    embedding_array = np.array(embedding_array)
                
                clip_storage_list.append({
                    "__id__": emb_data["id"],
                    "__vector__": embedding_array,
                    "content": emb_data["content"],
                    "modality": emb_data["modality"]
                })
            
            # 使用upsert存储
            self.clip_vdb.upsert(clip_storage_list)
            logger.info(f"Stored {len(clip_storage_list)} CLIP embeddings")
        
        # 5. 插入视觉实体到知识图谱
        if all_visual_entities:
            logger.info(f"Inserting {len(all_visual_entities)} visual entities to knowledge graph...")
            
            # 转换格式并调用父类方法
            formatted_entities = []
            for entity in all_visual_entities:
                formatted_entity = {
                    "entity_name": f"VISUAL_{entity['entity_name']}",
                    "entity_type": entity["entity_type"],
                    "description": entity["description"],
                    "modality": "visual",
                    "source_id": entity.get("source_id", "visual_source"),
                    "position": ""
                }
                formatted_entities.append(formatted_entity)
            
            # 使用父类的方法插入
            await self._insert_visual_entities(formatted_entities)
            logger.info("Visual entities inserted successfully")
        
        # 6. 插入视觉关系（这是关键的缺失部分！）
        if all_visual_relations:
            logger.info(f"Inserting {len(all_visual_relations)} visual relations to knowledge graph...")
            await self._insert_visual_relations(all_visual_relations)
            logger.info("Visual relations inserted successfully")
        
        # 7. 完成存储
        await self._insert_done()
        logger.info("Enhanced multimodal insertion completed")
    
    async def _process_with_clip_fallback(self, image_path: str) -> Dict:
        """CLIP备用处理"""
        if not hasattr(self.mm_processor, 'clip_processor'):
            return {"entities": [], "scene_context": "No CLIP available", "error": True}
        
        try:
            # 获取CLIP特征
            clip_feature = self.mm_processor.clip_processor.encode_image(image_path)
            
            # 获取图像的区域特征
            region_features = self.mm_processor.clip_processor.extract_image_regions(image_path)
            
            # 基于CLIP特征生成实体
            entities = []
            for i, region_feat in enumerate(region_features[:5]):  # 最多5个区域
                entities.append({
                    "entity_name": f"Region_{i}",
                    "entity_type": "VISUAL_REGION",
                    "description": f"Visual region {i} from CLIP analysis"
                })
            
            # 添加简单的关系
            relationships = []
            if len(entities) > 1:
                # 相邻区域之间的关系
                for i in range(len(entities) - 1):
                    relationships.append({
                        "source": entities[i]["entity_name"],
                        "target": entities[i+1]["entity_name"],
                        "relation": "adjacent_to"
                    })
            
            return {
                "entities": entities,
                "relationships": relationships,  # 添加关系
                "scene_context": "CLIP-based image analysis",
                "clip_global_feature": clip_feature,
                "clip_region_features": region_features,
                "error": False,
                "description_text": f"CLIP-analyzed image: {os.path.basename(image_path)}"
            }
            
        except Exception as e:
            logger.error(f"CLIP fallback failed: {e}")
            return {
                "entities": [], 
                "relationships": [],
                "scene_context": "All processing failed", 
                "error": True,
                "description_text": "Failed to process image"
            }
    
    async def query_multimodal_advanced(self,
                                       text_query: Optional[str] = None,
                                       image_query: Optional[str] = None,
                                       use_clip_retrieval: bool = True,
                                       param: Optional[MultiModalQueryParam] = None) -> str:
        """高级多模态查询，支持CLIP检索和融合"""
        
        if param is None:
            param = MultiModalQueryParam(mode="hybrid")
        
        results = []
        
        # 1. CLIP检索（如果启用）
        if use_clip_retrieval and hasattr(self, 'clip_vdb'):
            clip_results = []
            
            if text_query:
                # 使用CLIP编码查询文本
                query_embedding = self.mm_processor.clip_processor.encode_text(text_query)
                # 在CLIP向量库中检索
                # 这里需要实现CLIP向量检索逻辑
                
            if image_query:
                # 使用CLIP编码查询图像
                query_embedding = self.mm_processor.clip_processor.encode_image(image_query)
                # 在CLIP向量库中检索
            
            results.append(("clip", clip_results, 0.3))
        
        # 2. 原有的PathRAG检索
        if text_query:
            text_response = await self.aquery(text_query, param)
            results.append(("pathrag_text", text_response, 0.4))
        
        if image_query and os.path.exists(image_query):
            image_data = await self.mm_processor.process_image_enhanced(image_query)
            image_query_text = image_data["description_text"]
            visual_response = await self.aquery(image_query_text, param)
            results.append(("pathrag_visual", visual_response, 0.3))
        
        # 3. 高级融合策略
        final_response = await self._advanced_fusion(results)
        
        return final_response
    
    async def _advanced_fusion(self, results: List[Tuple]) -> str:
        """高级多模态融合策略"""
        
        # 构建融合提示
        fusion_prompt = """
        Combine the following multi-modal search results using weighted importance:
        
        """
        
        total_weight = sum(weight for _, _, weight in results)
        
        for source, content, weight in results:
            normalized_weight = weight / total_weight if total_weight > 0 else 0
            fusion_prompt += f"\n[{source.upper()} - Weight: {normalized_weight:.2f}]\n"
            
            if isinstance(content, str):
                fusion_prompt += f"{content[:500]}...\n"
            else:
                fusion_prompt += f"{str(content)[:500]}...\n"
        
        fusion_prompt += """
        
        Instructions:
        1. Prioritize information based on weights
        2. Identify common themes across modalities
        3. Resolve any conflicts by favoring higher-weighted sources
        4. Provide a comprehensive, coherent answer
        """
        
        final_response = await self.llm_model_func(fusion_prompt, max_tokens=1024)
        
        return final_response