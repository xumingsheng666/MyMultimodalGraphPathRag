import base64
import asyncio
import json
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import aiohttp
from PIL import Image
import io
import os
from .clip_processor import CLIPProcessor
import torch

logger = logging.getLogger("PathRAG")

@dataclass
class ImageEntity:
    """图像实体数据结构"""
    entity_name: str
    entity_type: str
    description: str
    bbox: Optional[List[float]] = None  # [x, y, width, height]
    confidence: float = 1.0
    source_image: str = ""
    modality: str = "visual"

class MultiModalProcessor:
    """多模态处理器"""
    
    def __init__(self, vision_model_func, text_model_func, embedding_func):
        self.vision_model = vision_model_func
        self.text_model = text_model_func
        self.embedding_func = embedding_func
        
    async def process_image(self, image_path: str) -> Dict:
        """处理单张图像，提取实体和关系（改进版）"""
        
        try:
            with open(image_path, 'rb') as f:
                image_bytes = f.read()
                image_base64 = base64.b64encode(image_bytes).decode('utf-8')
        except Exception as e:
            logger.error(f"Failed to read image {image_path}: {e}")
            return self._get_default_image_result(image_path)
        
        # 修改提示，明确要求返回关系！
        entity_prompt = """
        Analyze this Buddhist/Dunhuang mural image and identify entities AND their relationships.
        
        Return a COMPACT JSON:
        {
            "entities": [
                {
                    "entity_name": "name",
                    "entity_type": "PERSON/DEITY/OBJECT/ARCHITECTURE",
                    "description": "brief description",
                    "position": "left/center/right/top/bottom"
                }
            ],
            "relationships": [
                {
                    "source": "entity1_name",
                    "target": "entity2_name",
                    "relation": "relationship_type"
                }
            ],
            "scene_context": "brief overall scene description"
        }
        
        IMPORTANT RULES:
        1. Extract TOP 5-8 most important entities
        2. For EVERY pair of spatially or semantically related entities, create a relationship
        3. Common relations: "flanked_by", "worships", "holds", "wears", "next_to", "above", "below", "surrounded_by", "attends_to"
        4. For Buddhist murals use: "emanates_from", "protects", "blessed_by", "offering_to"
        5. ALWAYS include spatial relationships between adjacent entities
        6. Return ONLY valid JSON, keep descriptions concise
        """
        
        # 多次尝试机制
        max_retries = 3
        for attempt in range(max_retries):
            try:
                vision_response = await self.vision_model(image_base64, entity_prompt)
                
                # 清理响应
                if isinstance(vision_response, str):
                    vision_response = vision_response.replace("```json", "").replace("```", "").strip()
                    
                    # 尝试修复不完整的JSON
                    if vision_response.count('{') > vision_response.count('}'):
                        missing = vision_response.count('{') - vision_response.count('}')
                        vision_response += '}' * missing
                    
                    if vision_response.count('[') > vision_response.count(']'):
                        missing = vision_response.count('[') - vision_response.count(']')
                        vision_response += ']' * missing
                
                # 尝试解析
                image_data = json.loads(vision_response)
                
                # 确保有relationships字段
                if "relationships" not in image_data:
                    image_data["relationships"] = []
                
                # 如果没有关系但有实体，自动生成空间关系
                if len(image_data.get("relationships", [])) == 0 and len(image_data.get("entities", [])) > 1:
                    image_data["relationships"] = self._generate_spatial_relationships(image_data["entities"])
                
                break  # 成功则跳出循环
                
            except json.JSONDecodeError as e:
                logger.warning(f"Attempt {attempt+1} failed: {e}")
                if attempt == max_retries - 1:
                    logger.info("Falling back to CLIP-only processing")
                    return await self._process_image_with_clip_only(image_path)
            except Exception as e:
                logger.error(f"Vision API error: {e}")
                if attempt == max_retries - 1:
                    return await self._process_image_with_clip_only(image_path)
        
        # 后续处理
        return await self._finalize_image_data(image_data, image_path)
    
    def _generate_spatial_relationships(self, entities: List[Dict]) -> List[Dict]:
        """基于实体位置自动生成空间关系"""
        relationships = []
        
        for i, entity1 in enumerate(entities):
            for j, entity2 in enumerate(entities[i+1:], i+1):
                # 基于位置描述生成关系
                pos1 = entity1.get("position", "").lower()
                pos2 = entity2.get("position", "").lower()
                
                if pos1 and pos2:
                    if "center" in pos1 and "left" in pos2:
                        relationships.append({
                            "source": entity1["entity_name"],
                            "target": entity2["entity_name"],
                            "relation": "flanked_by"
                        })
                    elif "center" in pos1 and "right" in pos2:
                        relationships.append({
                            "source": entity1["entity_name"],
                            "target": entity2["entity_name"],
                            "relation": "flanked_by"
                        })
                    elif pos1 == pos2:
                        relationships.append({
                            "source": entity1["entity_name"],
                            "target": entity2["entity_name"],
                            "relation": "next_to"
                        })
                    else:
                        # 默认关系
                        relationships.append({
                            "source": entity1["entity_name"],
                            "target": entity2["entity_name"],
                            "relation": "related_to"
                        })
        
        return relationships
    
    async def _process_image_with_clip_only(self, image_path: str) -> Dict:
        """仅使用CLIP处理图像（备用方案）"""
        if not hasattr(self, 'clip_processor'):
            return self._get_default_image_result(image_path)
        
        try:
            # 使用CLIP提取特征
            clip_feature = self.clip_processor.encode_image(image_path)
            
            # 生成基础实体
            entities = [
                {
                    "entity_name": f"Visual_Component_{i}",
                    "entity_type": "OBJECT",
                    "description": f"Component {i} in image",
                    "position": ["left", "center", "right"][i % 3]
                }
                for i in range(3)
            ]
            
            # 生成基础关系
            relationships = [
                {
                    "source": entities[0]["entity_name"],
                    "target": entities[1]["entity_name"],
                    "relation": "next_to"
                },
                {
                    "source": entities[1]["entity_name"],
                    "target": entities[2]["entity_name"],
                    "relation": "next_to"
                }
            ]
            
            return {
                "entities": entities,
                "relationships": relationships,
                "scene_context": "Image processed with CLIP",
                "embedding": clip_feature,
                "source_path": image_path,
                "description_text": f"CLIP-processed image from {os.path.basename(image_path)}"
            }
        except Exception as e:
            logger.error(f"CLIP processing failed: {e}")
            return self._get_default_image_result(image_path)
    
    def _get_default_image_result(self, image_path: str) -> Dict:
        """获取默认的图像处理结果"""
        return {
            "entities": [],
            "scene_context": "Failed to process image",
            "relationships": [],
            "embedding": np.zeros(1024),
            "source_path": image_path,
            "description_text": "Image processing failed"
        }
    
    async def _finalize_image_data(self, image_data: Dict, image_path: str) -> Dict:
        """完成图像数据处理"""
        # 验证并清理数据结构
        if not isinstance(image_data, dict):
            image_data = {"entities": [], "relationships": [], "scene_context": str(image_data)}
        
        if "entities" not in image_data:
            image_data["entities"] = []
        
        if "relationships" not in image_data:
            image_data["relationships"] = []
        
        # 清理实体数据
        cleaned_entities = []
        for entity in image_data.get("entities", []):
            if isinstance(entity, dict):
                cleaned_entity = {
                    "entity_name": entity.get("entity_name", "Unknown"),
                    "entity_type": entity.get("entity_type", "OBJECT"),
                    "description": entity.get("description", ""),
                    "position": entity.get("position", "")
                }
                cleaned_entities.append(cleaned_entity)
        
        image_data["entities"] = cleaned_entities
        
        # 清理关系数据（直接使用返回的关系）
        cleaned_relationships = []
        for rel in image_data.get("relationships", []):
            if isinstance(rel, dict) and "source" in rel and "target" in rel:
                cleaned_relationships.append({
                    "source": rel["source"],
                    "target": rel["target"],
                    "relation": rel.get("relation", "related_to")
                })
        
        image_data["relationships"] = cleaned_relationships
        
        if "scene_context" not in image_data:
            image_data["scene_context"] = "Image analyzed"
        
        # 生成描述文本
        description_text = self._generate_description(image_data)
        
        # 生成embedding
        try:
            embedding = self.embedding_func([description_text])
            
            if asyncio.iscoroutine(embedding):
                embedding = await embedding
            
            if hasattr(embedding, '__len__') and len(embedding) > 0:
                embedding_vector = embedding[0] if isinstance(embedding[0], np.ndarray) else np.array(embedding[0])
            else:
                embedding_vector = np.zeros(1024)
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            embedding_vector = np.zeros(1024)
        
        return {
            "entities": image_data.get("entities", []),
            "scene_context": image_data.get("scene_context", ""),
            "relationships": image_data.get("relationships", []),  # 直接返回关系
            "embedding": embedding_vector,
            "source_path": image_path,
            "description_text": description_text
        }
    
    def _generate_description(self, image_data: Dict) -> str:
        """生成图像的文本描述用于embedding（限制长度）"""
        desc_parts = []
        
        # 场景描述
        if "scene_context" in image_data:
            scene = image_data["scene_context"][:200]
            desc_parts.append(scene)
        
        # 实体描述
        entities = image_data.get("entities", [])
        for entity in entities[:5]:
            entity_name = entity.get('entity_name', 'Unknown')[:30]
            entity_type = entity.get('entity_type', '')[:20]
            desc_parts.append(f"{entity_name} ({entity_type})")
        
        # 关系描述
        relationships = image_data.get("relationships", [])
        for rel in relationships[:3]:  # 添加前3个关系
            source = rel.get("source", "")[:20]
            target = rel.get("target", "")[:20]
            relation = rel.get("relation", "")[:20]
            if source and target:
                desc_parts.append(f"{source} {relation} {target}")
        
        # 合并并限制长度
        full_desc = " ".join(desc_parts)
        if len(full_desc) > 1500:
            full_desc = full_desc[:1497] + "..."
        
        return full_desc
    
    def _extract_relationships(self, image_data: Dict) -> List[Dict]:
        """提取关系（现在直接从relationships字段获取）"""
        # 直接返回已经清理过的关系
        return image_data.get("relationships", [])
    
    async def create_cross_modal_links(self, 
                                      visual_entities: List[Dict], 
                                      text_entities: List[Dict],
                                      threshold: float = 0.7) -> List[Dict]:
        """创建视觉和文本实体之间的跨模态链接"""
        
        cross_modal_links = []
        
        for v_entity in visual_entities:
            v_name = v_entity["entity_name"].lower()
            v_desc = v_entity.get("description", "").lower()
            
            for t_entity in text_entities:
                t_name = t_entity["entity_name"].lower()
                t_desc = t_entity.get("description", "").lower()
                
                # 简单的字符串匹配相似度
                similarity = self._compute_text_similarity(
                    f"{v_name} {v_desc}",
                    f"{t_name} {t_desc}"
                )
                
                if similarity > threshold:
                    cross_modal_links.append({
                        "source": f"VISUAL_{v_entity['entity_name']}",
                        "target": t_entity["entity_name"],
                        "weight": similarity,
                        "relation": "cross_modal_match",
                        "modality": "cross_modal"
                    })
        
        return cross_modal_links
    
    def _compute_text_similarity(self, text1: str, text2: str) -> float:
        """计算文本相似度（简化版）"""
        # 简单的Jaccard相似度
        words1 = set(text1.split())
        words2 = set(text2.split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union) if union else 0.0


class EnhancedMultiModalProcessor(MultiModalProcessor):
    """增强版多模态处理器，集成CLIP"""
    
    def __init__(self, vision_model_func, text_model_func, embedding_func, use_clip=True):
        super().__init__(vision_model_func, text_model_func, embedding_func)
        
        self.use_clip = use_clip
        if use_clip:
            self.clip_processor = CLIPProcessor(
                model_name="ViT-B/32",
                device="cuda" if torch.cuda.is_available() else "cpu"
            )
            logger.info("CLIP processor initialized")
    
    async def process_image_enhanced(self, image_path: str) -> Dict:
        """增强版图像处理，包含CLIP特征和区域分析"""
        
        # 1. 原有的Vision API处理（现在会返回关系）
        base_result = await self.process_image(image_path)
        
        if not self.use_clip:
            return base_result
        
        # 2. CLIP全局特征
        try:
            clip_global_feature = self.clip_processor.encode_image(image_path)
            
            # 3. CLIP区域特征（用于细粒度理解）
            region_features = self.clip_processor.extract_image_regions(image_path)
            
            # 4. 为每个视觉实体生成CLIP特征
            entity_features = {}
            for entity in base_result["entities"]:
                # 使用实体描述生成文本特征
                entity_text = f"{entity['entity_name']}: {entity['description']}"
                text_feature = self.clip_processor.encode_text(entity_text)
                entity_features[entity['entity_name']] = text_feature.squeeze()
            
            # 增强结果
            base_result["clip_global_feature"] = clip_global_feature
            base_result["clip_region_features"] = region_features
            base_result["entity_clip_features"] = entity_features
            
        except Exception as e:
            logger.error(f"CLIP processing failed: {e}")
        
        return base_result
    
    async def compute_cross_modal_similarity_clip(self, 
                                                 image_features: np.ndarray, 
                                                 text: str) -> float:
        """使用CLIP计算跨模态相似度"""
        if not self.use_clip:
            return 0.0
        
        text_features = self.clip_processor.encode_text(text)
        return self.clip_processor.compute_similarity(image_features, text_features.squeeze())
    
    async def create_cross_modal_links_enhanced(self, 
                                               visual_data: Dict,
                                               text_entities: List[Dict],
                                               threshold: float = 0.3) -> List[Dict]:
        """增强版跨模态链接，使用CLIP相似度"""
        
        if not self.use_clip or "clip_global_feature" not in visual_data:
            # 降级到原方法
            return await self.create_cross_modal_links(
                visual_data["entities"], text_entities, threshold
            )
        
        cross_modal_links = []
        
        # 获取图像的CLIP特征
        image_clip_feature = visual_data["clip_global_feature"]
        entity_clip_features = visual_data.get("entity_clip_features", {})
        
        for t_entity in text_entities:
            # 计算文本实体与图像的CLIP相似度
            text_desc = f"{t_entity['entity_name']}: {t_entity.get('description', '')}"
            
            similarity = await self.compute_cross_modal_similarity_clip(
                image_clip_feature, text_desc
            )
            
            if similarity > threshold:
                # 找到最相关的视觉实体
                best_visual_entity = None
                best_score = 0
                
                for v_entity_name, v_clip_feature in entity_clip_features.items():
                    # 计算文本实体与视觉实体的相似度
                    entity_similarity = self.clip_processor.compute_similarity(
                        v_clip_feature,
                        self.clip_processor.encode_text(text_desc).squeeze()
                    )
                    
                    if entity_similarity > best_score:
                        best_score = entity_similarity
                        best_visual_entity = v_entity_name
                
                if best_visual_entity:
                    cross_modal_links.append({
                        "source": f"VISUAL_{best_visual_entity}",
                        "target": t_entity["entity_name"],
                        "weight": float(best_score),
                        "relation": "clip_similarity",
                        "modality": "cross_modal",
                        "similarity_type": "CLIP"
                    })
        
        return cross_modal_links