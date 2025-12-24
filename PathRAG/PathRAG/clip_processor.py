import torch
import clip
import numpy as np
from PIL import Image
import logging
from typing import List, Dict, Union, Tuple
import asyncio
from functools import lru_cache

logger = logging.getLogger("PathRAG")

class CLIPProcessor:
    """CLIP模型处理器，用于真正的视觉-语言联合嵌入"""
    
    def __init__(self, model_name="ViT-B/32", device=None):
        """
        初始化CLIP模型
        model_name: CLIP模型类型 (ViT-B/32, ViT-L/14等)
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading CLIP model {model_name} on {self.device}")
        
        self.model, self.preprocess = clip.load(model_name, device=self.device)
        self.model.eval()
        
        # 获取嵌入维度
        self.embedding_dim = self.model.visual.output_dim
        logger.info(f"CLIP embedding dimension: {self.embedding_dim}")
    
    @torch.no_grad()
    def encode_image(self, image_path: str) -> np.ndarray:
        """编码单张图像"""
        image = Image.open(image_path).convert("RGB")
        image_input = self.preprocess(image).unsqueeze(0).to(self.device)
        image_features = self.model.encode_image(image_input)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        return image_features.cpu().numpy().squeeze()
    
    @torch.no_grad()
    def encode_text(self, texts: Union[str, List[str]]) -> np.ndarray:
        """编码文本"""
        if isinstance(texts, str):
            texts = [texts]
        
        text_tokens = clip.tokenize(texts, truncate=True).to(self.device)
        text_features = self.model.encode_text(text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features.cpu().numpy()
    
    async def encode_batch_images(self, image_paths: List[str], batch_size: int = 8) -> np.ndarray:
        """批量编码图像"""
        embeddings = []
        
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i+batch_size]
            batch_images = []
            
            for path in batch_paths:
                try:
                    image = Image.open(path).convert("RGB")
                    image_input = self.preprocess(image)
                    batch_images.append(image_input)
                except Exception as e:
                    logger.error(f"Failed to load image {path}: {e}")
                    # 使用零向量作为失败图像的嵌入
                    batch_images.append(torch.zeros(3, 224, 224))
            
            if batch_images:
                batch_tensor = torch.stack(batch_images).to(self.device)
                with torch.no_grad():
                    batch_features = self.model.encode_image(batch_tensor)
                    batch_features = batch_features / batch_features.norm(dim=-1, keepdim=True)
                embeddings.append(batch_features.cpu().numpy())
        
        return np.vstack(embeddings) if embeddings else np.array([])
    
    def compute_similarity(self, image_features: np.ndarray, text_features: np.ndarray) -> float:
        """计算图像和文本特征的相似度"""
        # 确保是单位向量
        image_features = image_features / np.linalg.norm(image_features)
        text_features = text_features / np.linalg.norm(text_features)
        return np.dot(image_features, text_features)
    
    def extract_image_regions(self, image_path: str, num_regions: int = 9) -> List[np.ndarray]:
        """
        提取图像的多个区域特征（3x3网格）
        用于更细粒度的视觉理解
        """
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        
        region_features = []
        
        # 将图像划分为3x3网格
        grid_size = 3
        for i in range(grid_size):
            for j in range(grid_size):
                # 计算区域边界
                x1 = (width // grid_size) * j
                y1 = (height // grid_size) * i
                x2 = (width // grid_size) * (j + 1)
                y2 = (height // grid_size) * (i + 1)
                
                # 裁剪区域
                region = image.crop((x1, y1, x2, y2))
                
                # 编码区域
                region_input = self.preprocess(region).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    region_feature = self.model.encode_image(region_input)
                    region_feature = region_feature / region_feature.norm(dim=-1, keepdim=True)
                
                region_features.append(region_feature.cpu().numpy().squeeze())
        
        return region_features