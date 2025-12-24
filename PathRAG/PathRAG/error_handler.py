import logging
import json
from typing import Dict, Any, Optional

logger = logging.getLogger("PathRAG")

class RobustJSONParser:
    """鲁棒的JSON解析器"""
    
    @staticmethod
    def parse(text: str) -> Optional[Dict]:
        """尝试多种方法解析JSON"""
        
        # 方法1: 直接解析
        try:
            return json.loads(text)
        except:
            pass
        
        # 方法2: 提取JSON部分
        import re
        json_pattern = r'\{[^{}]*\}'
        matches = re.finditer(json_pattern, text)
        
        for match in matches:
            try:
                return json.loads(match.group())
            except:
                continue
        
        # 方法3: 修复常见错误
        fixed_text = text
        
        # 修复未闭合的引号
        if text.count('"') % 2 != 0:
            fixed_text += '"'
        
        # 修复未闭合的括号
        open_braces = fixed_text.count('{')
        close_braces = fixed_text.count('}')
        if open_braces > close_braces:
            fixed_text += '}' * (open_braces - close_braces)
        
        open_brackets = fixed_text.count('[')
        close_brackets = fixed_text.count(']')
        if open_brackets > close_brackets:
            fixed_text += ']' * (open_brackets - close_brackets)
        
        try:
            return json.loads(fixed_text)
        except:
            pass
        
        # 方法4: 构造最小可用JSON
        return {
            "entities": [],
            "scene_context": "Parsed with error recovery"
        }

class MultiModalErrorHandler:
    """多模态错误处理器"""
    
    @staticmethod
    def handle_vision_error(error: Exception, context: Dict[str, Any]) -> Dict:
        """处理视觉API错误"""
        logger.error(f"Vision API error: {error}")
        
        # 返回降级结果
        return {
            "entities": [
                {
                    "entity_name": "Unknown_Object",
                    "entity_type": "OBJECT",
                    "description": "Error during vision processing"
                }
            ],
            "scene_context": f"Vision processing failed: {str(error)[:100]}",
            "error": True
        }
    
    @staticmethod
    def handle_embedding_error(error: Exception, text: str) -> Any:
        """处理嵌入错误"""
        logger.error(f"Embedding error: {error}")
        
        # 如果文本太长，截断后重试
        if "413" in str(error) or "tokens" in str(error):
            # 截断文本到安全长度
            safe_text = text[:1000] + "..." if len(text) > 1000 else text
            return safe_text
        
        # 返回随机嵌入作为备用
        import numpy as np
        return np.random.randn(1024)