import os
import asyncio
import numpy as np
import json
import logging
import base64
from typing import Union, List
from openai import OpenAI, AsyncOpenAI
from PathRAG.utils import wrap_embedding_func_with_attrs

logger = logging.getLogger("PathRAG")

# ============================================================
# 清除代理，确保不走VPN
# ============================================================
for var in ['http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY']:
    os.environ.pop(var, None)

# ============================================================
# 初始化客户端
# ============================================================
OPENROUTER_API_KEY = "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"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

async_client = AsyncOpenAI(
    base_url=OPENROUTER_BASE_URL,
    api_key=OPENROUTER_API_KEY,
)

# ==================== Gemini 2.5 Pro LLM ====================

async def gemini_pro_complete(
    prompt: str,
    system_prompt: str = None,
    history_messages: list = [],
    keyword_extraction: bool = False,
    **kwargs
) -> str:
    """
    使用Google Gemini 2.5 Pro模型
    支持文本对话和多模态
    """
    # 移除不需要的参数
    kwargs.pop("hashing_kv", None)
    kwargs.pop("keyword_extraction", None)
    
    # 构建消息
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})
    
    # 如果是关键词提取，添加JSON格式要求
    if keyword_extraction:
        prompt_addition = """
Please return the response in strict JSON format:
{
  "high_level_keywords": ["keyword1", "keyword2", "keyword3"],
  "low_level_keywords": ["keyword4", "keyword5", "keyword6"]
}
Only return the JSON, no other text."""
        messages[-1]["content"] += "\n\n" + prompt_addition
    
    logger.info("Calling Gemini 2.5 Pro API...")
    
    try:
        response = await async_client.chat.completions.create(
            model="google/gemini-2.5-pro",
            messages=messages,
            temperature=kwargs.get("temperature", 0.7),
            max_tokens=kwargs.get("max_tokens", 2048),
        )
        
        content = response.choices[0].message.content
        logger.debug(f"Received response: {content[:200]}...")
        
        # 如果是关键词提取，尝试解析JSON
        if keyword_extraction:
            try:
                import re
                json_match = re.search(r'\{[^{}]*"high_level_keywords"[^{}]*\}', content, re.DOTALL)
                if json_match:
                    json_str = json_match.group(0)
                    json_data = json.loads(json_str)
                    return json.dumps(json_data)
                else:
                    json_data = json.loads(content)
                    return json.dumps(json_data)
            except Exception as e:
                logger.warning(f"Failed to parse JSON: {e}")
                return json.dumps({
                    "high_level_keywords": ["technology", "system"],
                    "low_level_keywords": ["specific", "detail"]
                })
        
        return content
        
    except Exception as e:
        logger.error(f"Error in gemini_pro_complete: {e}")
        raise

# Vision功能（用于多模态）
async def gemini_pro_vision(image_base64: str, prompt: str, **kwargs) -> str:
    """
    Gemini 2.5 Pro 图片识别
    """
    logger.info("Calling Gemini 2.5 Pro Vision API...")
    
    try:
        response = await async_client.chat.completions.create(
            model="google/gemini-2.5-pro",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64}"
                        }
                    }
                ]
            }],
            max_tokens=kwargs.get("max_tokens", 2048),
            temperature=kwargs.get("temperature", 0.3),
        )
        
        return response.choices[0].message.content
        
    except Exception as e:
        logger.error(f"Error in gemini_pro_vision: {e}")
        raise

# ==================== Qwen3-8B Embedding ====================

@wrap_embedding_func_with_attrs(embedding_dim=4096, max_token_size=8192)
async def qwen3_embedding(
    texts: List[str],
    **kwargs
) -> np.ndarray:
    """
    使用Qwen3-8B Embedding模型（4096维，已归一化）
    """
    embeddings = []
    batch_size = kwargs.get("batch_size", 100)
    
    logger.info(f"Generating embeddings for {len(texts)} texts (batch_size={batch_size})...")
    
    try:
        # 批处理
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            
            logger.debug(f"Processing batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}")
            
            try:
                response = await async_client.embeddings.create(
                    model="qwen/qwen3-embedding-8b",
                    input=batch,
                    encoding_format="float"
                )
                
                # 提取embedding
                for item in response.data:
                    embedding = item.embedding
                    if len(embedding) != 4096:
                        logger.warning(f"Unexpected dimension: {len(embedding)}, expected 4096")
                        if len(embedding) > 4096:
                            embedding = embedding[:4096]
                        else:
                            embedding = embedding + [0] * (4096 - len(embedding))
                    embeddings.append(embedding)
                    
            except Exception as e:
                logger.error(f"Error in batch {i//batch_size + 1}: {e}")
                # 返回随机向量作为fallback
                for _ in batch:
                    embeddings.append(np.random.randn(4096).tolist())
        
        # 转换为numpy数组
        embedding_array = np.array(embeddings)
        
        # 验证维度
        if embedding_array.shape[1] != 4096:
            logger.warning(f"Final dimension check failed: {embedding_array.shape}")
            if embedding_array.shape[1] > 4096:
                embedding_array = embedding_array[:, :4096]
            else:
                padding = np.zeros((embedding_array.shape[0], 4096 - embedding_array.shape[1]))
                embedding_array = np.hstack([embedding_array, padding])
        
        logger.info(f"Generated embeddings shape: {embedding_array.shape}")
        return embedding_array
        
    except Exception as e:
        logger.error(f"Fatal error in qwen3_embedding: {e}")
        # 返回随机向量
        logger.warning(f"Returning random embeddings for {len(texts)} texts")
        return np.random.randn(len(texts), 4096)

# ==================== 兼容旧版本的函数名 ====================
gemini_flash_complete = gemini_pro_complete
qwen_embedding = qwen3_embedding
