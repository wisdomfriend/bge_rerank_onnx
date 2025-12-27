"""
Rerank服务
"""
import os
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer
from typing import List
import logging

logger = logging.getLogger(__name__)


class RerankModel:
    """BGE Rerank模型封装"""
    
    def __init__(
        self,
        model_path: str,
        tokenizer_path: str,
        providers: List,
        inter_op_num_threads: int = 1,
        log_severity_level: int = 3
    ):
        """
        初始化模型
        
        Args:
            model_path: ONNX模型文件路径
            tokenizer_path: Tokenizer目录路径
            providers: ONNX Runtime执行提供者列表
            inter_op_num_threads: ONNX Runtime内部操作线程数
            log_severity_level: ONNX Runtime日志级别
        """
        self.tokenizer = None
        self.session = None
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        
        self._load_model(providers, inter_op_num_threads, log_severity_level)
    
    def _load_model(
        self,
        providers: List,
        inter_op_num_threads: int,
        log_severity_level: int
    ):
        """加载模型和tokenizer"""
        try:
            # 加载tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.tokenizer_path,
                trust_remote_code=True
            )
            logger.info(f"Tokenizer loaded from {self.tokenizer_path}")
            
            # 检查模型文件是否存在
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model file not found at {self.model_path}")
            
            # 创建ONNX Runtime会话
            sess_options = ort.SessionOptions()
            sess_options.log_severity_level = log_severity_level
            sess_options.intra_op_num_threads = inter_op_num_threads
            
            self.session = ort.InferenceSession(
                self.model_path,
                sess_options=sess_options,
                providers=providers
            )
            logger.info(f"ONNX Runtime session created")
            logger.info(f"Available providers: {self.session.get_providers()}")
            
        except Exception as e:
            logger.exception(f"Model loading failed: {str(e)}")
            # 确保在失败时清理资源
            self.tokenizer = None
            self.session = None
            raise RuntimeError(f"Model initialization failed: {str(e)}")
    
    def rerank(self, query: str, docs: List[str], max_length: int = 512):
        """
        执行rerank
        
        Args:
            query: 查询文本
            docs: 文档列表
            max_length: 最大序列长度
            
        Returns:
            logits数组
        """
        if self.session is None:
            raise RuntimeError("ONNX session not loaded")
        
        pairs = [(query, doc) for doc in docs]
        inputs = self.tokenizer(
            [q for q, d in pairs],
            [d for q, d in pairs],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="np"
        )
        
        # ONNX模型输入名通常为 input_ids, attention_mask
        feed_dict = {
            "input_ids": inputs["input_ids"].astype("int64"),
            "attention_mask": inputs["attention_mask"].astype("int64")
        }
        
        outputs = self.session.run(None, feed_dict)
        # 假设输出为 logits，形状 [batch, 1] 或 [batch]
        logits = outputs[0].squeeze(-1)
        return logits

