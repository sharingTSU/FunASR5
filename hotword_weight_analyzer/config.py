#!/usr/bin/env python3
# -*- encoding: utf-8 -*-

import os
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class Config:
    model_name: str = "damo/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404"
    vad_model: Optional[str] = "damo/speech_fsmn_vad_zh-cn-16k-common-pytorch"
    punc_model: Optional[str] = "damo/punc_ct-transformer_zh-cn-common-vocab272727-pytorch"
    device: str = "cpu"
    ncpu: int = 4
    log_level: str = "INFO"
    log_file: Optional[str] = None
    
    target_accuracy: float = 0.95
    
    default_weight_sequence: List[float] = field(default_factory=lambda: [0, 1, 2, 3, 4, 5, 6, 8, 10])
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        return cls(**config_dict)
    
    @classmethod
    def from_json(cls, json_path: str) -> 'Config':
        with open(json_path, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    def to_json(self, json_path: str):
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)


@dataclass
class TestConfig:
    audio_path: str
    target_hotwords: List[str]
    weight_sequence: List[float]
    reference_text: Optional[str] = None
    output_dir: str = "./output"
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'TestConfig':
        return cls(**config_dict)
    
    @classmethod
    def from_json(cls, json_path: str) -> 'TestConfig':
        with open(json_path, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    def to_json(self, json_path: str):
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)


def get_default_hotwords() -> List[str]:
    return [
        "阿里巴巴",
        "通义实验室",
        "语音识别",
        "人工智能",
        "机器学习",
        "深度学习",
        "神经网络"
    ]


def get_default_weight_sequence(model_type: str = "contextual") -> List[float]:
    if model_type == "contextual":
        return [-6, -3, 0, 1, 2, 3, 4, 5, 6, 8, 10]
    elif model_type == "bias_lm":
        return [10, 20, 30, 40, 50, 60, 80, 100]
    else:
        return [0, 1, 2, 3, 4, 5, 6, 8, 10]
