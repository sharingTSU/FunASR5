#!/usr/bin/env python3
# -*- encoding: utf-8 -*-

import os
import sys

print("="*70)
print("           热词权重对识别概率的量化影响分析框架")
print("                    快速验证脚本")
print("="*70)

print("\n【步骤1】检查Python环境和依赖...")
print(f"  Python版本: {sys.version}")

try:
    import torch
    print(f"  PyTorch: 已安装 (版本: {torch.__version__})")
except ImportError:
    print("  PyTorch: 未安装 - 请运行: pip install torch")
    sys.exit(1)

try:
    import numpy as np
    print(f"  NumPy: 已安装 (版本: {np.__version__})")
except ImportError:
    print("  NumPy: 未安装 - 请运行: pip install numpy")
    sys.exit(1)

try:
    import matplotlib
    print(f"  Matplotlib: 已安装 (版本: {matplotlib.__version__})")
except ImportError:
    print("  Matplotlib: 未安装 - 可选，用于生成图表")
    print("  提示: 可以使用 --use_ascii 参数生成ASCII图表")

print("\n【步骤2】检查FunASR环境...")
try:
    from funasr.auto.auto_model import AutoModel
    print("  FunASR: 已安装")
except ImportError as e:
    print(f"  FunASR: 未安装或导入错误 - {e}")
    print("  请确保FunASR已正确安装并在PYTHONPATH中")
    sys.exit(1)

print("\n【步骤3】验证本地模块...")
_current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _current_dir)

try:
    from config import Config, TestConfig, get_default_hotwords, get_default_weight_sequence
    print("  config.py: OK")
except ImportError as e:
    print(f"  config.py: 失败 - {e}")
    sys.exit(1)

try:
    from metrics import RecognitionRateCalculator
    print("  metrics.py: OK")
except ImportError as e:
    print(f"  metrics.py: 失败 - {e}")
    sys.exit(1)

try:
    from visualization import Visualizer, RegressionAnalyzer
    print("  visualization.py: OK")
except ImportError as e:
    print(f"  visualization.py: 失败 - {e}")
    sys.exit(1)

print("\n【步骤4】测试核心功能...")
print("\n  测试配置加载:")
config = Config()
print(f"    默认模型: {config.model_name}")
print(f"    目标准确率: {config.target_accuracy}")
print(f"    默认权重序列: {config.default_weight_sequence}")

print("\n  测试热词列表:")
hotwords = get_default_hotwords()
print(f"    默认热词: {hotwords}")
print(f"    热词数量: {len(hotwords)} (要求: >=5) ✓" if len(hotwords) >= 5 else f"    热词数量: {len(hotwords)} (警告: 建议>=5)")

print("\n  测试权重序列:")
weights = get_default_weight_sequence("contextual")
print(f"    Contextual模型权重: {weights}")
print(f"    包含负权: {'是' if any(w < 0 for w in weights) else '否'}")

print("\n  测试识别率计算:")
calculator = RecognitionRateCalculator(hotwords)
test_text = "阿里巴巴通义实验室的语音识别技术非常先进，人工智能应用广泛。"
metrics = calculator.calculate(test_text)
print(f"    测试文本: {test_text}")
print(f"    精确匹配率: {metrics['exact_match_rate']:.2%}")
print(f"    部分匹配率: {metrics['partial_match_rate']:.2%}")
print(f"    检测到的热词: {metrics['detected_hotwords']}")
print(f"    遗漏的热词: {metrics['missed_hotwords']}")

print("\n  测试回归分析:")
regression = RegressionAnalyzer()
test_weights = [-6, -3, 0, 1, 2, 3, 4, 5, 6, 8, 10]
test_rates = [0.2, 0.35, 0.45, 0.55, 0.65, 0.75, 0.82, 0.88, 0.92, 0.95, 0.96]
model = regression.fit(test_weights, test_rates)
print(f"    模型类型: {model['type']}")
print(f"    R²: {model['r_squared']:.4f}")
print(f"    公式: {model['formula']}")

optimal = regression.find_optimal_weight(0.95, min(test_weights), max(test_weights))
if optimal:
    print(f"    达到95%准确率的最小权重: {optimal:.2f}")
else:
    print(f"    在测试范围内无法达到95%准确率")

print("\n  测试可视化 (ASCII):")
visualizer = Visualizer()
ascii_chart = visualizer.plot_ascii(test_weights, test_rates, "Weight", "Rate")
print(ascii_chart)

print("\n" + "="*70)
print("                    验证完成！所有模块正常工作。")
print("="*70)

print("""
【使用方法】

1. 准备测试音频 (WAV格式, 16kHz采样率):
   - 音频中应包含目标热词

2. 准备目标热词列表 (至少5个):
   - 例如: ["阿里巴巴", "通义实验室", "语音识别", "人工智能", "机器学习"]

3. 准备权重值序列:
   - Contextual模型推荐: [-6, -3, 0, 1, 2, 3, 4, 5, 6, 8, 10]
   - Bias-LM模型推荐: [10, 20, 30, 40, 50, 60, 80, 100]

4. 运行分析:
   python run_analysis.py --audio your_audio.wav \\
     --hotwords 阿里巴巴 通义实验室 语音识别 人工智能 机器学习 \\
     --weights -6 -3 0 2 4 5 8 10 \\
     --reference "参考文本用于计算误识别" \\
     --output ./output

【输出文件】
  - analysis_report.json: 完整分析报告
  - weight_vs_rate.png: 权重-识别率曲线图
  - regression_analysis.png: 回归分析图
  - test_config.json: 测试配置备份
""")
