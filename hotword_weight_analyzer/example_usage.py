#!/usr/bin/env python3
# -*- encoding: utf-8 -*-

import os
import sys

_current_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_current_dir)
sys.path.insert(0, _project_root)
sys.path.insert(0, _current_dir)

from config import (
    Config,
    TestConfig,
    get_default_hotwords,
    get_default_weight_sequence
)
from main import HotwordWeightAnalyzer


def basic_usage_example():
    print("="*70)
    print("                    基本用法示例")
    print("="*70)
    
    config = Config(
        model_name="iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
        device="cpu",
        target_accuracy=0.95,
        log_level="INFO"
    )
    
    analyzer = HotwordWeightAnalyzer(config)
    
    audio_path = "./test_audio.wav"
    
    hotwords = [
        "阿里巴巴",
        "通义实验室",
        "语音识别",
        "人工智能",
        "机器学习"
    ]
    
    weights = [-6, -3, 0, 1, 2, 3, 4, 5, 6, 8, 10]
    
    reference_text = "阿里巴巴通义实验室致力于语音识别和人工智能技术的研究，包括机器学习等相关领域。"
    
    if not os.path.exists(audio_path):
        print(f"\n警告: 音频文件不存在: {audio_path}")
        print("请提供实际的音频文件路径进行测试。")
        return
    
    results = analyzer.run_test(
        audio_path=audio_path,
        target_hotwords=hotwords,
        weight_sequence=weights,
        reference_text=reference_text
    )
    
    report = analyzer.analyze_results(
        results=results,
        target_accuracy=0.95
    )
    
    output_dir = "./output"
    os.makedirs(output_dir, exist_ok=True)
    
    visual_files = analyzer.generate_visualizations(
        report=report,
        output_dir=output_dir,
        use_ascii=False
    )
    
    report_path = os.path.join(output_dir, "analysis_report.json")
    analyzer.save_report(report, report_path)
    
    analyzer.print_summary(report)


def regression_analysis_example():
    print("\n" + "="*70)
    print("                    回归分析示例")
    print("="*70)
    
    from hotword_weight_analyzer.visualization import RegressionAnalyzer
    
    weights = [-6, -3, 0, 1, 2, 3, 4, 5, 6, 8, 10]
    recognition_rates = [0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.92, 0.95, 0.96]
    
    regression = RegressionAnalyzer()
    model = regression.fit(weights, recognition_rates)
    
    print(f"\n【回归模型结果】")
    print(f"  模型类型: {model['type']}")
    print(f"  公式: {model['formula']}")
    print(f"  R²: {model['r_squared']:.4f}")
    
    target_rate = 0.95
    optimal_weight = regression.find_optimal_weight(
        target_accuracy=target_rate,
        min_weight=min(weights),
        max_weight=max(weights)
    )
    
    if optimal_weight:
        print(f"\n  达到 {target_rate:.0%} 识别率的最小权重: {optimal_weight:.2f}")
    else:
        print(f"\n  在权重范围内无法达到 {target_rate:.0%} 识别率")
    
    test_weight = 4.5
    predicted_rate = regression.predict(test_weight)
    print(f"\n  权重 {test_weight} 的预测识别率: {predicted_rate:.2%}")


def metrics_calculation_example():
    print("\n" + "="*70)
    print("                    指标计算示例")
    print("="*70)
    
    from hotword_weight_analyzer.metrics import RecognitionRateCalculator
    
    hotwords = [
        "阿里巴巴",
        "通义实验室",
        "语音识别",
        "人工智能",
        "机器学习"
    ]
    
    calculator = RecognitionRateCalculator(hotwords)
    
    recognized_text = "阿里巴巴通义实验室的语音识别技术非常先进，人工智能应用广泛。"
    reference_text = "阿里巴巴通义实验室致力于语音识别和人工智能技术的研究，包括机器学习等相关领域。"
    
    metrics = calculator.calculate(recognized_text, reference_text)
    
    print(f"\n【识别结果】")
    print(f"  识别文本: {recognized_text}")
    print(f"  参考文本: {reference_text}")
    
    print(f"\n【指标统计】")
    print(f"  精确匹配率: {metrics['exact_match_rate']:.2%}")
    print(f"  部分匹配率: {metrics['partial_match_rate']:.2%}")
    print(f"  检测到的热词: {metrics['detected_hotwords']}")
    print(f"  遗漏的热词: {metrics['missed_hotwords']}")
    print(f"  误识别: {metrics['false_positives']}")
    
    cer = calculator.calculate_cer(recognized_text, reference_text)
    print(f"\n  字符错误率 (CER): {cer:.2%}")


def visualization_example():
    print("\n" + "="*70)
    print("                    可视化示例")
    print("="*70)
    
    from hotword_weight_analyzer.visualization import Visualizer
    
    weights = [-6, -3, 0, 1, 2, 3, 4, 5, 6, 8, 10]
    exact_rates = [0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.92, 0.95, 0.96]
    partial_rates = [0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98]
    
    visualizer = Visualizer()
    
    ascii_chart = visualizer.plot_ascii(
        x=weights,
        y=exact_rates,
        x_label="Weight",
        y_label="Exact Match Rate"
    )
    
    print(f"\n【ASCII 图表】")
    print(ascii_chart)


if __name__ == "__main__":
    print("\n" + "#"*70)
    print("#          热词权重对识别概率的量化影响分析框架 - 示例")
    print("#"*70)
    
    regression_analysis_example()
    metrics_calculation_example()
    visualization_example()
    
    print("\n" + "#"*70)
    print("#                    示例运行完成")
    print("#"*70)
    print("""
使用说明:
  1. 准备包含目标热词的测试音频 (WAV格式, 16kHz采样率)
  2. 定义目标热词列表 (至少5个)
  3. 选择权重值序列 (例如: [-6, -3, 0, 2, 4, 5, 8, 10])
  4. 运行分析:
     python run_analysis.py --audio your_audio.wav --hotwords 热词1 热词2 热词3 热词4 热词5
  或者使用配置文件:
     python run_analysis.py --config example_config.json

输出:
  - analysis_report.json: 完整分析报告
  - weight_vs_rate.png: 权重-识别率曲线图
  - regression_analysis.png: 回归分析图
  - test_config.json: 测试配置备份
    """)
