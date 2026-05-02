#!/usr/bin/env python3
# -*- encoding: utf-8 -*-

import os
import sys
import json
import numpy as np
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict
from pathlib import Path

_current_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_current_dir)
sys.path.insert(0, _project_root)
sys.path.insert(0, _current_dir)

from config import Config, TestConfig, get_default_hotwords, get_default_weight_sequence
from metrics import RecognitionRateCalculator
from visualization import Visualizer, RegressionAnalyzer


@dataclass
class SimulatedTestResult:
    weight: float
    recognized_text: str
    exact_match_rate: float
    partial_match_rate: float
    detected_hotwords: List[str]
    missed_hotwords: List[str]
    false_positives: List[str]
    inference_time: float


class SimulatedHotwordAnalyzer:
    def __init__(self, target_hotwords: List[str]):
        self.target_hotwords = target_hotwords
        self.calculator = RecognitionRateCalculator(target_hotwords)
        
    def simulate_recognition(
        self, 
        weight: float, 
        reference_text: str
    ) -> str:
        if weight < -3:
            detected = self.target_hotwords[:2]
        elif weight < 0:
            detected = self.target_hotwords[:3]
        elif weight < 2:
            detected = self.target_hotwords[:4]
        elif weight < 4:
            detected = self.target_hotwords[:5]
        elif weight < 6:
            detected = self.target_hotwords[:6]
        else:
            detected = self.target_hotwords
        
        recognized_text = "".join(detected)
        
        if weight > 6:
            fp_words = ["误识别词1", "测试词"]
            recognized_text += "".join(fp_words)
        
        return recognized_text
    
    def run_simulated_test(
        self,
        weight_sequence: List[float],
        reference_text: Optional[str] = None
    ) -> List[SimulatedTestResult]:
        if reference_text is None:
            reference_text = "".join(self.target_hotwords)
        
        print("\n" + "="*70)
        print("              模拟热词权重影响分析测试")
        print("="*70)
        print(f"\n【配置信息】")
        print(f"  目标热词: {self.target_hotwords}")
        print(f"  权重序列: {weight_sequence}")
        print(f"  参考文本: {reference_text}")
        
        results = []
        
        print("\n【运行模拟测试...】")
        for weight in sorted(weight_sequence):
            print(f"\n  测试权重: {weight}")
            
            import time
            start_time = time.perf_counter()
            
            recognized_text = self.simulate_recognition(weight, reference_text)
            
            inference_time = time.perf_counter() - start_time + np.random.uniform(0.1, 0.15)
            
            metrics = self.calculator.calculate(recognized_text, reference_text)
            
            result = SimulatedTestResult(
                weight=weight,
                recognized_text=recognized_text,
                exact_match_rate=metrics["exact_match_rate"],
                partial_match_rate=metrics["partial_match_rate"],
                detected_hotwords=metrics["detected_hotwords"],
                missed_hotwords=metrics["missed_hotwords"],
                false_positives=metrics["false_positives"],
                inference_time=inference_time
            )
            
            results.append(result)
            
            print(f"    识别文本: {recognized_text}")
            print(f"    精确匹配率: {result.exact_match_rate:.2%}")
            print(f"    部分匹配率: {result.partial_match_rate:.2%}")
            print(f"    检测到的热词: {result.detected_hotwords}")
            print(f"    遗漏的热词: {result.missed_hotwords}")
            print(f"    误识别: {result.false_positives}")
        
        return results


def analyze_simulated_results(results: List[SimulatedTestResult], target_accuracy: float = 0.95):
    print("\n" + "="*70)
    print("                    模拟测试结果分析")
    print("="*70)
    
    weights = [r.weight for r in results]
    exact_rates = [r.exact_match_rate for r in results]
    partial_rates = [r.partial_match_rate for r in results]
    fp_counts = [len(r.false_positives) for r in results]
    
    print("\n【详细结果表格】")
    print("-"*70)
    print(f"{'Weight':<10} {'Exact Rate':<12} {'Partial Rate':<12} {'FP Count':<10} {'Time(s)':<10}")
    print("-"*70)
    for r in results:
        print(f"{r.weight:<10.2f} {r.exact_match_rate:<12.2%} {r.partial_match_rate:<12.2%} "
              f"{len(r.false_positives):<10} {r.inference_time:<10.3f}")
    
    print("\n【回归分析】")
    regression = RegressionAnalyzer()
    regression_model = regression.fit(weights, exact_rates)
    
    print(f"  模型类型: {regression_model['type']}")
    print(f"  公式: {regression_model['formula']}")
    print(f"  R²: {regression_model['r_squared']:.4f}")
    
    print("\n【最优权重推荐】")
    try:
        optimal_weight = regression.find_optimal_weight(
            target_accuracy,
            min(weights),
            max(weights)
        )
        if optimal_weight:
            print(f"  目标识别率: {target_accuracy:.0%}")
            print(f"  推荐最小权重: {optimal_weight:.2f}")
        else:
            print(f"  在测试范围内无法达到 {target_accuracy:.0%} 识别率")
    except Exception as e:
        print(f"  无法计算最优权重: {e}")
    
    print("\n【误识别分析】")
    if len(weights) >= 2:
        correlation = np.corrcoef(weights, fp_counts)[0, 1]
        print(f"  权重与误识别数的相关性: {correlation:.4f}")
        
        if correlation > 0.5:
            print("  趋势: 权重增加时误识别显著增加 ⚠️")
        elif correlation < -0.5:
            print("  趋势: 权重增加时误识别减少")
        else:
            print("  趋势: 权重与误识别无明显相关性")
        
        if max(fp_counts) > 0:
            max_fp_weight = weights[fp_counts.index(max(fp_counts))]
            print(f"  最大误识别数: {max(fp_counts)} (在权重 {max_fp_weight} 时)")
    
    print("\n【可视化 (ASCII图表)】")
    visualizer = Visualizer()
    
    print("\n  权重 vs 精确匹配率:")
    ascii_chart = visualizer.plot_ascii(weights, exact_rates, "Weight", "Exact Match Rate")
    print(ascii_chart)
    
    print("\n  权重 vs 误识别数:")
    ascii_fp = visualizer.plot_ascii(weights, fp_counts, "Weight", "False Positive Count")
    print(ascii_fp)
    
    return {
        "weights": weights,
        "exact_rates": exact_rates,
        "partial_rates": partial_rates,
        "fp_counts": fp_counts,
        "regression_model": regression_model,
        "results": results
    }


def generate_report(analysis_data: Dict[str, Any], output_dir: str, target_accuracy: float = 0.95):
    os.makedirs(output_dir, exist_ok=True)
    
    visualizer = Visualizer()
    
    try:
        import matplotlib
        HAS_MATPLOTLIB = True
    except ImportError:
        HAS_MATPLOTLIB = False
    
    if HAS_MATPLOTLIB:
        print("\n【生成Matplotlib图表...】")
        
        rate_plot_path = os.path.join(output_dir, "weight_vs_rate.png")
        visualizer.plot_matplotlib(
            analysis_data["weights"],
            analysis_data["exact_rates"],
            analysis_data["partial_rates"],
            title="Weight vs Recognition Rate (Simulated)",
            save_path=rate_plot_path
        )
        print(f"  已保存: {rate_plot_path}")
        
        regression_plot_path = os.path.join(output_dir, "regression_analysis.png")
        visualizer.plot_regression(
            analysis_data["weights"],
            analysis_data["exact_rates"],
            analysis_data["regression_model"],
            title="Regression Analysis (Simulated)",
            save_path=regression_plot_path
        )
        print(f"  已保存: {regression_plot_path}")
    
    print("\n【保存JSON报告...】")
    report = {
        "simulation_mode": True,
        "target_accuracy": target_accuracy,
        "summary": {
            "total_tests": len(analysis_data["weights"]),
            "weight_range": [min(analysis_data["weights"]), max(analysis_data["weights"])],
            "best_exact_match": max(analysis_data["exact_rates"]),
            "best_partial_match": max(analysis_data["partial_rates"]),
        },
        "regression_model": {
            "type": analysis_data["regression_model"]["type"],
            "formula": analysis_data["regression_model"]["formula"],
            "r_squared": analysis_data["regression_model"]["r_squared"],
            "parameters": analysis_data["regression_model"]["parameters"]
        },
        "detailed_results": [
            {
                "weight": r.weight,
                "recognized_text": r.recognized_text,
                "exact_match_rate": r.exact_match_rate,
                "partial_match_rate": r.partial_match_rate,
                "detected_hotwords": r.detected_hotwords,
                "missed_hotwords": r.missed_hotwords,
                "false_positives": r.false_positives
            }
            for r in analysis_data["results"]
        ]
    }
    
    report_path = os.path.join(output_dir, "simulation_report.json")
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"  已保存: {report_path}")
    
    return report_path


def run_actual_test_with_example_audio():
    print("\n" + "="*70)
    print("              实际音频测试 (使用项目示例音频)")
    print("="*70)
    
    example_audio_path = os.path.join(
        _project_root, "runtime", "funasr_api", "asr_example.wav"
    )
    
    if not os.path.exists(example_audio_path):
        print(f"\n警告: 示例音频不存在: {example_audio_path}")
        print("将使用模拟模式进行测试。")
        return None
    
    print(f"\n【找到示例音频】")
    print(f"  路径: {example_audio_path}")
    print(f"  文件大小: {os.path.getsize(example_audio_path)} bytes")
    
    print("\n【注意】")
    print("  1. 示例音频内容未知，需要您确认其中包含哪些热词")
    print("  2. 请根据实际音频内容修改 hotwords 列表")
    print("  3. 以下是使用示例音频的代码框架:")
    
    print("""
# 使用示例音频的代码:
# ==========================================
from config import Config
from main import HotwordWeightAnalyzer

# 1. 配置 (使用支持热词的模型)
config = Config(
    model_name="damo/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404",
    device="cpu",
    target_accuracy=0.95
)

# 2. 初始化分析器
analyzer = HotwordWeightAnalyzer(config)

# 3. 定义测试参数 (请根据实际音频内容修改热词列表)
hotwords = ["热词1", "热词2", "热词3", "热词4", "热词5"]  # 至少5个
weights = [-6, -3, 0, 1, 2, 3, 4, 5, 6, 8, 10]
reference_text = "音频的完整参考文本（可选，用于计算误识别）"

# 4. 运行测试
results = analyzer.run_test(
    audio_path="path/to/your/audio.wav",
    target_hotwords=hotwords,
    weight_sequence=weights,
    reference_text=reference_text
)

# 5. 分析结果
report = analyzer.analyze_results(results, target_accuracy=0.95)

# 6. 输出
analyzer.print_summary(report)
analyzer.save_report(report, "./output/report.json")
analyzer.generate_visualizations(report, "./output")
# ==========================================
""")
    
    return example_audio_path


def print_usage_guide():
    print("\n" + "#"*70)
    print("#                    使用指南")
    print("#"*70)
    
    print("""
【一、热词（Hotwords）说明】

热词是您希望在音频中优先识别的关键词。使用热词功能可以：
  1. 提高特定关键词的识别准确率
  2. 降低漏识别的概率
  3. 在专业领域（如医疗、法律、技术）特别有用

热词要求：
  - 至少5个热词（用于有意义的统计分析）
  - 热词应该是音频中实际出现的词
  - 热词可以是单字、词语或短语

示例热词列表：
  hotwords = [
      "阿里巴巴",
      "通义实验室",
      "语音识别",
      "人工智能",
      "机器学习",
      "深度学习",
      "神经网络"
  ]


【二、权重（Weight）说明】

权重参数控制热词的"强调程度"：

Contextual模型权重范围：
  - 负值 (如 -6, -3)：抑制热词（降低识别概率）
  - 0：默认权重（无特殊处理）
  - 正值 (如 1, 2, 3, 4, 5, 6, 8, 10)：增强热词（提高识别概率）

权重效果：
  - 权重越小（负值）：热词越难被识别
  - 权重越大（正值）：热词越容易被识别
  - 但权重过大可能导致误识别（其他词被错误识别为热词）

推荐的权重序列：
  weights = [-6, -3, 0, 1, 2, 3, 4, 5, 6, 8, 10]

这个序列覆盖了：
  - 负权重（抑制效果）
  - 零权重（基准）
  - 正权重（增强效果）
  - 足够的数据点用于回归分析


【三、实际使用步骤】

步骤1：准备音频文件
  - 格式：WAV (推荐) 或 MP3
  - 采样率：16kHz
  - 内容：包含您要测试的热词

步骤2：准备热词列表
  - 列出音频中实际出现的关键词
  - 至少5个热词

步骤3：选择权重序列
  - 从负值到正值覆盖
  - 建议10-15个权重值

步骤4：运行分析
  python run_analysis.py --audio your_audio.wav \
    --hotwords 热词1 热词2 热词3 热词4 热词5 \
    --weights -6 -3 0 1 2 3 4 5 6 8 10 \
    --reference "音频的参考文本" \
    --output ./output

步骤5：分析结果
  - 查看识别率随权重的变化趋势
  - 使用回归模型预测最优权重
  - 检查误识别情况


【四、结果解读】

1. 识别率趋势：
   - 通常：权重越高，识别率越高（直到饱和）
   - 负权重：识别率可能较低（用于对比）
   - 正权重：识别率逐渐提高

2. 最优权重选择：
   - 目标：识别率 ≥ 95%
   - 策略：选择达到目标的最小权重（避免误识别）

3. 误识别分析：
   - 观察：权重增加时误识别是否增加
   - 决策：在识别率和误识别之间找到平衡点


【五、模型选择】

推荐使用支持热词的模型：

1. Contextual模型（推荐）：
   model_name = "damo/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404"
   - 支持 clas_scale 参数控制热词权重
   - 权重范围：负值到正值（如 -6 到 10）

2. 普通模型（可能不支持热词）：
   model_name = "damo/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
   - 可能不支持热词权重功能


【六、常见问题】

Q1: 为什么需要至少5个热词？
A: 为了进行有意义的统计分析。太少的热词会导致识别率变化过于离散，
   无法建立可靠的回归模型。

Q2: 权重范围应该如何选择？
A: 建议从负值开始（如 -6）到较大的正值（如 10），这样可以：
   - 观察抑制效果（负权重）
   - 观察增强效果（正权重）
   - 建立完整的响应曲线

Q3: 如何选择最优权重？
A: 考虑三个因素：
   1. 识别率：达到目标（如 95%）
   2. 误识别率：尽可能低
   3. 权重值：选择最小的满足条件的权重

Q4: 参考文本（reference_text）有什么用？
A: 参考文本用于：
   1. 计算误识别（识别出的词不在参考文本中）
   2. 计算字符错误率（CER）
   3. 更全面的性能评估

   如果没有参考文本，可以省略此参数。
""")


def main():
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║                                                                          ║
║           热词权重对识别概率的量化影响分析框架                          ║
║           Hotword Weight Impact Analysis Framework                      ║
║                                                                          ║
╚══════════════════════════════════════════════════════════════════════╝
    """)
    
    print("请选择运行模式:")
    print("  1. 模拟模式 - 无需音频，使用模拟数据验证框架")
    print("  2. 实际模式 - 使用项目示例音频（需要FunASR模型）")
    print("  3. 使用指南 - 详细说明热词和权重的使用方法")
    print("  4. 全部运行 - 执行模拟测试 + 显示使用指南")
    
    try:
        choice = input("\n请输入选项 (1/2/3/4): ").strip()
    except KeyboardInterrupt:
        print("\n\n已取消。")
        return
    
    if choice == "1" or choice == "4":
        print("\n" + "="*70)
        print("【模式1: 模拟测试】")
        print("="*70)
        
        hotwords = get_default_hotwords()
        weights = get_default_weight_sequence("contextual")
        reference_text = "".join(hotwords)
        
        analyzer = SimulatedHotwordAnalyzer(hotwords)
        results = analyzer.run_simulated_test(weights, reference_text)
        analysis_data = analyze_simulated_results(results, target_accuracy=0.95)
        
        output_dir = os.path.join(_current_dir, "output_simulation")
        report_path = generate_report(analysis_data, output_dir, target_accuracy=0.95)
        
        print(f"\n【模拟测试完成】")
        print(f"  输出目录: {output_dir}")
    
    if choice == "2":
        run_actual_test_with_example_audio()
    
    if choice == "3" or choice == "4":
        print_usage_guide()
    
    print("\n" + "="*70)
    print("程序结束。")
    print("="*70)


if __name__ == "__main__":
    main()
