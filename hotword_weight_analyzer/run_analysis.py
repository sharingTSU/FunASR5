#!/usr/bin/env python3
# -*- encoding: utf-8 -*-

import os
import sys
import argparse
from pathlib import Path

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


def parse_args():
    parser = argparse.ArgumentParser(
        description="热词权重对识别概率的量化影响分析框架",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python run_analysis.py --audio test.wav --hotwords 阿里巴巴 通义实验室 语音识别 人工智能 机器学习
  python run_analysis.py --audio test.wav --weights -6 -3 0 2 4 5 8 10
  python run_analysis.py --config test_config.json
        """
    )
    
    parser.add_argument(
        "--audio", "-a",
        type=str,
        help="测试音频文件路径"
    )
    
    parser.add_argument(
        "--hotwords", "-hw",
        type=str,
        nargs="+",
        default=[],
        help="目标热词列表 (至少5个)"
    )
    
    parser.add_argument(
        "--weights", "-w",
        type=float,
        nargs="+",
        default=None,
        help="权重值序列 (如: -6 -3 0 2 4 5 8 10)"
    )
    
    parser.add_argument(
        "--reference", "-r",
        type=str,
        default=None,
        help="参考文本 (用于计算误识别)"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="./output",
        help="输出目录"
    )
    
    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="测试配置JSON文件路径"
    )
    
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="damo/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404",
        help="ASR模型名称 (热词版: damo/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404)"
    )
    
    parser.add_argument(
        "--device", "-d",
        type=str,
        default="cpu",
        help="设备类型 (cpu/cuda)"
    )
    
    parser.add_argument(
        "--target_accuracy", "-t",
        type=float,
        default=0.95,
        help="目标识别率 (默认: 0.95)"
    )
    
    parser.add_argument(
        "--use_ascii",
        action="store_true",
        help="使用ASCII图表而非Matplotlib"
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    if args.config:
        test_config = TestConfig.from_json(args.config)
        audio_path = test_config.audio_path
        hotwords = test_config.target_hotwords
        weights = test_config.weight_sequence
        reference_text = test_config.reference_text
        output_dir = test_config.output_dir
    else:
        if not args.audio:
            print("错误: 必须提供 --audio 参数或 --config 参数")
            sys.exit(1)
        
        audio_path = args.audio
        
        if args.hotwords:
            hotwords = args.hotwords
        else:
            hotwords = get_default_hotwords()
            print(f"使用默认热词列表: {hotwords}")
        
        if args.weights:
            weights = args.weights
        else:
            weights = get_default_weight_sequence("contextual")
            print(f"使用默认权重序列: {weights}")
        
        reference_text = args.reference
        output_dir = args.output
    
    if len(hotwords) < 5:
        print(f"警告: 推荐至少使用5个热词进行有意义的分析，当前只有 {len(hotwords)} 个")
    
    print("\n" + "="*70)
    print("              热词权重对识别概率的量化影响分析框架")
    print("="*70)
    print(f"\n【配置信息】")
    print(f"  音频文件: {audio_path}")
    print(f"  目标热词: {hotwords}")
    print(f"  权重序列: {weights}")
    print(f"  目标识别率: {args.target_accuracy:.0%}")
    print(f"  输出目录: {output_dir}")
    print(f"  设备: {args.device}")
    
    config = Config(
        model_name=args.model,
        device=args.device,
        target_accuracy=args.target_accuracy,
        log_level="INFO"
    )
    
    print("\n【初始化模型...】")
    analyzer = HotwordWeightAnalyzer(config)
    
    print("\n【运行测试...】")
    results = analyzer.run_test(
        audio_path=audio_path,
        target_hotwords=hotwords,
        weight_sequence=weights,
        reference_text=reference_text
    )
    
    print("\n【分析结果...】")
    report = analyzer.analyze_results(
        results=results,
        target_accuracy=args.target_accuracy
    )
    
    print("\n【生成可视化...】")
    os.makedirs(output_dir, exist_ok=True)
    visual_files = analyzer.generate_visualizations(
        report=report,
        output_dir=output_dir,
        use_ascii=args.use_ascii
    )
    
    print("\n【保存报告...】")
    report_path = os.path.join(output_dir, "analysis_report.json")
    analyzer.save_report(report, report_path)
    
    test_config_path = os.path.join(output_dir, "test_config.json")
    TestConfig(
        audio_path=audio_path,
        target_hotwords=hotwords,
        weight_sequence=weights,
        reference_text=reference_text,
        output_dir=output_dir
    ).to_json(test_config_path)
    
    print("\n" + "="*70)
    print("                          分析完成！")
    print("="*70)
    
    analyzer.print_summary(report)
    
    print(f"\n【输出文件】")
    print(f"  分析报告: {report_path}")
    print(f"  测试配置: {test_config_path}")
    for name, path in visual_files.items():
        print(f"  {name}: {path}")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
