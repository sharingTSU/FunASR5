#!/usr/bin/env python3
# -*- encoding: utf-8 -*-

import os
import json
import logging
import time
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, field
from pathlib import Path

import torch
import numpy as np

from funasr.auto.auto_model import AutoModel

try:
    from .metrics import RecognitionRateCalculator
    from .visualization import Visualizer, RegressionAnalyzer
    from .config import Config
except ImportError:
    from metrics import RecognitionRateCalculator
    from visualization import Visualizer, RegressionAnalyzer
    from config import Config


@dataclass
class TestResult:
    weight: float
    recognized_text: str
    exact_match_rate: float
    partial_match_rate: float
    detected_hotwords: List[str]
    missed_hotwords: List[str]
    false_positives: List[str]
    inference_time: float
    confidence_scores: Dict[str, float] = field(default_factory=dict)


@dataclass
class AnalysisReport:
    weight_sequence: List[float]
    results: List[TestResult]
    regression_model: Dict[str, Any]
    optimal_weight: Optional[float]
    target_accuracy: float
    false_positive_analysis: Dict[str, Any]
    summary: Dict[str, Any]


class HotwordWeightAnalyzer:
    def __init__(self, config: Config):
        self.config = config
        self.logger = self._setup_logger()
        self.model = None
        self._init_model()
        
    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger(__name__)
        logger.setLevel(self.config.log_level)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            
            if self.config.log_file:
                file_handler = logging.FileHandler(self.config.log_file)
                file_handler.setFormatter(formatter)
                logger.addHandler(file_handler)
                
        return logger
    
    def _init_model(self):
        self.logger.info(f"Initializing ASR model: {self.config.model_name}")
        
        model_kwargs = {
            "model": self.config.model_name,
            "device": self.config.device,
            "ncpu": self.config.ncpu,
            "log_level": self.config.log_level,
        }
        
        if self.config.vad_model:
            model_kwargs["vad_model"] = self.config.vad_model
        if self.config.punc_model:
            model_kwargs["punc_model"] = self.config.punc_model
            
        self.model = AutoModel(**model_kwargs)
        self.logger.info("Model initialized successfully")
    
    def _recognize_with_weight(
        self, 
        audio_path: str, 
        hotwords: List[str], 
        weight: float
    ) -> Tuple[str, float]:
        start_time = time.perf_counter()
        
        hotword_str = " ".join(hotwords)
        self.logger.debug(f"Recognizing with weight: {weight}, hotwords: {hotwords}")
        
        try:
            results = self.model.generate(
                input=audio_path,
                hotword=hotword_str,
                clas_scale=weight,
            )
            
            inference_time = time.perf_counter() - start_time
            
            if results and len(results) > 0:
                recognized_text = results[0].get("text", "")
            else:
                recognized_text = ""
                
            return recognized_text, inference_time
            
        except Exception as e:
            self.logger.error(f"Recognition error with weight {weight}: {e}")
            inference_time = time.perf_counter() - start_time
            return "", inference_time
    
    def run_test(
        self,
        audio_path: str,
        target_hotwords: List[str],
        weight_sequence: List[float],
        reference_text: Optional[str] = None
    ) -> List[TestResult]:
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
            
        if len(target_hotwords) < 5:
            self.logger.warning(
                f"Recommended to have at least 5 hotwords for meaningful analysis. "
                f"Currently have {len(target_hotwords)}"
            )
            
        self.logger.info(f"Starting weight analysis test...")
        self.logger.info(f"Audio: {audio_path}")
        self.logger.info(f"Target hotwords: {target_hotwords}")
        self.logger.info(f"Weight sequence: {weight_sequence}")
        
        results = []
        calculator = RecognitionRateCalculator(target_hotwords)
        
        for weight in sorted(weight_sequence):
            self.logger.info(f"\n{'='*50}")
            self.logger.info(f"Testing weight: {weight}")
            
            recognized_text, inference_time = self._recognize_with_weight(
                audio_path, target_hotwords, weight
            )
            
            self.logger.info(f"Recognized text: {recognized_text}")
            
            metrics = calculator.calculate(recognized_text, reference_text)
            
            result = TestResult(
                weight=weight,
                recognized_text=recognized_text,
                exact_match_rate=metrics["exact_match_rate"],
                partial_match_rate=metrics["partial_match_rate"],
                detected_hotwords=metrics["detected_hotwords"],
                missed_hotwords=metrics["missed_hotwords"],
                false_positives=metrics["false_positives"],
                inference_time=inference_time,
                confidence_scores={}
            )
            
            results.append(result)
            
            self.logger.info(f"Exact match rate: {result.exact_match_rate:.2%}")
            self.logger.info(f"Partial match rate: {result.partial_match_rate:.2%}")
            self.logger.info(f"Detected: {result.detected_hotwords}")
            self.logger.info(f"Missed: {result.missed_hotwords}")
            self.logger.info(f"False positives: {result.false_positives}")
            self.logger.info(f"Inference time: {result.inference_time:.3f}s")
            
        self.logger.info(f"\n{'='*50}")
        self.logger.info("Test completed!")
        
        return results
    
    def analyze_results(
        self, 
        results: List[TestResult],
        target_accuracy: float = 0.95
    ) -> AnalysisReport:
        self.logger.info(f"Analyzing results with target accuracy: {target_accuracy:.0%}")
        
        weights = [r.weight for r in results]
        exact_rates = [r.exact_match_rate for r in results]
        partial_rates = [r.partial_match_rate for r in results]
        
        regression = RegressionAnalyzer()
        regression_model = regression.fit(weights, exact_rates)
        
        optimal_weight = None
        try:
            optimal_weight = regression.find_optimal_weight(
                target_accuracy, 
                min(weights), 
                max(weights)
            )
        except Exception as e:
            self.logger.warning(f"Could not find optimal weight: {e}")
        
        fp_analysis = self._analyze_false_positives(results)
        
        summary = {
            "total_tests": len(results),
            "weight_range": [min(weights), max(weights)],
            "best_exact_match": max(exact_rates),
            "best_partial_match": max(partial_rates),
            "weight_at_best_exact": weights[exact_rates.index(max(exact_rates))],
            "average_inference_time": np.mean([r.inference_time for r in results]),
        }
        
        report = AnalysisReport(
            weight_sequence=weights,
            results=results,
            regression_model=regression_model,
            optimal_weight=optimal_weight,
            target_accuracy=target_accuracy,
            false_positive_analysis=fp_analysis,
            summary=summary
        )
        
        return report
    
    def _analyze_false_positives(self, results: List[TestResult]) -> Dict[str, Any]:
        fp_by_weight = {}
        fp_counts = {}
        
        for result in results:
            weight = result.weight
            fp_list = result.false_positives
            
            fp_by_weight[weight] = {
                "count": len(fp_list),
                "words": fp_list
            }
            
            for fp in fp_list:
                if fp not in fp_counts:
                    fp_counts[fp] = {"count": 0, "weights": []}
                fp_counts[fp]["count"] += 1
                fp_counts[fp]["weights"].append(weight)
        
        trend = self._analyze_fp_trend(results)
        
        return {
            "by_weight": fp_by_weight,
            "frequent_false_positives": fp_counts,
            "trend": trend
        }
    
    def _analyze_fp_trend(self, results: List[TestResult]) -> Dict[str, Any]:
        sorted_results = sorted(results, key=lambda x: x.weight)
        
        weights = [r.weight for r in sorted_results]
        fp_counts = [len(r.false_positives) for r in sorted_results]
        
        if len(weights) < 2:
            return {
                "correlation": 0.0,
                "trend": "insufficient_data",
                "description": "Not enough data points to determine trend"
            }
        
        correlation = np.corrcoef(weights, fp_counts)[0, 1] if len(weights) > 1 else 0.0
        
        if np.isnan(correlation):
            correlation = 0.0
            
        if correlation > 0.5:
            trend = "positive"
            description = "False positives increase as weight increases"
        elif correlation < -0.5:
            trend = "negative"
            description = "False positives decrease as weight increases"
        else:
            trend = "no_correlation"
            description = "No clear correlation between weight and false positives"
            
        return {
            "correlation": float(correlation),
            "trend": trend,
            "description": description
        }
    
    def generate_visualizations(
        self,
        report: AnalysisReport,
        output_dir: str,
        use_ascii: bool = False
    ) -> Dict[str, str]:
        self.logger.info(f"Generating visualizations in: {output_dir}")
        
        os.makedirs(output_dir, exist_ok=True)
        
        visualizer = Visualizer()
        output_files = {}
        
        weights = [r.weight for r in report.results]
        exact_rates = [r.exact_match_rate for r in report.results]
        partial_rates = [r.partial_match_rate for r in report.results]
        
        if use_ascii:
            ascii_chart = visualizer.plot_ascii(weights, exact_rates, "Weight", "Exact Match Rate")
            ascii_file = os.path.join(output_dir, "weight_vs_rate_ascii.txt")
            with open(ascii_file, 'w') as f:
                f.write(ascii_chart)
            output_files["ascii_chart"] = ascii_file
            self.logger.info(f"ASCII chart saved to: {ascii_file}")
        else:
            try:
                png_file = os.path.join(output_dir, "weight_vs_rate.png")
                visualizer.plot_matplotlib(
                    weights, exact_rates, partial_rates,
                    title="Weight vs Recognition Rate",
                    save_path=png_file
                )
                output_files["matplotlib_chart"] = png_file
                self.logger.info(f"Matplotlib chart saved to: {png_file}")
                
                regression_plot_file = os.path.join(output_dir, "regression_analysis.png")
                visualizer.plot_regression(
                    weights, exact_rates, report.regression_model,
                    title="Regression Analysis",
                    save_path=regression_plot_file
                )
                output_files["regression_plot"] = regression_plot_file
                
            except ImportError:
                self.logger.warning("Matplotlib not available, falling back to ASCII")
                ascii_chart = visualizer.plot_ascii(weights, exact_rates, "Weight", "Exact Match Rate")
                ascii_file = os.path.join(output_dir, "weight_vs_rate_ascii.txt")
                with open(ascii_file, 'w') as f:
                    f.write(ascii_chart)
                output_files["ascii_chart"] = ascii_file
        
        return output_files
    
    def save_report(self, report: AnalysisReport, output_path: str):
        self.logger.info(f"Saving report to: {output_path}")
        
        report_dict = {
            "summary": report.summary,
            "target_accuracy": report.target_accuracy,
            "optimal_weight": report.optimal_weight,
            "regression_model": {
                "type": report.regression_model.get("type"),
                "formula": report.regression_model.get("formula"),
                "r_squared": report.regression_model.get("r_squared"),
                "parameters": report.regression_model.get("parameters", {})
            },
            "false_positive_analysis": report.false_positive_analysis,
            "detailed_results": [
                {
                    "weight": r.weight,
                    "recognized_text": r.recognized_text,
                    "exact_match_rate": r.exact_match_rate,
                    "partial_match_rate": r.partial_match_rate,
                    "detected_hotwords": r.detected_hotwords,
                    "missed_hotwords": r.missed_hotwords,
                    "false_positives": r.false_positives,
                    "inference_time": r.inference_time
                }
                for r in report.results
            ]
        }
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report_dict, f, ensure_ascii=False, indent=2)
            
        self.logger.info(f"Report saved successfully")
        
    def print_summary(self, report: AnalysisReport):
        print("\n" + "="*70)
        print("                    HOTWORD WEIGHT ANALYSIS REPORT")
        print("="*70)
        
        print("\n【Summary】")
        print(f"  Total tests: {report.summary['total_tests']}")
        print(f"  Weight range: [{report.summary['weight_range'][0]}, {report.summary['weight_range'][1]}]")
        print(f"  Best exact match rate: {report.summary['best_exact_match']:.2%}")
        print(f"  Best partial match rate: {report.summary['best_partial_match']:.2%}")
        print(f"  Weight at best exact match: {report.summary['weight_at_best_exact']}")
        print(f"  Average inference time: {report.summary['average_inference_time']:.3f}s")
        
        print("\n【Optimal Weight Recommendation】")
        if report.optimal_weight is not None:
            print(f"  Target accuracy: {report.target_accuracy:.0%}")
            print(f"  Recommended minimum weight: {report.optimal_weight:.2f}")
        else:
            print(f"  Could not find weight that achieves {report.target_accuracy:.0%} accuracy")
            print(f"  Best achieved: {report.summary['best_exact_match']:.2%} at weight {report.summary['weight_at_best_exact']}")
        
        print("\n【Regression Model】")
        print(f"  Model type: {report.regression_model.get('type', 'N/A')}")
        print(f"  Formula: {report.regression_model.get('formula', 'N/A')}")
        print(f"  R-squared: {report.regression_model.get('r_squared', 'N/A'):.4f}")
        
        print("\n【False Positive Analysis】")
        fp_trend = report.false_positive_analysis.get('trend', {})
        print(f"  Correlation: {fp_trend.get('correlation', 'N/A'):.4f}")
        print(f"  Trend: {fp_trend.get('description', 'N/A')}")
        
        frequent_fp = report.false_positive_analysis.get('frequent_false_positives', {})
        if frequent_fp:
            print("\n  Frequent false positives:")
            for fp, info in sorted(frequent_fp.items(), key=lambda x: x[1]['count'], reverse=True)[:5]:
                print(f"    - '{fp}': {info['count']} times at weights {info['weights']}")
        
        print("\n【Detailed Results】")
        print("-"*70)
        print(f"{'Weight':<12} {'Exact Rate':<12} {'Partial Rate':<12} {'FP Count':<10} {'Time(s)':<10}")
        print("-"*70)
        for r in report.results:
            print(f"{r.weight:<12.2f} {r.exact_match_rate:<12.2%} {r.partial_match_rate:<12.2%} "
                  f"{len(r.false_positives):<10} {r.inference_time:<10.3f}")
        
        print("\n" + "="*70)
