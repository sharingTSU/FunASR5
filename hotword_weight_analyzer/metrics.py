#!/usr/bin/env python3
# -*- encoding: utf-8 -*-

import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass


@dataclass
class MatchResult:
    hotword: str
    is_exact_match: bool
    is_partial_match: bool
    matched_text: Optional[str]
    match_position: Optional[Tuple[int, int]]


class RecognitionRateCalculator:
    def __init__(self, target_hotwords: List[str], case_sensitive: bool = False):
        self.target_hotwords = target_hotwords
        self.case_sensitive = case_sensitive
        
        if not case_sensitive:
            self.target_hotwords_lower = [hw.lower() for hw in target_hotwords]
        else:
            self.target_hotwords_lower = target_hotwords
        
        self._validate_hotwords()
        
    def _validate_hotwords(self):
        if not self.target_hotwords:
            raise ValueError("Target hotwords list cannot be empty")
        
        for hw in self.target_hotwords:
            if not hw or not hw.strip():
                raise ValueError("Hotword cannot be empty or whitespace")
    
    def calculate(
        self, 
        recognized_text: str,
        reference_text: Optional[str] = None
    ) -> Dict[str, Any]:
        text = recognized_text if self.case_sensitive else recognized_text.lower()
        
        exact_matches = []
        partial_matches = []
        detected_hotwords = []
        missed_hotwords = []
        false_positives = []
        
        match_results = []
        
        for i, hotword in enumerate(self.target_hotwords):
            hw_lower = self.target_hotwords_lower[i]
            
            exact_match = self._check_exact_match(text, hw_lower)
            
            if exact_match:
                exact_matches.append(hotword)
                detected_hotwords.append(hotword)
                match_results.append(MatchResult(
                    hotword=hotword,
                    is_exact_match=True,
                    is_partial_match=False,
                    matched_text=hotword,
                    match_position=exact_match
                ))
            else:
                partial_match = self._check_partial_match(text, hw_lower)
                
                if partial_match:
                    partial_matches.append(hotword)
                    detected_hotwords.append(hotword)
                    match_results.append(MatchResult(
                        hotword=hotword,
                        is_exact_match=False,
                        is_partial_match=True,
                        matched_text=partial_match[2],
                        match_position=(partial_match[0], partial_match[1])
                    ))
                else:
                    missed_hotwords.append(hotword)
                    match_results.append(MatchResult(
                        hotword=hotword,
                        is_exact_match=False,
                        is_partial_match=False,
                        matched_text=None,
                        match_position=None
                    ))
        
        false_positives = self._find_false_positives(
            recognized_text, 
            detected_hotwords,
            reference_text
        )
        
        total = len(self.target_hotwords)
        exact_match_count = len(exact_matches)
        partial_match_count = len(partial_matches)
        
        exact_match_rate = exact_match_count / total if total > 0 else 0.0
        partial_match_rate = (exact_match_count + partial_match_count) / total if total > 0 else 0.0
        
        return {
            "exact_match_rate": exact_match_rate,
            "partial_match_rate": partial_match_rate,
            "exact_match_count": exact_match_count,
            "partial_match_count": partial_match_count,
            "total_hotwords": total,
            "detected_hotwords": detected_hotwords,
            "missed_hotwords": missed_hotwords,
            "false_positives": false_positives,
            "match_results": match_results
        }
    
    def _check_exact_match(self, text: str, hotword: str) -> Optional[Tuple[int, int]]:
        pattern = rf'{re.escape(hotword)}'
        match = re.search(pattern, text)
        if match:
            return (match.start(), match.end())
        return None
    
    def _check_partial_match(
        self, 
        text: str, 
        hotword: str
    ) -> Optional[Tuple[int, int, str]]:
        if len(hotword) <= 2:
            return None
            
        min_match_length = max(2, len(hotword) // 2)
        
        for i in range(len(hotword) - min_match_length + 1):
            for j in range(i + min_match_length, len(hotword) + 1):
                substring = hotword[i:j]
                if len(substring) >= min_match_length:
                    match = re.search(re.escape(substring), text)
                    if match:
                        return (match.start(), match.end(), substring)
        
        return None
    
    def _find_false_positives(
        self,
        recognized_text: str,
        detected_hotwords: List[str],
        reference_text: Optional[str] = None
    ) -> List[str]:
        false_positives = []
        
        if reference_text is None:
            return false_positives
            
        ref_text = reference_text if self.case_sensitive else reference_text.lower()
        rec_text = recognized_text if self.case_sensitive else recognized_text.lower()
        
        ref_words = set(self._split_words(ref_text))
        rec_words = set(self._split_words(rec_text))
        
        for word in rec_words:
            if word and len(word) >= 2:
                is_false_positive = True
                
                for hw in detected_hotwords:
                    hw_lower = hw.lower() if not self.case_sensitive else hw
                    if word == hw_lower or hw_lower in word or word in hw_lower:
                        is_false_positive = False
                        break
                
                if is_false_positive and word not in ref_words:
                    false_positives.append(word)
        
        return false_positives
    
    def _split_words(self, text: str) -> List[str]:
        chinese_chars = re.findall(r'[\u4e00-\u9fff]', text)
        english_words = re.findall(r'[a-zA-Z]+', text)
        numbers = re.findall(r'\d+', text)
        
        return chinese_chars + english_words + numbers
    
    def calculate_cer(
        self, 
        recognized_text: str, 
        reference_text: str
    ) -> float:
        r = list(reference_text)
        h = list(recognized_text)
        
        d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
        
        for i in range(len(r) + 1):
            d[i][0] = i
        for j in range(len(h) + 1):
            d[0][j] = j
        
        for i in range(1, len(r) + 1):
            for j in range(1, len(h) + 1):
                if r[i - 1] == h[j - 1]:
                    d[i][j] = d[i - 1][j - 1]
                else:
                    d[i][j] = min(
                        d[i - 1][j] + 1,
                        d[i][j - 1] + 1,
                        d[i - 1][j - 1] + 1
                    )
        
        cer = d[len(r)][len(h)] / len(r) if len(r) > 0 else 1.0
        return cer
    
    def calculate_wer(
        self,
        recognized_text: str,
        reference_text: str
    ) -> float:
        r = self._tokenize(reference_text)
        h = self._tokenize(recognized_text)
        
        d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
        
        for i in range(len(r) + 1):
            d[i][0] = i
        for j in range(len(h) + 1):
            d[0][j] = j
        
        for i in range(1, len(r) + 1):
            for j in range(1, len(h) + 1):
                if r[i - 1] == h[j - 1]:
                    d[i][j] = d[i - 1][j - 1]
                else:
                    d[i][j] = min(
                        d[i - 1][j] + 1,
                        d[i][j - 1] + 1,
                        d[i - 1][j - 1] + 1
                    )
        
        wer = d[len(r)][len(h)] / len(r) if len(r) > 0 else 1.0
        return wer
    
    def _tokenize(self, text: str) -> List[str]:
        chinese = re.findall(r'[\u4e00-\u9fff]', text)
        others = re.findall(r'[a-zA-Z0-9]+', text)
        return chinese + others


class MetricsAggregator:
    def __init__(self):
        self.results: List[Dict[str, Any]] = []
        
    def add_result(self, result: Dict[str, Any]):
        self.results.append(result)
        
    def aggregate(self) -> Dict[str, Any]:
        if not self.results:
            return {}
        
        exact_rates = [r["exact_match_rate"] for r in self.results]
        partial_rates = [r["partial_match_rate"] for r in self.results]
        
        return {
            "mean_exact_match_rate": sum(exact_rates) / len(exact_rates),
            "mean_partial_match_rate": sum(partial_rates) / len(partial_rates),
            "std_exact_match_rate": self._std(exact_rates),
            "std_partial_match_rate": self._std(partial_rates),
            "min_exact_match_rate": min(exact_rates),
            "max_exact_match_rate": max(exact_rates),
            "min_partial_match_rate": min(partial_rates),
            "max_partial_match_rate": max(partial_rates),
            "total_samples": len(self.results)
        }
    
    def _std(self, values: List[float]) -> float:
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
        return variance ** 0.5
