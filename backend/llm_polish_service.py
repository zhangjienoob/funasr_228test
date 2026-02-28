"""
LLM 文本润色服务
使用智谱AI GLM-4-Flash 模型对 ASR 识别结果进行润色、纠错
"""
from zhipuai import ZhipuAI
import logging
from typing import Dict, Any, Optional
from datetime import datetime
from pathlib import Path


class LLMPolishService:
    def __init__(self, api_key: str, model: str = "glm-4-flash"):
        self.api_key = api_key
        self.model = model
        self.client = ZhipuAI(api_key=api_key)
        self.logger = self._setup_logger()
        
        self.logger.info(f"初始化 LLM 润色服务 (模型: {self.model})")
        self.logger.info(f"使用智谱AI官方SDK")
    
    def _setup_logger(self) -> logging.Logger:
        """配置日志系统"""
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        logger = logging.getLogger("LLMPolishService")
        logger.setLevel(logging.DEBUG)
        
        if logger.handlers:
            return logger
        
        log_file = log_dir / f"llm_polish_{datetime.now().strftime('%Y%m%d')}.log"
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
        )
        file_handler.setFormatter(file_formatter)
        
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(console_formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
    
    def _build_prompt(self, asr_text: str) -> str:
        """构建润色提示词"""
        prompt = f"""你是一个专业的文本编辑助手。你的任务是接收一段由语音识别（ASR）生成的文本，该文本可能包含以下错误：

1. 同音字/同音词错误（如"在"和"再"，"做"和"作"）
2. 断句错误，缺少标点符号
3. 口语化表达、重复词、无意义的语气词（如"嗯..."、"那个..."、"然后..."\"）
4. 因语速过快导致的漏字、多字

请严格按照以下规则处理：

【智能去重与合并】这是核心要求。请仔细识别说话人的“自我修正”或“假起步”现象。如果说话人为了补充细节而重复前面的词语（例如：“我来自金山办公，金山办公私有云团队”），请务必将它们合并为最完整的表述（即：“我来自金山办公私有云团队”），直接删除前面重复的短语。同时，删除因口吃导致的简单重复（如“这个这个”）。


【纠错与净化】修正所有同音字错误（如“在/再”、“做/作”），特别是人名、地名等专有名词；彻底删除无意义的口头禅和填充词（如“嗯、呃、那个、然后、就是说”）。


【标点与分段】根据语义逻辑添加正确的中文标点符号，并将口语化的短句整合成规范的长句。请根据内容的主题变化进行合理的段落划分，避免全文只有一段。


【输出限制】处理过程中必须严格保留原意，严禁扩写或臆测未提及的内容。请直接输出润色后的最终文本，不要包含任何“好的”、“以下是润色结果”等前缀或解释性文字。

待润色文本：
{asr_text}"""
        
        return prompt
    
    def polish_text(self, asr_text: str, max_tokens: int = 4096, temperature: float = 0.7) -> Dict[str, Any]:
        """
        使用智谱AI GLM-4-Flash 模型润色文本
        
        Args:
            asr_text: ASR 识别的原始文本
            max_tokens: 最大生成 token 数
            temperature: 温度参数（0-1，越低越确定）
        
        Returns:
            包含润色结果的字典
        """
        if not asr_text or not asr_text.strip():
            self.logger.warning("输入文本为空，跳过润色")
            return {
                "status": "skipped",
                "original_text": asr_text,
                "polished_text": asr_text,
                "message": "输入文本为空"
            }
        
        self.logger.info("=" * 80)
        self.logger.info("开始文本润色")
        self.logger.info("=" * 80)
        self.logger.info(f"原始文本长度: {len(asr_text)} 字符")
        self.logger.debug(f"原始文本: {asr_text[:200]}...")
        
        try:
            # 构建提示词
            prompt = self._build_prompt(asr_text)
            
            self.logger.info(f"发送请求到智谱AI API...")
            self.logger.debug(f"Model: {self.model}")
            self.logger.debug(f"Max tokens: {max_tokens}, Temperature: {temperature}")
            
            # 使用智谱AI SDK 调用
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            self.logger.info(f"收到响应")
            
            # 提取润色后的文本
            if response.choices and len(response.choices) > 0:
                polished_text = response.choices[0].message.content.strip()
                
                self.logger.info("✓ 文本润色成功")
                self.logger.info(f"润色后文本长度: {len(polished_text)} 字符")
                self.logger.debug(f"润色后文本: {polished_text[:200]}...")
                
                # 记录使用情况
                usage = response.usage
                if usage:
                    self.logger.info(f"Token 使用情况:")
                    self.logger.info(f"  输入: {usage.prompt_tokens} tokens")
                    self.logger.info(f"  输出: {usage.completion_tokens} tokens")
                    self.logger.info(f"  总计: {usage.total_tokens} tokens")
                
                self.logger.info("=" * 80)
                
                return {
                    "status": "success",
                    "original_text": asr_text,
                    "polished_text": polished_text,
                    "usage": {
                        "prompt_tokens": usage.prompt_tokens if usage else 0,
                        "completion_tokens": usage.completion_tokens if usage else 0,
                        "total_tokens": usage.total_tokens if usage else 0
                    },
                    "model": self.model
                }
            else:
                self.logger.error(f"响应格式错误: 没有返回内容")
                return {
                    "status": "error",
                    "original_text": asr_text,
                    "polished_text": asr_text,
                    "error": "响应格式错误"
                }
        
        except Exception as e:
            error_msg = f"润色失败: {str(e)}"
            self.logger.error(error_msg, exc_info=True)
            return {
                "status": "error",
                "original_text": asr_text,
                "polished_text": asr_text,
                "error": error_msg
            }
    
    def polish_sentences(self, sentences: list) -> list:
        """
        对句子列表进行润色（保留说话人信息）
        
        Args:
            sentences: 句子列表，每个句子包含 text, speaker, start, end
        
        Returns:
            润色后的句子列表
        """
        if not sentences:
            return sentences
        
        self.logger.info(f"开始润色 {len(sentences)} 个句子片段...")
        
        polished_sentences = []
        
        for idx, sentence in enumerate(sentences):
            text = sentence.get('text', '')
            
            if not text or not text.strip():
                polished_sentences.append(sentence)
                continue
            
            self.logger.debug(f"润色片段 {idx + 1}/{len(sentences)}: {text[:50]}...")
            
            # 润色单个句子
            result = self.polish_text(text, max_tokens=2048, temperature=0.7)
            
            if result['status'] == 'success':
                # 创建新的句子对象，保留原有信息
                polished_sentence = sentence.copy()
                polished_sentence['text'] = result['polished_text']
                polished_sentence['text_original'] = text  # 保留原始文本
                polished_sentences.append(polished_sentence)
            else:
                # 润色失败，保留原文
                self.logger.warning(f"片段 {idx + 1} 润色失败，保留原文")
                polished_sentences.append(sentence)
        
        self.logger.info(f"✓ 完成 {len(polished_sentences)} 个句子片段的润色")
        
        return polished_sentences


# 测试代码
if __name__ == "__main__":
    # 测试示例
    test_api_key = "XXX"  # 替换为实际的智谱AI API Key
    
    service = LLMPolishService(api_key=test_api_key, model="glm-4-flash")
    
    # 测试文本
    test_text = "呃...我今天下午要去那个图书馆看书嗯然后再去吃个饭就回家了那个地方挺远的在市中心那边"
    
    print("=" * 80)
    print("测试 LLM 文本润色服务（智谱AI GLM-4-Flash）")
    print("=" * 80)
    print(f"\n原始文本:\n{test_text}\n")
    
    result = service.polish_text(test_text)
    
    if result['status'] == 'success':
        print(f"润色后文本:\n{result['polished_text']}\n")
        print("✓ 测试成功")
    else:
        print(f"✗ 测试失败: {result.get('error', '未知错误')}")
    
    print("=" * 80)
