"""
简化版 ASR 服务 - 不使用标点和说话人识别
用于解决 "length mismatch between punc and timestamp" 问题
"""
import numpy as np
from funasr import AutoModel
from pathlib import Path
import asyncio
from typing import Dict, Any
import io
import logging
import os
from datetime import datetime
import soundfile as sf
import warnings

class SimpleASRService:
    def __init__(self):
        self.online_model = None
        self.offline_model = None
        self._initialized = False
        
        # 配置日志
        self.logger = self._setup_logger()
        
        # 使用简化的模型配置（不含标点和说话人识别）
        self.online_model_id = "damo/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online"
        self.offline_model_id = "damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
        self.vad_model_id = "damo/speech_fsmn_vad_zh-cn-16k-common-pytorch"
        
        # 设置模型缓存目录
        self.model_cache_dir = Path("models")
        self.model_cache_dir.mkdir(exist_ok=True)
        
        self.logger.info(f"使用简化版 ASR 服务（不含标点和说话人识别）")
        self.logger.info(f"模型缓存目录: {self.model_cache_dir.absolute()}")
    
    def _setup_logger(self) -> logging.Logger:
        """配置日志系统"""
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        logger = logging.getLogger("SimpleASRService")
        logger.setLevel(logging.DEBUG)
        
        if logger.handlers:
            return logger
        
        log_file = log_dir / f"simple_asr_{datetime.now().strftime('%Y%m%d')}.log"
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
    
    async def initialize(self):
        """初始化模型"""
        if self._initialized:
            self.logger.info("模型已初始化，跳过")
            return
        
        try:
            self.logger.info("=" * 50)
            self.logger.info("开始加载简化版模型...")
            self.logger.info("=" * 50)
            
            os.environ['MODELSCOPE_CACHE'] = str(self.model_cache_dir.absolute())
            
            # 加载在线模型
            self.logger.info(f"正在加载在线模型: {self.online_model_id}")
            self.online_model = AutoModel(
                model=self.online_model_id,
                disable_update=True,
                device="cpu"
            )
            self.logger.info("✓ 在线模型加载完成")
            
            # 加载离线模型（只含 VAD，不含标点和说话人识别）
            self.logger.info(f"正在加载离线模型: {self.offline_model_id}")
            self.offline_model = AutoModel(
                model=self.offline_model_id,
                vad_model=self.vad_model_id,
                disable_update=True,
                device="cpu"
            )
            self.logger.info("✓ 离线模型加载完成")
            
            self._initialized = True
            self.logger.info("=" * 50)
            self.logger.info("简化版模型加载完成！")
            self.logger.info("=" * 50)
            
        except Exception as e:
            self.logger.error(f"模型加载失败: {str(e)}", exc_info=True)
            raise
    
    def is_initialized(self) -> bool:
        return self._initialized
    
    async def recognize_realtime(self, audio_data: bytes) -> Dict[str, Any]:
        """实时语音识别"""
        try:
            self.logger.debug(f"收到实时音频数据，大小: {len(audio_data)} 字节")
            
            audio_array = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
            audio_array = audio_array / 32768.0
            
            result = self.online_model.generate(
                input=audio_array,
                cache={},
                is_final=False,
                chunk_size=[0, 10, 5]
            )
            
            text = result[0]["text"] if result else ""
            
            return {
                "status": "success",
                "text": text,
                "is_final": False
            }
            
        except Exception as e:
            self.logger.error(f"实时识别错误: {str(e)}", exc_info=True)
            return {
                "status": "error",
                "error": str(e)
            }
    
    async def recognize_offline(self, file_path: str) -> Dict[str, Any]:
        """离线语音识别（简化版）"""
        try:
            self.logger.info(f"开始离线识别，文件路径: {file_path}")
            
            if not os.path.exists(file_path):
                error_msg = f"文件不存在: {file_path}"
                self.logger.error(error_msg)
                return {"status": "error", "error": error_msg}
            
            file_size = os.path.getsize(file_path)
            self.logger.info(f"文件大小: {file_size} 字节 ({file_size / 1024 / 1024:.2f} MB)")
            
            if file_size == 0:
                return {"status": "error", "error": "文件为空"}
            
            # 验证文件可读性
            try:
                with open(file_path, 'rb') as f:
                    header = f.read(1024)
                    if len(header) == 0:
                        error_msg = "文件无法读取或为空"
                        self.logger.error(error_msg)
                        return {"status": "error", "error": error_msg}
                self.logger.info("文件可读性验证通过")
            except Exception as e:
                error_msg = f"文件读取失败: {str(e)}"
                self.logger.error(error_msg)
                return {"status": "error", "error": error_msg}
            
            # 预处理音频
            self.logger.info("开始音频预处理...")
            processed_file = await self._preprocess_audio(file_path)
            self.logger.info(f"预处理完成，处理后文件: {processed_file}")
            
            # 验证处理后的文件
            if not os.path.exists(processed_file):
                error_msg = f"预处理后文件不存在: {processed_file}"
                self.logger.error(error_msg)
                return {"status": "error", "error": error_msg}
            
            processed_size = os.path.getsize(processed_file)
            self.logger.info(f"处理后文件大小: {processed_size} 字节")
            
            # 执行识别（简化参数）
            self.logger.info("开始执行识别（简化模式）...")
            result = self.offline_model.generate(
                input=processed_file,
                batch_size_s=0,  # 禁用批处理，逐个处理
            )
            
            # 清理临时文件
            if processed_file != file_path and os.path.exists(processed_file):
                try:
                    os.remove(processed_file)
                except:
                    pass
            
            if not result:
                return {"status": "error", "error": "识别失败，未返回结果"}
            
            # 解析结果
            res = result[0]
            full_text = res.get("text", "")
            
            # 提取分段信息（如果有）
            sentences = []
            if "sentence_info" in res:
                self.logger.info(f"检测到 {len(res['sentence_info'])} 个句子")
                for sentence in res["sentence_info"]:
                    sentences.append({
                        "text": sentence.get("text", ""),
                        "speaker": "spk0",  # 简化版不支持说话人识别
                        "start": sentence.get("start", 0),
                        "end": sentence.get("end", 0)
                    })
            elif full_text:
                # 如果没有分段信息，创建一个默认分段
                sentences.append({
                    "text": full_text,
                    "speaker": "spk0",
                    "start": 0,
                    "end": 0
                })
            
            self.logger.info("=" * 80)
            self.logger.info("识别结果汇总（简化模式）")
            self.logger.info("=" * 80)
            self.logger.info(f"总文本长度: {len(full_text)} 字符")
            self.logger.info(f"总句子数: {len(sentences)} 个")
            self.logger.info("-" * 80)
            self.logger.info("完整识别文本:")
            self.logger.info(full_text)
            self.logger.info("-" * 80)
            
            if sentences:
                self.logger.info(f"分段详情 (共 {len(sentences)} 段):")
                for idx, sentence in enumerate(sentences, 1):
                    text = sentence.get('text', '')
                    start = sentence.get('start', 0)
                    end = sentence.get('end', 0)
                    
                    # 格式化时间
                    start_time = f"{int(start/1000/60)}:{int(start/1000%60):02d}"
                    end_time = f"{int(end/1000/60)}:{int(end/1000%60):02d}"
                    
                    self.logger.info(f"  [{idx}] ({start_time}-{end_time}): {text}")
            
            self.logger.info("=" * 80)
            
            return {
                "status": "success",
                "text": full_text,
                "sentences": sentences,
                "speaker_count": 1,
                "note": "简化模式：不含标点和说话人识别"
            }
            
        except Exception as e:
            self.logger.error(f"离线识别错误: {str(e)}", exc_info=True)
            return {
                "status": "error",
                "error": f"识别失败: {str(e)}"
            }
    
    async def _preprocess_audio(self, file_path: str) -> str:
        """预处理音频文件"""
        try:
            file_ext = os.path.splitext(file_path)[1].lower()
            
            if file_ext == '.wav':
                try:
                    data, samplerate = sf.read(file_path)
                    if samplerate == 16000:
                        return file_path
                except:
                    pass
            
            self.logger.info(f"转换音频格式: {file_ext} -> WAV (16kHz)")
            
            data, samplerate = sf.read(file_path)
            
            if len(data.shape) > 1:
                data = np.mean(data, axis=1)
            
            if samplerate != 16000:
                try:
                    import librosa
                    data = librosa.resample(data, orig_sr=samplerate, target_sr=16000)
                    samplerate = 16000
                except ImportError:
                    self.logger.warning("librosa 未安装，跳过重采样")
            
            temp_file = file_path.rsplit('.', 1)[0] + '_temp.wav'
            sf.write(temp_file, data, samplerate, subtype='PCM_16')
            
            return temp_file
            
        except Exception as e:
            self.logger.error(f"音频预处理失败: {str(e)}", exc_info=True)
            return file_path
