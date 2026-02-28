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

class ASRService:
    def __init__(self):
        self.online_model = None
        self.offline_model = None
        self.vad_model = None
        self.punc_model = None
        self.speaker_model = None
        self._initialized = False
        
        # 配置日志
        self.logger = self._setup_logger()
        
        # 使用 ModelScope 在线模型 ID（会自动下载到缓存目录）
        # 模型会下载到 ~/.cache/modelscope/hub/ 或 models/ 目录
        self.online_model_id = "damo/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online"
        self.offline_model_id = "damo/speech_paraformer-large-vad-punc-spk_asr_nat-zh-cn"
        self.vad_model_id = "damo/speech_fsmn_vad_zh-cn-16k-common-pytorch"
        self.punc_model_id = "damo/punc_ct-transformer_zh-cn-common-vabiaodid_realtime-vocab272727"
        self.spk_model_id = "damo/speech_campplus_sv_zh-cn_16k-common"
        
        # 设置模型缓存目录
        self.model_cache_dir = Path("models")
        self.model_cache_dir.mkdir(exist_ok=True)
        
        self.logger.info(f"模型缓存目录: {self.model_cache_dir.absolute()}")
        
    def _setup_logger(self) -> logging.Logger:
        """配置日志系统"""
        # 创建logs目录
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        # 创建logger
        logger = logging.getLogger("ASRService")
        logger.setLevel(logging.DEBUG)
        
        # 避免重复添加handler
        if logger.handlers:
            return logger
        
        # 文件handler - 详细日志
        log_file = log_dir / f"asr_service_{datetime.now().strftime('%Y%m%d')}.log"
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
        )
        file_handler.setFormatter(file_formatter)
        
        # 控制台handler - 简要日志
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(console_formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
        
    async def initialize(self):
        """初始化所有模型 - 从 ModelScope 自动下载"""
        if self._initialized:
            self.logger.info("模型已初始化，跳过")
            return
            
        try:
            self.logger.info("=" * 50)
            self.logger.info("开始加载模型（将从 ModelScope 自动下载）...")
            self.logger.info("=" * 50)
            
            # 设置模型缓存目录
            import os
            os.environ['MODELSCOPE_CACHE'] = str(self.model_cache_dir.absolute())
            self.logger.info(f"模型将缓存到: {self.model_cache_dir.absolute()}")
            
            # 加载在线实时识别模型
            self.logger.info(f"正在加载在线实时识别模型: {self.online_model_id}")
            self.logger.info("首次运行会从 ModelScope 下载模型，请耐心等待...")
            self.online_model = AutoModel(
                model=self.online_model_id,
                disable_update=True,  # 禁用自动更新检查
                device="cpu"  # 使用 CPU，如果有 GPU 可改为 "cuda:0"
            )
            self.logger.info("✓ 在线实时识别模型加载完成")
            
            # 加载离线识别模型（带VAD、标点、说话人识别）
            self.logger.info(f"正在加载离线识别模型: {self.offline_model_id}")
            self.logger.info("同时加载 VAD、标点、说话人识别模型...")
            
            # 尝试加载完整模型（带所有功能）
            try:
                self.offline_model = AutoModel(
                    model=self.offline_model_id,
                    vad_model=self.vad_model_id,
                    punc_model=self.punc_model_id,
                    spk_model=self.spk_model_id,
                    disable_update=True,
                    device="cpu"
                )
                self.logger.info("✓ 离线识别模型加载完成（完整功能）")
            except Exception as e:
                self.logger.warning(f"完整模型加载失败: {e}")
                self.logger.info("尝试加载基础模型（不含标点和说话人识别）...")
                
                # 降级：只加载基础识别和VAD
                try:
                    self.offline_model = AutoModel(
                        model=self.offline_model_id,
                        vad_model=self.vad_model_id,
                        disable_update=True,
                        device="cpu"
                    )
                    self.logger.info("✓ 离线识别模型加载完成（基础功能）")
                except Exception as e2:
                    self.logger.error(f"基础模型加载也失败: {e2}")
                    raise
            
            self._initialized = True
            self.logger.info("=" * 50)
            self.logger.info("所有模型加载完成！")
            self.logger.info(f"模型已缓存到: {self.model_cache_dir.absolute()}")
            self.logger.info("=" * 50)
            
        except Exception as e:
            self.logger.error(f"模型加载失败: {str(e)}", exc_info=True)
            self.logger.error("可能的原因:")
            self.logger.error("  1. 网络连接问题，无法从 ModelScope 下载")
            self.logger.error("  2. 磁盘空间不足")
            self.logger.error("  3. 依赖包版本不兼容")
            raise
        
    def is_initialized(self) -> bool:
        return self._initialized
        
    async def recognize_realtime(self, audio_data: bytes) -> Dict[str, Any]:
        """实时语音识别"""
        try:
            self.logger.debug(f"收到实时音频数据，大小: {len(audio_data)} 字节")
            
            # 将字节数据转换为numpy数组
            audio_array = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
            audio_array = audio_array / 32768.0  # 归一化
            
            self.logger.debug(f"音频数组形状: {audio_array.shape}")
            
            # 执行识别
            result = self.online_model.generate(
                input=audio_array,
                cache={},
                is_final=False,
                chunk_size=[0, 10, 5]
            )
            
            text = result[0]["text"] if result else ""
            self.logger.debug(f"识别结果: {text}")
            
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
        """离线语音识别（带VAD、标点、说话人识别）"""
        try:
            self.logger.info(f"开始离线识别，文件路径: {file_path}")
            
            # 检查文件是否存在
            if not os.path.exists(file_path):
                error_msg = f"文件不存在: {file_path}"
                self.logger.error(error_msg)
                return {
                    "status": "error",
                    "error": error_msg
                }
            
            # 检查文件大小
            file_size = os.path.getsize(file_path)
            self.logger.info(f"文件大小: {file_size} 字节 ({file_size / 1024 / 1024:.2f} MB)")
            
            if file_size == 0:
                error_msg = "文件为空"
                self.logger.error(error_msg)
                return {
                    "status": "error",
                    "error": error_msg
                }
            
            # 检查文件扩展名
            file_ext = os.path.splitext(file_path)[1].lower()
            self.logger.info(f"文件扩展名: {file_ext}")
            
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
            
            # 预处理音频文件（转换为 WAV 格式）
            self.logger.info("开始音频预处理...")
            processed_file = await self._preprocess_audio(file_path)
            self.logger.info(f"预处理完成，处理后文件: {processed_file}")
            
            # 再次验证处理后的文件
            if not os.path.exists(processed_file):
                error_msg = f"预处理后文件不存在: {processed_file}"
                self.logger.error(error_msg)
                return {"status": "error", "error": error_msg}
            
            processed_size = os.path.getsize(processed_file)
            self.logger.info(f"处理后文件大小: {processed_size} 字节")
            
            # 执行识别
            self.logger.info("开始执行识别...")
            
            # 从配置文件读取batch_size
            from config import BATCH_SIZE_S
            
            # 使用更宽松的参数，避免标点和时间戳不匹配问题
            try:
                result = self.offline_model.generate(
                    input=processed_file,
                    batch_size_s=BATCH_SIZE_S,
                    hotword="",  # 不使用热词
                    # 禁用一些可能导致问题的功能
                )
                self.logger.info(f"识别完成（标准模式，batch_size_s={BATCH_SIZE_S}）")
            except Exception as e:
                self.logger.warning(f"标准模式识别失败: {e}")
                self.logger.info("尝试简化模式识别...")
                
                # 尝试不使用批处理
                try:
                    result = self.offline_model.generate(
                        input=processed_file,
                        batch_size_s=0,  # 禁用批处理
                    )
                    self.logger.info("识别完成（简化模式）")
                except Exception as e2:
                    self.logger.error(f"简化模式也失败: {e2}")
                    raise
            
            # 清理临时文件
            if processed_file != file_path and os.path.exists(processed_file):
                try:
                    os.remove(processed_file)
                    self.logger.debug(f"已删除临时文件: {processed_file}")
                except:
                    pass
            
            if not result:
                error_msg = "识别失败，未返回结果"
                self.logger.error(error_msg)
                return {
                    "status": "error",
                    "error": error_msg
                }
            
            # 处理所有识别结果片段（不只是第一个）
            self.logger.info(f"识别返回了 {len(result)} 个结果片段")
            
            # 合并所有片段的结果
            all_text = []
            all_sentences = []
            
            for idx, res in enumerate(result):
                self.logger.debug(f"处理第 {idx + 1} 个片段，结构: {res.keys()}")
                
                # 收集文本
                segment_text = res.get('text', '')
                if segment_text:
                    all_text.append(segment_text)
                    self.logger.info(f"片段 {idx + 1} 文本长度: {len(segment_text)}")
                
                # 提取说话人分段信息
                if "sentence_info" in res:
                    self.logger.info(f"片段 {idx + 1} 检测到 {len(res['sentence_info'])} 个句子")
                    for sentence in res["sentence_info"]:
                        all_sentences.append({
                            "text": sentence.get("text", ""),
                            "speaker": sentence.get("spk", "unknown"),
                            "start": sentence.get("start", 0),
                            "end": sentence.get("end", 0)
                        })
                else:
                    # 如果没有 sentence_info，使用整段文本
                    if segment_text:
                        all_sentences.append({
                            "text": segment_text,
                            "speaker": "spk0",
                            "start": 0,
                            "end": 0
                        })
            
            # 合并所有文本
            full_text = "".join(all_text)
            speaker_count = len(set(s["speaker"] for s in all_sentences)) if all_sentences else 0
            
            self.logger.info("=" * 80)
            self.logger.info("识别结果汇总")
            self.logger.info("=" * 80)
            self.logger.info(f"总文本长度: {len(full_text)} 字符")
            self.logger.info(f"总句子数: {len(all_sentences)} 个")
            self.logger.info(f"说话人数: {speaker_count} 位")
            self.logger.info("-" * 80)
            self.logger.info("完整识别文本:")
            self.logger.info(full_text)
            self.logger.info("-" * 80)
            
            if all_sentences:
                self.logger.info(f"说话人分段详情 (共 {len(all_sentences)} 段):")
                for idx, sentence in enumerate(all_sentences, 1):
                    speaker = sentence.get('speaker', 'unknown')
                    text = sentence.get('text', '')
                    start = sentence.get('start', 0)
                    end = sentence.get('end', 0)
                    
                    # 格式化时间
                    start_time = f"{int(start/1000/60)}:{int(start/1000%60):02d}"
                    end_time = f"{int(end/1000/60)}:{int(end/1000%60):02d}"
                    
                    self.logger.info(f"  [{idx}] {speaker} ({start_time}-{end_time}): {text}")
            
            self.logger.info("=" * 80)
            
            result_data = {
                "status": "success",
                "text": full_text,
                "sentences": all_sentences,
                "speaker_count": speaker_count
            }
            
            return result_data
            
        except Exception as e:
            self.logger.error(f"离线识别错误: {str(e)}", exc_info=True)
            return {
                "status": "error",
                "error": f"识别失败: {str(e)}"
            }
    
    async def _preprocess_audio(self, file_path: str) -> str:
        """预处理音频文件，转换为标准格式"""
        try:
            file_ext = os.path.splitext(file_path)[1].lower()
            
            # 如果已经是 WAV 格式，检查采样率
            if file_ext == '.wav':
                try:
                    data, samplerate = sf.read(file_path)
                    if samplerate == 16000:
                        self.logger.debug("音频已是标准格式，无需转换")
                        return file_path
                except Exception as e:
                    self.logger.warning(f"读取 WAV 文件失败: {e}")
            
            # 需要转换格式
            self.logger.info(f"转换音频格式: {file_ext} -> WAV (16kHz)")
            
            # 读取音频
            data, samplerate = sf.read(file_path)
            self.logger.debug(f"原始采样率: {samplerate}, 声道数: {data.shape}")
            
            # 转换为单声道
            if len(data.shape) > 1:
                data = np.mean(data, axis=1)
                self.logger.debug("已转换为单声道")
            
            # 重采样到 16kHz（如果需要）
            if samplerate != 16000:
                try:
                    import librosa
                    data = librosa.resample(data, orig_sr=samplerate, target_sr=16000)
                    samplerate = 16000
                    self.logger.debug("已重采样到 16kHz")
                except ImportError:
                    self.logger.warning("librosa 未安装，跳过重采样")
            
            # 保存为临时 WAV 文件
            temp_file = file_path.rsplit('.', 1)[0] + '_temp.wav'
            sf.write(temp_file, data, samplerate, subtype='PCM_16')
            self.logger.info(f"已保存临时文件: {temp_file}")
            
            return temp_file
            
        except Exception as e:
            self.logger.error(f"音频预处理失败: {str(e)}", exc_info=True)
            # 如果预处理失败，返回原文件
            return file_path
