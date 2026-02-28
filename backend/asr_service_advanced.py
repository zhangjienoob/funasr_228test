"""
高级 ASR 服务 - 使用独立的说话人分离和文档分段模型
流程：
1. 说话人分离（Speaker Diarization）- 使用 damo/speech_campplus_speaker-diarization_common
2. 语音识别 - 使用 damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch
3. 标点符号添加 - 使用 damo/punc_ct-transformer_zh-cn-common-vocab272727-pytorch
4. 文档分段 - 使用 damo/nlp_bert_document-segmentation_chinese-base
5. LLM 润色 - 使用 GLM-5 模型进行文本润色和纠错
6. 结果整合
"""
import numpy as np
from funasr import AutoModel
from modelscope.pipelines import pipeline
from pathlib import Path
import asyncio
from typing import Dict, Any, List, Optional
import logging
import os
from datetime import datetime
import soundfile as sf
import json

class AdvancedASRService:
    def __init__(self, enable_llm_polish: bool = False, llm_api_key: Optional[str] = None):
        self.asr_model = None
        self.diarization_pipeline = None
        self.segmentation_model = None
        self.punc_model = None
        self.llm_polish_service = None  # 只在这里初始化一次
        self.meeting_summary_service = None  # 会议纪要服务
        self._initialized = False
        
        # 配置日志
        self.logger = self._setup_logger()
        
        # 设备配置
        self.device = self._setup_device()
        
        # 模型配置
        self.asr_model_id = "damo/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404"
        self.diarization_model_id = "damo/speech_campplus_speaker-diarization_common"
        self.segmentation_model_id = "damo/nlp_bert_document-segmentation_chinese-base"
        self.punc_model_id = "damo/punc_ct-transformer_zh-cn-common-vocab272727-pytorch"
        
        # 热词配置
        self.hotwords = []
        self.hotword_weight = 20
        self._load_hotwords()
        
        # LLM 润色配置
        self.enable_llm_polish = enable_llm_polish
        # 不要在这里再次设置 self.llm_polish_service = None，会覆盖后面的初始化
        
        if enable_llm_polish and llm_api_key:
            # 检查 API Key 是否有效
            if llm_api_key == "XXX" or not llm_api_key.strip():
                self.logger.warning("⚠ LLM 润色服务未启用: API Key 未配置")
                self.logger.warning("  请在 backend/config.py 中配置 LLM_API_KEY")
                self.enable_llm_polish = False
            else:
                try:
                    from llm_polish_service import LLMPolishService
                    from config import LLM_MODEL
                    self.llm_polish_service = LLMPolishService(
                        api_key=llm_api_key,
                        model=LLM_MODEL
                    )
                    self.logger.info("✓ LLM 润色服务已启用（智谱AI GLM-4-Flash）")
                    self.logger.info(f"  模型: {LLM_MODEL}")
                    self.logger.info(f"  服务对象: {self.llm_polish_service}")
                except ImportError as e:
                    self.logger.error(f"✗ LLM 润色服务初始化失败: 缺少依赖")
                    self.logger.error(f"  请运行: pip install zhipuai>=2.0.0")
                    self.logger.error(f"  错误详情: {e}")
                    self.enable_llm_polish = False
                    self.llm_polish_service = None
                except Exception as e:
                    self.logger.error(f"✗ LLM 润色服务初始化失败: {e}")
                    self.logger.error(f"  错误详情: ", exc_info=True)
                    self.enable_llm_polish = False
                    self.llm_polish_service = None
        elif enable_llm_polish and not llm_api_key:
            self.logger.warning("⚠ LLM 润色服务未启用: API Key 未提供")
            self.enable_llm_polish = False
        else:
            self.logger.info("LLM 润色服务已禁用（配置中未启用）")
        
        # 初始化会议纪要服务
        try:
            from config import MEETING_SUMMARY_ENABLED
            if MEETING_SUMMARY_ENABLED and llm_api_key and llm_api_key != "XXX":
                from meeting_summary_service import MeetingSummaryService
                from config import LLM_MODEL
                self.meeting_summary_service = MeetingSummaryService(
                    api_key=llm_api_key,
                    model=LLM_MODEL
                )
                self.logger.info("✓ 会议纪要生成服务已启用")
            else:
                self.logger.info("会议纪要生成服务已禁用")
        except Exception as e:
            self.logger.warning(f"会议纪要服务初始化失败: {e}")
            self.meeting_summary_service = None
        
        # 设置模型缓存目录
        self.model_cache_dir = Path("models")
        self.model_cache_dir.mkdir(exist_ok=True)
        
        self.logger.info("使用高级 ASR 服务（独立说话人分离 + 文档分段 + LLM润色）")
        self.logger.info(f"模型缓存目录: {self.model_cache_dir.absolute()}")
        self.logger.info(f"LLM 润色: {'启用' if self.enable_llm_polish else '禁用'}")
        self.logger.info(f"热词数量: {len(self.hotwords)} 个")
        if self.hotwords:
            self.logger.info(f"热词权重: {self.hotword_weight}")
            self.logger.info(f"热词示例: {', '.join(self.hotwords[:5])}{'...' if len(self.hotwords) > 5 else ''}")
    
    def _load_hotwords(self):
        """加载热词配置"""
        try:
            from config import HOTWORDS, HOTWORD_WEIGHT
            self.hotwords = HOTWORDS if HOTWORDS else []
            self.hotword_weight = HOTWORD_WEIGHT if HOTWORD_WEIGHT else 20
            
            if self.hotwords:
                self.logger.info(f"✓ 已加载 {len(self.hotwords)} 个热词")
            else:
                self.logger.info("未配置热词")
        except ImportError:
            self.logger.warning("配置文件中未找到热词配置")
            self.hotwords = []
            self.hotword_weight = 20
    
    def _setup_logger(self) -> logging.Logger:
        """配置日志系统"""
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        logger = logging.getLogger("AdvancedASRService")
        logger.setLevel(logging.DEBUG)
        
        if logger.handlers:
            return logger
        
        log_file = log_dir / f"advanced_asr_{datetime.now().strftime('%Y%m%d')}.log"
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
    
    def _setup_device(self) -> str:
        """配置计算设备（CPU 或 GPU）"""
        try:
            from config import DEVICE, AUTO_DEVICE
            
            # 检查 PyTorch 和 CUDA
            try:
                import torch
                cuda_available = torch.cuda.is_available()
                
                if AUTO_DEVICE:
                    if cuda_available:
                        device = DEVICE if DEVICE.startswith("cuda") else "cuda:0"
                        # 验证指定的 GPU 是否存在
                        if ":" in device:
                            gpu_id = int(device.split(":")[1])
                            if gpu_id >= torch.cuda.device_count():
                                self.logger.warning(f"GPU {gpu_id} 不存在，回退到 cuda:0")
                                device = "cuda:0"
                        
                        self.logger.info("=" * 80)
                        self.logger.info("GPU 加速已启用")
                        self.logger.info("=" * 80)
                        self.logger.info(f"设备: {device}")
                        self.logger.info(f"GPU 名称: {torch.cuda.get_device_name(0)}")
                        self.logger.info(f"GPU 数量: {torch.cuda.device_count()}")
                        self.logger.info(f"CUDA 版本: {torch.version.cuda}")
                        self.logger.info(f"PyTorch 版本: {torch.__version__}")
                        
                        # 显示 GPU 内存信息
                        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
                        self.logger.info(f"GPU 显存: {gpu_memory:.2f} GB")
                        self.logger.info("=" * 80)
                        
                        return device
                    else:
                        self.logger.warning("CUDA 不可用，使用 CPU 模式")
                        return "cpu"
                else:
                    # 不自动检测，使用配置的设备
                    if DEVICE.startswith("cuda") and not cuda_available:
                        self.logger.warning(f"配置的设备 {DEVICE} 不可用，回退到 CPU")
                        return "cpu"
                    return DEVICE
                    
            except ImportError:
                self.logger.warning("PyTorch 未安装，使用 CPU 模式")
                return "cpu"
                
        except ImportError:
            # 配置文件中没有设备配置，使用默认值
            return "cpu"
    
    async def initialize(self):
        """初始化所有模型"""
        if self._initialized:
            self.logger.info("模型已初始化，跳过")
            return
        
        try:
            self.logger.info("=" * 80)
            self.logger.info("开始加载高级ASR模型...")
            self.logger.info("=" * 80)
            
            os.environ['MODELSCOPE_CACHE'] = str(self.model_cache_dir.absolute())
            
            # 1. 加载说话人分离模型（使用 pipeline）
            self.logger.info(f"[1/3] 加载说话人分离模型")
            self.logger.info(f"  模型: {self.diarization_model_id}")
            try:
                self.diarization_pipeline = pipeline(
                    task='speaker-diarization',
                    model=self.diarization_model_id
                )
                self.logger.info("  ✓ 说话人分离模型加载完成")
            except Exception as e:
                self.logger.error(f"  ✗ 说话人分离模型加载失败: {e}")
                raise
            
            # 2. 加载语音识别模型（使用 AutoModel）
            self.logger.info(f"[2/3] 加载语音识别模型")
            self.logger.info(f"  模型: {self.asr_model_id}")
            try:
                self.asr_model = AutoModel(
                    model=self.asr_model_id,
                    disable_update=True,
                    device=self.device
                )
                self.logger.info(f"  ✓ 语音识别模型加载完成（设备: {self.device}）")
            except Exception as e:
                self.logger.error(f"  ✗ 语音识别模型加载失败: {e}")
                raise
            
            # 3. 加载文档分段模型（可选）
            self.logger.info(f"[3/4] 加载文档分段模型（可选）")
            self.logger.info(f"  模型: {self.segmentation_model_id}")
            try:
                self.segmentation_model = pipeline(
                    task='document-segmentation',
                    model=self.segmentation_model_id
                )
                self.logger.info("  ✓ 文档分段模型加载完成")
            except Exception as e:
                self.logger.warning(f"  ⚠ 文档分段模型加载失败（将跳过分段步骤）: {e}")
                self.segmentation_model = None
            
            # 4. 加载标点符号模型
            self.logger.info(f"[4/4] 加载标点符号模型")
            self.logger.info(f"  模型: {self.punc_model_id}")
            try:
                self.punc_model = AutoModel(
                    model=self.punc_model_id,
                    disable_update=True,
                    device=self.device
                )
                self.logger.info(f"  ✓ 标点符号模型加载完成（设备: {self.device}）")
            except Exception as e:
                self.logger.warning(f"  ⚠ 标点符号模型加载失败（将跳过标点添加）: {e}")
                self.punc_model = None
            
            self._initialized = True
            self.logger.info("=" * 80)
            self.logger.info("所有模型加载完成！")
            self.logger.info("=" * 80)
            
        except Exception as e:
            self.logger.error(f"模型加载失败: {str(e)}", exc_info=True)
            raise
    
    def is_initialized(self) -> bool:
        return self._initialized
    
    async def recognize_realtime(self, audio_data: bytes) -> Dict[str, Any]:
        """实时语音识别（简化版，不含说话人分离）"""
        try:
            self.logger.debug(f"收到实时音频数据，大小: {len(audio_data)} 字节")
            
            audio_array = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
            audio_array = audio_array / 32768.0
            
            result = self.asr_model.generate(
                input=audio_array,
                batch_size_s=0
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
    
    async def recognize_offline(self, file_path: str, enable_polish: bool = None, generate_summary: bool = False, speaker_labels: Dict[str, str] = None) -> Dict[str, Any]:
        """
        离线语音识别（完整流程）
        步骤1: 说话人分离 - 获取每个说话人的时间段
        步骤2: 音频切割 - 根据时间段切割音频
        步骤3: 语音识别 - 对每个说话人的音频片段分别识别
        步骤4: 标点符号添加
        步骤5: LLM 润色（默认启用）
        步骤6: 结果整合
        步骤7: 会议纪要生成（可选）
        
        Args:
            file_path: 音频文件路径
            enable_polish: 是否启用 LLM 润色（None 表示使用默认配置，默认为 True）
            generate_summary: 是否生成会议纪要（默认 False）
            speaker_labels: 说话人标签映射 {'spk0': '张三', 'spk1': '李四'}
        """
        # 确定是否启用润色（默认启用）
        if enable_polish is None:
            enable_polish = self.enable_llm_polish if self.enable_llm_polish else True
        
        try:
            self.logger.info("=" * 80)
            self.logger.info("开始高级离线识别流程")
            self.logger.info("=" * 80)
            self.logger.info(f"文件路径: {file_path}")
            self.logger.info(f"LLM 润色参数: {enable_polish}")
            self.logger.info(f"LLM 润色服务状态: {self.llm_polish_service is not None}")
            self.logger.info(f"enable_llm_polish: {self.enable_llm_polish}")
            
            if enable_polish:
                if self.llm_polish_service:
                    self.logger.info("✓ LLM 润色将被执行")
                else:
                    self.logger.warning("⚠ LLM 润色服务未初始化，将跳过润色")
            
            # 验证文件
            if not os.path.exists(file_path):
                return {"status": "error", "error": f"文件不存在: {file_path}"}
            
            file_size = os.path.getsize(file_path)
            self.logger.info(f"文件大小: {file_size} 字节 ({file_size / 1024 / 1024:.2f} MB)")
            
            # 预处理音频
            self.logger.info("步骤 0: 音频预处理...")
            processed_file = await self._preprocess_audio(file_path)
            
            # 步骤1: 说话人分离 - 获取时间段
            self.logger.info("步骤 1/4: 说话人分离...")
            diarization_result = await self._speaker_diarization(processed_file)
            
            if not diarization_result:
                self.logger.error("说话人分离失败")
                return {"status": "error", "error": "说话人分离失败"}
            
            # 步骤2: 根据说话人时间段切割音频
            self.logger.info("步骤 2/4: 切割音频片段...")
            audio_segments = await self._split_audio_by_speaker(processed_file, diarization_result)
            
            if not audio_segments:
                self.logger.error("音频切割失败")
                return {"status": "error", "error": "音频切割失败"}
            
            # 步骤3: 对每个说话人的音频片段进行识别
            self.logger.info("步骤 3/5: 识别各说话人音频...")
            recognition_results = await self._recognize_speaker_segments(audio_segments)
            
            if not recognition_results:
                self.logger.error("语音识别失败")
                return {"status": "error", "error": "语音识别失败"}
            
            # 步骤4: 添加标点符号
            self.logger.info("步骤 4/6: 添加标点符号...")
            recognition_results = await self._add_punctuation(recognition_results)
            
            # 步骤5: LLM 润色（默认启用）
            if enable_polish and self.llm_polish_service:
                self.logger.info("步骤 5/6: LLM 文本润色...")
                recognition_results = await self._polish_with_llm(recognition_results)
            else:
                self.logger.info("步骤 5/6: 跳过 LLM 润色")
                if not enable_polish:
                    self.logger.info("  原因: 用户禁用了润色功能")
                elif not self.llm_polish_service:
                    self.logger.warning("  原因: LLM 润色服务未初始化")
                    self.logger.warning("  请检查: 1) API Key 是否配置 2) zhipuai SDK 是否安装")
            
            # 步骤6: 整合结果
            self.logger.info("步骤 6/7: 整合结果...")
            final_result = await self._merge_speaker_results(recognition_results, diarization_result)
            
            # 步骤7: 生成会议纪要（可选）
            if generate_summary and self.meeting_summary_service:
                self.logger.info("步骤 7/7: 生成会议纪要...")
                summary_result = self.meeting_summary_service.generate_summary(
                    sentences=final_result.get('sentences', []),
                    speaker_labels=speaker_labels
                )
                
                if summary_result['status'] == 'success':
                    final_result['meeting_summary'] = summary_result['summary']
                    self.logger.info("✓ 会议纪要生成成功")
                else:
                    self.logger.warning(f"会议纪要生成失败: {summary_result.get('error')}")
                    final_result['meeting_summary'] = None
            elif generate_summary and not self.meeting_summary_service:
                self.logger.warning("会议纪要服务未初始化，跳过生成")
                final_result['meeting_summary'] = None
            else:
                self.logger.info("步骤 7/7: 跳过会议纪要生成")
                final_result['meeting_summary'] = None
            
            # 清理临时文件
            if processed_file != file_path and os.path.exists(processed_file):
                try:
                    os.remove(processed_file)
                    self.logger.debug(f"已删除临时文件: {processed_file}")
                except:
                    pass
            
            # 清理切割的音频片段
            for segment in audio_segments:
                if 'temp_file' in segment and os.path.exists(segment['temp_file']):
                    try:
                        os.remove(segment['temp_file'])
                    except:
                        pass
            
            # 输出结果日志
            self._log_results(final_result)
            
            return final_result
            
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
            
            if file_ext == '.wav':
                try:
                    data, samplerate = sf.read(file_path)
                    if samplerate == 16000:
                        self.logger.info("音频已是标准格式（16kHz WAV）")
                        return file_path
                except:
                    pass
            
            self.logger.info(f"转换音频格式: {file_ext} -> WAV (16kHz)")
            
            data, samplerate = sf.read(file_path)
            self.logger.debug(f"原始采样率: {samplerate}, 声道: {data.shape}")
            
            # 转换为单声道
            if len(data.shape) > 1:
                data = np.mean(data, axis=1)
                self.logger.debug("已转换为单声道")
            
            # 重采样到 16kHz
            if samplerate != 16000:
                try:
                    import librosa
                    data = librosa.resample(data, orig_sr=samplerate, target_sr=16000)
                    samplerate = 16000
                    self.logger.debug("已重采样到 16kHz")
                except ImportError:
                    self.logger.warning("librosa 未安装，跳过重采样")
            
            # 保存为临时 WAV 文件
            temp_file = file_path.rsplit('.', 1)[0] + '_processed.wav'
            sf.write(temp_file, data, samplerate, subtype='PCM_16')
            self.logger.info(f"已保存处理后文件: {temp_file}")
            
            return temp_file
            
        except Exception as e:
            self.logger.error(f"音频预处理失败: {str(e)}", exc_info=True)
            return file_path
    
    async def _speaker_diarization(self, file_path: str) -> Dict[str, Any]:
        """
        说话人分离
        使用 damo/speech_campplus_speaker-diarization_common
        返回格式: {'text': 'RTTM格式的说话人时间戳'}
        """
        try:
            self.logger.info("执行说话人分离...")
            
            # 调用说话人分离 pipeline
            # 可以指定 oracle_num 参数来提供先验的说话人数量，会得到更准确的结果
            result = self.diarization_pipeline(file_path)
            
            # ========== 打印原始结果结构 ==========
            self.logger.info("=" * 80)
            self.logger.info("说话人分离原始结果")
            self.logger.info("=" * 80)
            self.logger.info(f"结果类型: {type(result)}")
            
            # 尝试将结果转换为JSON格式打印
            try:
                result_json = json.dumps(result, ensure_ascii=False, indent=2)
                self.logger.info(f"结果JSON:\n{result_json}")
            except:
                self.logger.info(f"结果内容: {result}")
            
            if isinstance(result, dict):
                self.logger.info(f"字典键: {list(result.keys())}")
                for key, value in result.items():
                    value_str = str(value)
                    value_preview = value_str[:500] + "..." if len(value_str) > 500 else value_str
                    self.logger.info(f"  键 '{key}':")
                    self.logger.info(f"    类型: {type(value).__name__}")
                    self.logger.info(f"    内容: {value_preview}")
            elif isinstance(result, (list, tuple)):
                self.logger.info(f"列表/元组长度: {len(result)}")
                for idx, item in enumerate(result[:3]):  # 只显示前3个
                    self.logger.info(f"  项 {idx}: {type(item).__name__} = {item}")
            else:
                self.logger.info(f"其他类型内容: {result}")
            
            self.logger.info("=" * 80)
            # ========== 结束打印 ==========
            
            if not result or 'text' not in result:
                self.logger.error("说话人分离未返回有效结果")
                self.logger.error(f"返回的结果: {result}")
                return None
            
            # 解析结果
            # 结果可能是 RTTM 文本格式或列表格式
            rttm_data = result['text']
            self.logger.debug(f"RTTM 原始结果:\n{rttm_data}")
            
            speaker_segments = []
            all_speakers = set()
            
            # 判断数据格式
            if isinstance(rttm_data, list):
                # 列表格式: [[start, end, speaker_id], ...]
                self.logger.info("检测到列表格式的说话人分离结果")
                
                for item in rttm_data:
                    if not isinstance(item, (list, tuple)) or len(item) < 3:
                        continue
                    
                    try:
                        start_sec = float(item[0])  # 秒
                        end_sec = float(item[1])    # 秒
                        speaker_id = int(item[2])
                        
                        # 转换为毫秒
                        start_ms = start_sec * 1000
                        end_ms = end_sec * 1000
                        duration_ms = end_ms - start_ms
                        
                        speaker_name = f"spk{speaker_id}"
                        all_speakers.add(speaker_name)
                        
                        speaker_segments.append({
                            'speaker': speaker_name,
                            'start': start_ms,
                            'end': end_ms,
                            'duration': duration_ms
                        })
                    except (ValueError, IndexError, TypeError) as e:
                        self.logger.warning(f"解析列表项失败: {item}, 错误: {e}")
                        continue
                        
            elif isinstance(rttm_data, str):
                # RTTM 文本格式: SPEAKER <filename> <channel> <start> <duration> <NA> <NA> <speaker_id> <NA> <NA>
                self.logger.info("检测到RTTM文本格式的说话人分离结果")
                
                for line in rttm_data.strip().split('\n'):
                    if not line.strip() or not line.startswith('SPEAKER'):
                        continue
                    
                    parts = line.split()
                    if len(parts) < 8:
                        continue
                    
                    try:
                        start_time = float(parts[3]) * 1000  # 转换为毫秒
                        duration = float(parts[4]) * 1000    # 转换为毫秒
                        end_time = start_time + duration
                        speaker_id = parts[7]
                        
                        all_speakers.add(speaker_id)
                        speaker_segments.append({
                            'speaker': speaker_id,
                            'start': start_time,
                            'end': end_time,
                            'duration': duration
                        })
                    except (ValueError, IndexError) as e:
                        self.logger.warning(f"解析RTTM行失败: {line}, 错误: {e}")
                        continue
            else:
                self.logger.error(f"未知的数据格式: {type(rttm_data)}")
                return None
            
            # 按时间排序
            speaker_segments.sort(key=lambda x: x['start'])
            
            self.logger.info(f"检测到 {len(speaker_segments)} 个说话人段")
            self.logger.info(f"检测到 {len(all_speakers)} 位说话人: {all_speakers}")
            
            # 输出详细的说话人段信息
            for idx, seg in enumerate(speaker_segments[:10], 1):  # 只显示前10个
                start_min = int(seg['start'] / 1000 / 60)
                start_sec = int(seg['start'] / 1000 % 60)
                end_min = int(seg['end'] / 1000 / 60)
                end_sec = int(seg['end'] / 1000 % 60)
                self.logger.debug(
                    f"  段 {idx}: {seg['speaker']} "
                    f"[{start_min}:{start_sec:02d} - {end_min}:{end_sec:02d}] "
                    f"({seg['duration']/1000:.1f}秒)"
                )
            
            if len(speaker_segments) > 10:
                self.logger.debug(f"  ... 还有 {len(speaker_segments) - 10} 个段")
            
            return {
                'segments': speaker_segments,
                'speaker_count': len(all_speakers),
                'speakers': list(all_speakers)
            }
            
        except Exception as e:
            self.logger.error(f"说话人分离失败: {str(e)}", exc_info=True)
            return None
    
    async def _split_audio_by_speaker(self, file_path: str, diarization_result: Dict) -> List[Dict]:
        """
        根据说话人分离结果切割音频
        为每个说话人的时间段创建独立的音频文件
        """
        try:
            self.logger.info("根据说话人时间段切割音频...")
            
            # 读取原始音频
            audio_data, sample_rate = sf.read(file_path)
            self.logger.info(f"音频采样率: {sample_rate}, 长度: {len(audio_data)} 采样点")
            
            speaker_segments = diarization_result['segments']
            audio_segments = []
            
            # 为每个说话人段创建音频片段
            for idx, segment in enumerate(speaker_segments):
                speaker = segment['speaker']
                start_ms = segment['start']
                end_ms = segment['end']
                
                # 转换毫秒到采样点
                start_sample = int(start_ms * sample_rate / 1000)
                end_sample = int(end_ms * sample_rate / 1000)
                
                # 确保索引在有效范围内
                start_sample = max(0, start_sample)
                end_sample = min(len(audio_data), end_sample)
                
                if start_sample >= end_sample:
                    self.logger.warning(f"跳过无效片段 {idx}: start={start_sample}, end={end_sample}")
                    continue
                
                # 提取音频片段
                segment_audio = audio_data[start_sample:end_sample]
                
                # 保存为临时文件
                temp_dir = Path("temp_audio")
                temp_dir.mkdir(exist_ok=True)
                temp_file = temp_dir / f"segment_{idx}_{speaker}.wav"
                
                sf.write(str(temp_file), segment_audio, sample_rate)
                
                audio_segments.append({
                    'index': idx,
                    'speaker': speaker,
                    'start': start_ms,
                    'end': end_ms,
                    'duration': end_ms - start_ms,
                    'temp_file': str(temp_file)
                })
                
                if idx < 5:  # 只记录前5个
                    self.logger.debug(
                        f"  片段 {idx}: {speaker} "
                        f"[{start_ms/1000:.1f}s - {end_ms/1000:.1f}s] "
                        f"({(end_ms-start_ms)/1000:.1f}秒) -> {temp_file.name}"
                    )
            
            self.logger.info(f"成功切割 {len(audio_segments)} 个音频片段")
            
            return audio_segments
            
        except Exception as e:
            self.logger.error(f"音频切割失败: {str(e)}", exc_info=True)
            return None
    
    async def _recognize_speaker_segments(self, audio_segments: List[Dict]) -> List[Dict]:
        """
        对每个说话人的音频片段进行语音识别（支持热词）
        """
        try:
            self.logger.info(f"开始识别 {len(audio_segments)} 个音频片段...")
            
            # 从配置读取batch_size
            from config import BATCH_SIZE_S
            
            recognition_results = []
            
            # 准备热词参数
            hotword_params = {}
            if self.hotwords:
                # 将热词列表转换为字符串，用空格分隔
                hotwords_str = " ".join(self.hotwords)
                hotword_params = {
                    "hotword": hotwords_str,
                    "hotword_weight": self.hotword_weight
                }
                self.logger.info(f"使用热词增强识别（权重: {self.hotword_weight}）")
                self.logger.debug(f"热词内容: {hotwords_str[:100]}...")
            
            for idx, segment in enumerate(audio_segments):
                speaker = segment['speaker']
                temp_file = segment['temp_file']
                
                self.logger.debug(f"识别片段 {idx + 1}/{len(audio_segments)}: {speaker}")
                
                try:
                    # 对单个音频片段进行识别（带热词）
                    result = self.asr_model.generate(
                        input=temp_file,
                        batch_size_s=BATCH_SIZE_S,
                        **hotword_params  # 传入热词参数
                    )
                    
                    if result:
                        # 提取识别文本
                        text_parts = []
                        for res in result:
                            if 'text' in res:
                                text_parts.append(res['text'])
                        
                        recognized_text = "".join(text_parts)
                        
                        recognition_results.append({
                            'index': segment['index'],
                            'speaker': speaker,
                            'start': segment['start'],
                            'end': segment['end'],
                            'duration': segment['duration'],
                            'text': recognized_text
                        })
                        
                        if idx < 5:  # 只记录前5个
                            self.logger.debug(f"  识别结果: {recognized_text[:50]}...")
                    else:
                        self.logger.warning(f"片段 {idx} 识别未返回结果")
                        recognition_results.append({
                            'index': segment['index'],
                            'speaker': speaker,
                            'start': segment['start'],
                            'end': segment['end'],
                            'duration': segment['duration'],
                            'text': ''
                        })
                        
                except Exception as e:
                    self.logger.error(f"识别片段 {idx} 失败: {e}")
                    recognition_results.append({
                        'index': segment['index'],
                        'speaker': speaker,
                        'start': segment['start'],
                        'end': segment['end'],
                        'duration': segment['duration'],
                        'text': ''
                    })
            
            self.logger.info(f"完成 {len(recognition_results)} 个片段的识别")
            
            return recognition_results
            
        except Exception as e:
            self.logger.error(f"批量识别失败: {str(e)}", exc_info=True)
            return None
    
    async def _add_punctuation(self, recognition_results: List[Dict]) -> List[Dict]:
        """
        为识别结果添加标点符号
        """
        try:
            if not self.punc_model:
                self.logger.warning("标点符号模型未加载，跳过标点添加")
                return recognition_results
            
            self.logger.info(f"为 {len(recognition_results)} 个片段添加标点符号...")
            
            punctuated_results = []
            
            for idx, result in enumerate(recognition_results):
                text = result.get('text', '')
                
                if not text:
                    punctuated_results.append(result)
                    continue
                
                try:
                    # 调用标点符号模型
                    punc_result = self.punc_model.generate(input=text)
                    
                    if punc_result and len(punc_result) > 0:
                        # 提取添加标点后的文本
                        punctuated_text = punc_result[0].get('text', text)
                        
                        # 更新结果
                        result_copy = result.copy()
                        result_copy['text'] = punctuated_text
                        result_copy['text_raw'] = text  # 保留原始文本
                        punctuated_results.append(result_copy)
                        
                        if idx < 3:  # 只记录前3个
                            self.logger.debug(f"  片段 {idx}:")
                            self.logger.debug(f"    原始: {text[:50]}...")
                            self.logger.debug(f"    标点: {punctuated_text[:50]}...")
                    else:
                        self.logger.warning(f"片段 {idx} 标点添加未返回结果，保留原文")
                        punctuated_results.append(result)
                        
                except Exception as e:
                    self.logger.warning(f"片段 {idx} 标点添加失败: {e}，保留原文")
                    punctuated_results.append(result)
            
            self.logger.info(f"标点符号添加完成")
            
            return punctuated_results
            
        except Exception as e:
            self.logger.error(f"标点符号添加失败: {str(e)}", exc_info=True)
            # 失败时返回原始结果
            return recognition_results
    
    async def _polish_with_llm(self, recognition_results: List[Dict]) -> List[Dict]:
        """
        使用 LLM 对识别结果进行润色
        """
        try:
            if not self.llm_polish_service:
                self.logger.warning("LLM 润色服务未初始化，跳过润色")
                return recognition_results
            
            self.logger.info(f"使用 LLM 润色 {len(recognition_results)} 个片段...")
            
            polished_results = []
            
            for idx, result in enumerate(recognition_results):
                text = result.get('text', '')
                
                if not text:
                    polished_results.append(result)
                    continue
                
                try:
                    # 调用 LLM 润色服务
                    polish_result = self.llm_polish_service.polish_text(
                        text,
                        max_tokens=2048,
                        temperature=0.7
                    )
                    
                    if polish_result['status'] == 'success':
                        # 更新结果
                        result_copy = result.copy()
                        result_copy['text'] = polish_result['polished_text']
                        result_copy['text_before_polish'] = text  # 保留润色前的文本
                        result_copy['polished'] = True
                        polished_results.append(result_copy)
                        
                        if idx < 3:  # 只记录前3个
                            self.logger.debug(f"  片段 {idx}:")
                            self.logger.debug(f"    润色前: {text[:50]}...")
                            self.logger.debug(f"    润色后: {polish_result['polished_text'][:50]}...")
                    else:
                        self.logger.warning(f"片段 {idx} 润色失败: {polish_result.get('error', '未知错误')}，保留原文")
                        result_copy = result.copy()
                        result_copy['polished'] = False
                        polished_results.append(result_copy)
                        
                except Exception as e:
                    self.logger.warning(f"片段 {idx} 润色异常: {e}，保留原文")
                    result_copy = result.copy()
                    result_copy['polished'] = False
                    polished_results.append(result_copy)
            
            self.logger.info(f"LLM 润色完成")
            
            return polished_results
            
        except Exception as e:
            self.logger.error(f"LLM 润色失败: {str(e)}", exc_info=True)
            # 失败时返回原始结果
            return recognition_results
    
    async def _merge_speaker_results(self, recognition_results: List[Dict], diarization_result: Dict) -> Dict[str, Any]:
        """
        整合识别结果
        """
        try:
            self.logger.info("整合识别结果...")
            
            # 按时间排序
            recognition_results.sort(key=lambda x: x['start'])
            
            # 合并所有文本（使用原始文本，不使用润色后的）
            # 如果有 text_before_polish，使用它；否则使用 text
            full_text_parts = []
            for r in recognition_results:
                if r.get('text'):
                    # 优先使用润色前的文本（如果存在）
                    original_text = r.get('text_before_polish', r.get('text_raw', r['text']))
                    full_text_parts.append(original_text)
            
            full_text = "".join(full_text_parts)
            
            # 创建句子列表（使用润色后的文本）
            sentences = []
            for result in recognition_results:
                if result['text']:  # 只添加有文本的片段
                    sentences.append({
                        'text': result['text'],  # 润色后的文本
                        'text_raw': result.get('text_raw', result['text']),  # 原始文本（标点前）
                        'text_before_polish': result.get('text_before_polish', result['text']),  # 润色前的文本
                        'speaker': result['speaker'],
                        'start': result['start'],
                        'end': result['end']
                    })
            
            # 应用文档分段（如果模型可用）
            if self.segmentation_model:
                self.logger.info("应用文档分段模型...")
                sentences = await self._apply_segmentation(sentences)
            
            speaker_count = len(set(r['speaker'] for r in recognition_results))
            
            self.logger.info(f"整合完成:")
            self.logger.info(f"  句子数: {len(sentences)}")
            self.logger.info(f"  说话人数: {speaker_count}")
            self.logger.info(f"  完整文本长度（原始）: {len(full_text)} 字符")
            
            return {
                'status': 'success',
                'text': full_text,  # 原始文本（未润色）
                'sentences': sentences,  # 句子列表（text 字段是润色后的）
                'speaker_count': speaker_count,
                'method': 'speaker_segment_recognition'
            }
            
        except Exception as e:
            self.logger.error(f"结果整合失败: {str(e)}", exc_info=True)
            # 返回基础结果
            full_text = "".join([r.get('text', '') for r in recognition_results])
            return {
                'status': 'success',
                'text': full_text,
                'sentences': [{
                    'text': full_text,
                    'speaker': 'spk0',
                    'start': 0,
                    'end': 0
                }],
                'speaker_count': 1,
                'method': 'fallback'
            }
    
    async def _apply_segmentation(self, sentences: List[Dict]) -> List[Dict]:
        """
        应用文档分段模型优化句子分割
        """
        try:
            self.logger.info("应用文档分段模型...")
            
            # 合并所有文本
            full_text = "".join(s['text'] for s in sentences)
            
            # 调用分段模型
            seg_result = self.segmentation_model(full_text)
            
            if seg_result:
                self.logger.info("文档分段完成")
                # 这里需要根据实际模型输出格式进行处理
                # 暂时返回原始句子
                return sentences
            else:
                return sentences
                
        except Exception as e:
            self.logger.warning(f"文档分段失败: {e}")
            return sentences
    
    def _log_results(self, result: Dict[str, Any]):
        """记录识别结果到日志"""
        if result.get('status') != 'success':
            return
        
        self.logger.info("=" * 80)
        self.logger.info("识别结果汇总（高级模式）")
        self.logger.info("=" * 80)
        self.logger.info(f"识别方法: {result.get('method', 'unknown')}")
        self.logger.info(f"总文本长度: {len(result.get('text', ''))} 字符")
        self.logger.info(f"总句子数: {len(result.get('sentences', []))} 个")
        self.logger.info(f"说话人数: {result.get('speaker_count', 0)} 位")
        self.logger.info("-" * 80)
        self.logger.info("完整识别文本:")
        self.logger.info(result.get('text', ''))
        self.logger.info("-" * 80)
        
        sentences = result.get('sentences', [])
        if sentences:
            self.logger.info(f"说话人分段详情 (共 {len(sentences)} 段):")
            for idx, sentence in enumerate(sentences, 1):
                speaker = sentence.get('speaker', 'unknown')
                text = sentence.get('text', '')
                start = sentence.get('start', 0)
                end = sentence.get('end', 0)
                
                start_time = f"{int(start/1000/60)}:{int(start/1000%60):02d}"
                end_time = f"{int(end/1000/60)}:{int(end/1000%60):02d}"
                
                # 限制文本长度以便阅读
                display_text = text if len(text) <= 100 else text[:100] + "..."
                
                self.logger.info(f"  [{idx}] {speaker} ({start_time}-{end_time}): {display_text}")
        
        self.logger.info("=" * 80)
