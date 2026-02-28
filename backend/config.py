"""
配置文件
"""

# ASR 服务模式
# "full" - 完整模式（包含标点和说话人识别，可能有兼容性问题）
# "simple" - 简化模式（只有基础识别和VAD，更稳定）
# "advanced" - 高级模式（独立说话人分离 + 文档分段，最专业）
ASR_MODE = "advanced"  # 使用高级模式

# 模型配置
MODEL_CONFIG = {
    "full": {
        "online_model": "damo/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online",
        "offline_model": "damo/speech_paraformer-large-vad-punc-spk_asr_nat-zh-cn",
        "vad_model": "damo/speech_fsmn_vad_zh-cn-16k-common-pytorch",
        "punc_model": "damo/punc_ct-transformer_zh-cn-common-vad_realtime-vocab272727",
        "spk_model": "damo/speech_campplus_sv_zh-cn_16k-common",
        "features": ["识别", "VAD", "标点", "说话人识别"]
    },
    "simple": {
        "online_model": "damo/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online",
        "offline_model": "damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
        "vad_model": "damo/speech_fsmn_vad_zh-cn-16k-common-pytorch",
        "features": ["识别", "VAD"]
    },
    "advanced": {
        "asr_model": "damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404",
        "diarization_model": "damo/speech_campplus_speaker-diarization_common",
        "segmentation_model": "damo/nlp_bert_document-segmentation_chinese-base",
        "punc_model": "damo/punc_ct-transformer_zh-cn-common-vocab272727-pytorch",
        "features": ["说话人分离", "音频切割", "语音识别", "标点符号", "文档分段", "热词增强"]
    }
}

# 设备配置
DEVICE = "cuda:0"  # 使用 GPU（如果可用），可选: "cpu", "cuda:0", "cuda:1" 等
AUTO_DEVICE = True  # 自动检测设备（如果 GPU 不可用则回退到 CPU）

# 批处理大小（秒）
# CPU模式下建议使用较大的batch_size以提高效率
# 300秒表示每次处理5分钟的音频片段
BATCH_SIZE_S = 300  # 0 表示禁用批处理，300表示每批处理300秒音频

# 日志级别
LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR

# 模型缓存目录
MODEL_CACHE_DIR = "models"

# LLM 润色配置
LLM_POLISH_ENABLED = True  # 是否启用 LLM 润色功能（默认启用）
LLM_API_KEY = "XXXX"  # 智谱AI API Key，请替换为你的实际 Key
LLM_API_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"  # 智谱AI API 地址 
LLM_MODEL = "glm-4-flash-250414"  # 使用的模型（glm-4-flash 速度快、成本低）可以换成千问等模型都可以 API地址也要相应更改
LLM_MAX_TOKENS = 4096  # 最大生成 token 数
LLM_TEMPERATURE = 0.7  # 温度参数（0-1，越低越确定）


# 热词配置
# 热词可以提高特定词汇的识别准确率，适用于：
# - 专业术语（如：人工智能、机器学习、深度学习）
# - 人名（如：张三、李四、王五）
# - 地名（如：北京、上海、深圳）
# - 公司名（如：阿里巴巴、腾讯、字节跳动）
# - 产品名（如：ChatGPT、Kimi、文心一言）
HOTWORDS = [
    # 示例热词（请根据实际需求修改）
    "人工智能", "机器学习", "深度学习", "神经网络",
    "语音识别", "自然语言处理", "计算机视觉",
    "ChatGPT", "GPT", "BERT", "Transformer",
    "阿里巴巴", "OpenAi",
]

# 热词权重（1-100，数值越大权重越高，建议 10-30）
HOTWORD_WEIGHT = 20


# 会议纪要生成配置
MEETING_SUMMARY_ENABLED = True  # 是否启用会议纪要生成功能（默认启用）
