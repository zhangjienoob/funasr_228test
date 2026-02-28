"""
下载高级ASR模型到本地
包括：
1. 说话人分离模型: iic/speech_campplus_speaker-diarization_common
2. 语音识别模型: iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch
3. 文档分段模型: iic/nlp_bert_document-segmentation_chinese-base
"""

import os
from pathlib import Path
from modelscope.hub.snapshot_download import snapshot_download

def download_models():
    """下载所有需要的模型"""
    
    # 设置模型缓存目录
    model_cache_dir = Path("models")
    model_cache_dir.mkdir(exist_ok=True)
    
    # 设置环境变量
    os.environ['MODELSCOPE_CACHE'] = str(model_cache_dir.absolute())
    
    print("=" * 80)
    print("开始下载高级ASR模型")
    print("=" * 80)
    print(f"模型将保存到: {model_cache_dir.absolute()}")
    print()
    
    # 模型列表
    models = [
        {
            "name": "说话人分离模型",
            "model_id": "iic/speech_campplus_speaker-diarization_common",
            "description": "用于说话人分离和聚类"
        },
        {
            "name": "语音识别模型",
            "model_id": "iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
            "description": "用于语音识别和标点恢复"
        },
        {
            "name": "语音识别模型",
            "model_id": "iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404",
            "description": "用于语音识别和标点恢复（热词版）"
        },
        {
            "name": "文档分段模型",
            "model_id": "iic/nlp_bert_document-segmentation_chinese-base",
            "description": "用于文档分段优化（可选）"
        }
    ]
    
    # 下载每个模型
    for idx, model_info in enumerate(models, 1):
        print(f"[{idx}/{len(models)}] 下载 {model_info['name']}")
        print(f"模型ID: {model_info['model_id']}")
        print(f"说明: {model_info['description']}")
        print("-" * 80)
        
        try:
            model_dir = snapshot_download(
                model_info['model_id'],
                cache_dir=str(model_cache_dir.absolute())
            )
            print(f"✓ 下载成功！")
            print(f"保存位置: {model_dir}")
            print()
        except Exception as e:
            print(f"✗ 下载失败: {str(e)}")
            print(f"请检查网络连接或手动下载")
            print()
            continue
    
    print("=" * 80)
    print("模型下载完成！")
    print("=" * 80)
    print()
    print("下一步:")
    print("1. 确认 backend/config.py 中 ASR_MODE = 'advanced'")
    print("2. 运行: python main.py")
    print("3. 访问前端: http://localhost:3000")

if __name__ == "__main__":
    try:
        download_models()
    except KeyboardInterrupt:
        print("\n\n下载已取消")
    except Exception as e:
        print(f"\n\n发生错误: {str(e)}")
        print("请检查:")
        print("1. 网络连接是否正常")
        print("2. modelscope 是否已安装: pip install modelscope")
        print("3. 磁盘空间是否充足（需要约10GB）")
