"""
详细的模型下载脚本
包含进度显示、错误处理和验证
"""

import os
import sys
from pathlib import Path
from tqdm import tqdm
import time

def check_dependencies():
    """检查依赖是否安装"""
    print("检查依赖...")
    
    required_packages = {
        'modelscope': 'modelscope',
        'funasr': 'funasr',
        'torch': 'torch',
        'tqdm': 'tqdm'
    }
    
    missing_packages = []
    
    for package_name, import_name in required_packages.items():
        try:
            __import__(import_name)
            print(f"✓ {package_name} 已安装")
        except ImportError:
            print(f"✗ {package_name} 未安装")
            missing_packages.append(package_name)
    
    if missing_packages:
        print("\n缺少以下依赖包:")
        for pkg in missing_packages:
            print(f"  - {pkg}")
        print("\n请运行以下命令安装:")
        print(f"pip install {' '.join(missing_packages)}")
        return False
    
    print("✓ 所有依赖已安装\n")
    return True

def get_disk_space():
    """获取磁盘可用空间"""
    import shutil
    total, used, free = shutil.disk_usage(".")
    free_gb = free / (1024 ** 3)
    return free_gb

def download_model_with_progress(model_id, cache_dir):
    """下载模型并显示进度"""
    from modelscope.hub.snapshot_download import snapshot_download
    
    print(f"开始下载: {model_id}")
    print("这可能需要几分钟到几十分钟，取决于网络速度...")
    
    start_time = time.time()
    
    try:
        model_dir = snapshot_download(
            model_id,
            cache_dir=str(cache_dir)
        )
        
        elapsed_time = time.time() - start_time
        print(f"✓ 下载完成！耗时: {elapsed_time:.1f}秒")
        print(f"保存位置: {model_dir}")
        
        # 验证模型文件
        model_path = Path(model_dir)
        if model_path.exists():
            files = list(model_path.rglob("*"))
            total_size = sum(f.stat().st_size for f in files if f.is_file())
            print(f"模型大小: {total_size / (1024**2):.1f} MB")
            print(f"文件数量: {len([f for f in files if f.is_file()])}")
        
        return True, model_dir
        
    except Exception as e:
        print(f"✗ 下载失败: {str(e)}")
        return False, None

def main():
    """主函数"""
    print("=" * 80)
    print("高级ASR模型下载工具")
    print("=" * 80)
    print()
    
    # 检查依赖
    if not check_dependencies():
        sys.exit(1)
    
    # 检查磁盘空间
    free_space = get_disk_space()
    print(f"可用磁盘空间: {free_space:.1f} GB")
    
    if free_space < 15:
        print("⚠️  警告: 磁盘空间可能不足（建议至少15GB）")
        response = input("是否继续? (y/n): ")
        if response.lower() != 'y':
            print("已取消")
            sys.exit(0)
    
    print()
    
    # 设置模型缓存目录
    model_cache_dir = Path("models")
    model_cache_dir.mkdir(exist_ok=True)
    os.environ['MODELSCOPE_CACHE'] = str(model_cache_dir.absolute())
    
    print(f"模型保存目录: {model_cache_dir.absolute()}")
    print()
    
    # 模型列表
    models = [
        {
            "name": "说话人分离模型",
            "model_id": "iic/speech_campplus_speaker-diarization_common",
            "size": "约 200 MB",
            "description": "用于识别不同说话人并分离音频段"
        },
        {
            "name": "语音识别模型",
            "model_id": "iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
            "size": "约 1.5 GB",
            "description": "用于将语音转换为文字，包含VAD和标点恢复"
        },
        {
            "name": "文档分段模型",
            "model_id": "iic/nlp_bert_document-segmentation_chinese-base",
            "size": "约 400 MB",
            "description": "用于优化文本分段（可选）"
        }
    ]
    
    print("将下载以下模型:")
    print("-" * 80)
    for idx, model in enumerate(models, 1):
        print(f"{idx}. {model['name']}")
        print(f"   ID: {model['model_id']}")
        print(f"   大小: {model['size']}")
        print(f"   说明: {model['description']}")
        print()
    
    print("总计约需下载: 2-3 GB")
    print()
    
    response = input("开始下载? (y/n): ")
    if response.lower() != 'y':
        print("已取消")
        sys.exit(0)
    
    print()
    print("=" * 80)
    print("开始下载模型")
    print("=" * 80)
    print()
    
    # 下载统计
    success_count = 0
    failed_models = []
    
    # 下载每个模型
    for idx, model_info in enumerate(models, 1):
        print(f"\n[{idx}/{len(models)}] {model_info['name']}")
        print("-" * 80)
        
        success, model_dir = download_model_with_progress(
            model_info['model_id'],
            model_cache_dir
        )
        
        if success:
            success_count += 1
        else:
            failed_models.append(model_info['name'])
        
        print()
    
    # 下载总结
    print("=" * 80)
    print("下载完成")
    print("=" * 80)
    print(f"成功: {success_count}/{len(models)}")
    
    if failed_models:
        print(f"失败: {len(failed_models)}")
        print("失败的模型:")
        for model_name in failed_models:
            print(f"  - {model_name}")
        print("\n请检查网络连接后重试")
    else:
        print("✓ 所有模型下载成功！")
    
    print()
    print("下一步:")
    print("1. 确认 backend/config.py 中 ASR_MODE = 'advanced'")
    print("2. 运行: python main.py")
    print("3. 访问前端: http://localhost:3000")
    print()
    
    # 显示模型目录结构
    print("模型目录结构:")
    print(f"{model_cache_dir}/")
    try:
        for item in model_cache_dir.iterdir():
            if item.is_dir():
                print(f"  └── {item.name}/")
    except:
        pass

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n下载已取消")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
