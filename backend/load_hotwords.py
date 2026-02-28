"""
热词加载工具
从 hotwords.txt 文件加载热词并更新到 config.py
"""
import os
from pathlib import Path

def load_hotwords_from_file(file_path: str = "hotwords.txt") -> list:
    """
    从文件加载热词
    
    Args:
        file_path: 热词文件路径
        
    Returns:
        热词列表
    """
    hotwords = []
    
    if not os.path.exists(file_path):
        print(f"热词文件不存在: {file_path}")
        return hotwords
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            # 跳过空行和注释
            if line and not line.startswith('#'):
                hotwords.append(line)
    
    return hotwords

def update_config_hotwords(hotwords: list, weight: int = 20):
    """
    更新 config.py 中的热词配置
    
    Args:
        hotwords: 热词列表
        weight: 热词权重
    """
    config_file = "config.py"
    
    if not os.path.exists(config_file):
        print(f"配置文件不存在: {config_file}")
        return False
    
    # 读取配置文件
    with open(config_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 查找热词配置部分
    hotwords_start = content.find("# 热词配置")
    
    if hotwords_start == -1:
        print("配置文件中未找到热词配置部分")
        return False
    
    # 查找配置结束位置
    hotwords_end = content.find("\n\n", hotwords_start)
    if hotwords_end == -1:
        hotwords_end = len(content)
    
    # 生成新的热词配置
    new_hotwords_config = f"""# 热词配置
# 热词可以提高特定词汇的识别准确率，适用于：
# - 专业术语（如：人工智能、机器学习、深度学习）
# - 人名（如：张三、李四、王五）
# - 地名（如：北京、上海、深圳）
# - 公司名（如：阿里巴巴、腾讯、字节跳动）
# - 产品名（如：ChatGPT、Kimi、文心一言）
HOTWORDS = [
"""
    
    # 添加热词，每行一个
    for word in hotwords:
        new_hotwords_config += f'    "{word}",\n'
    
    new_hotwords_config += """]\n
# 热词权重（1-100，数值越大权重越高，建议 10-30）
HOTWORD_WEIGHT = """ + str(weight)
    
    # 替换配置
    new_content = content[:hotwords_start] + new_hotwords_config + content[hotwords_end:]
    
    # 写回文件
    with open(config_file, 'w', encoding='utf-8') as f:
        f.write(new_content)
    
    print(f"✓ 已更新 {len(hotwords)} 个热词到配置文件")
    return True

def main():
    """主函数"""
    print("=" * 60)
    print("热词加载工具")
    print("=" * 60)
    
    # 从文件加载热词
    print("\n1. 从 hotwords.txt 加载热词...")
    hotwords = load_hotwords_from_file("hotwords.txt")
    
    if not hotwords:
        print("未加载到任何热词")
        return
    
    print(f"✓ 已加载 {len(hotwords)} 个热词")
    print(f"\n热词示例（前10个）:")
    for i, word in enumerate(hotwords[:10], 1):
        print(f"  {i}. {word}")
    
    if len(hotwords) > 10:
        print(f"  ... 还有 {len(hotwords) - 10} 个")
    
    # 更新配置文件
    print("\n2. 更新配置文件...")
    weight = 20  # 默认权重
    
    if update_config_hotwords(hotwords, weight):
        print(f"✓ 配置已更新")
        print(f"  热词数量: {len(hotwords)}")
        print(f"  热词权重: {weight}")
        print("\n请重启服务以应用新配置")
    else:
        print("✗ 配置更新失败")
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
