# 语音识别系统

基于 FunASR 的在线实时识别和离线文件识别系统，支持说话人识别功能。

## 功能特性

- ✅ 在线实时语音识别（WebSocket）
- ✅ 离线文件识别（支持 VAD、标点、说话人识别）
- ✅ 多说话人分段显示
- ✅ 时间戳标注

## 技术栈

### 后端
- FastAPI
- FunASR
- WebSocket
- PyTorch

### 前端
- Vue 3
- Element Plus
- Vite
- Axios

## 模型说明

系统使用以下 FunASR 模型（会自动从 ModelScope 下载）：

1. **在线实时识别**: `damo/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online`
2. **离线识别**: `damo/speech_paraformer-large-vad-punc-spk_asr_nat-zh-cn`
3. **VAD模型**: `damo/speech_fsmn_vad_zh-cn-16k-common-pytorch`
4. **标点模型**: `damo/punc_ct-transformer_zh-cn-common-vad_realtime-vocab272727`
5. **说话人识别**: `damo/speech_campplus_sv_zh-cn_16k-common`

**首次运行时会自动下载模型（约 2-3 GB），请保持网络连接。**

### 预先下载模型（可选）

如果想提前下载模型：

```bash
cd backend
python download_models.py
```

模型会下载到 `backend/models/` 目录。

## 安装步骤

### 快速安装（推荐）

**Windows:**
```bash
cd backend
install_dependencies.bat
```

**Linux/Mac:**
```bash
cd backend
chmod +x install_dependencies.sh
./install_dependencies.sh
```

### 手动安装

### 1. 后端安装

```bash
cd backend
pip install -r requirements.txt
```

**重要：** 还需要安装 FFmpeg（音频处理必需）

**Windows:**
```bash
choco install ffmpeg
```

**Linux:**
```bash
sudo apt install ffmpeg
```

**Mac:**
```bash
brew install ffmpeg
```

详细安装说明：[backend/install_ffmpeg.md](backend/install_ffmpeg.md)

### 2. 前端安装

```bash
cd frontend
npm install
```

## 运行

### 0. 下载模型（首次运行或可选）

```bash
cd backend
python download_advanced_models.py
```

这会从 ModelScope 下载所有需要的模型到 `backend/models/` 目录。

**注意：** 如果跳过此步骤，模型会在首次启动服务时自动下载。

### 1. 启动后端服务

```bash
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 2. 启动前端服务

```bash
cd frontend
npm run dev
```

前端访问地址: http://localhost:3000

## 使用说明

### 在线实时识别
1. 点击"在线实时识别"标签页
2. 点击"开始录音"按钮
3. 允许浏览器访问麦克风
4. 开始说话，实时查看识别结果
5. 点击"停止录音"结束识别

### 离线文件识别
1. 点击"离线文件识别"标签页
2. 拖拽或点击上传音频文件（支持 WAV、MP3 等格式）
3. 点击"开始识别"按钮
4. 等待识别完成
5. 查看完整文本和说话人分段结果

## API 接口

### WebSocket 实时识别
- 端点: `ws://localhost:8000/ws/realtime`
- 发送: 音频二进制数据（PCM 16bit 16kHz）
- 接收: JSON 格式识别结果

### HTTP 文件上传
- 端点: `POST /api/upload`
- 参数: `file` (音频文件)
- 返回: JSON 格式识别结果（包含说话人信息）

### 健康检查
- 端点: `GET /api/health`
- 返回: 服务状态

## 故障排除

### 识别不完整或出现 "length mismatch" 错误

如果识别只有前面一小部分内容，或出现 `length mismatch between punc and timestamp` 警告：

**解决方案：** 使用简化模式（默认已启用）

编辑 `backend/config.py`：
```python
ASR_MODE = "simple"  # 简化模式（推荐）
```

详细说明请查看：[FIX_PUNC_MISMATCH.md](FIX_PUNC_MISMATCH.md)

### 环境检查

运行环境检查脚本：

```bash
cd backend
python check_env.py
```

这将检查：
- Python 版本
- 依赖包安装情况
- GPU 支持
- 模型文件完整性
- 目录结构
- 端口占用

### 查看日志

所有日志保存在 `backend/logs/` 目录：

```bash
# 实时查看日志（Linux/Mac）
tail -f backend/logs/asr_service_*.log

# 实时查看日志（Windows PowerShell）
Get-Content backend\logs\asr_service_*.log -Wait -Tail 50

# 搜索错误
grep ERROR backend/logs/*.log
```

### 常见问题

#### 离线识别错误：系统找不到指定的文件

1. 运行环境检查脚本确认模型路径
2. 检查上传的文件格式（支持 WAV, MP3, FLAC, M4A, OGG, OPUS）
3. 查看详细日志：`backend/logs/asr_service_*.log`

详细解决方案请查看 [TROUBLESHOOTING.md](TROUBLESHOOTING.md)

## 注意事项

1. 确保模型文件在 `models/` 目录下
2. 首次运行会加载模型，需要一定时间
3. 实时识别需要浏览器支持 WebRTC
4. 建议使用 Chrome 或 Edge 浏览器
5. 音频采样率建议为 16kHz

## 故障排除

### 模型加载失败
- 检查模型路径是否正确
- 确认所有模型文件完整

### WebSocket 连接失败
- 检查后端服务是否启动
- 确认防火墙设置

### 麦克风无法访问
- 检查浏览器权限设置
- 使用 HTTPS 或 localhost

## 许可证

MIT
