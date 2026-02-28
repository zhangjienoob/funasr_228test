from fastapi import FastAPI, WebSocket, UploadFile, File, Form, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import asyncio
import json
import os
import logging
from pathlib import Path
from datetime import datetime

# 导入配置
from config import ASR_MODE, LLM_POLISH_ENABLED, LLM_API_KEY

# 根据配置选择服务
if ASR_MODE == "simple":
    from asr_service_simple import SimpleASRService as ASRService
    print("使用简化版 ASR 服务（更稳定，不含标点和说话人识别）")
elif ASR_MODE == "advanced":
    from asr_service_advanced import AdvancedASRService as ASRService
    print("使用高级版 ASR 服务（独立说话人分离 + 文档分段 + LLM润色）")
    if LLM_POLISH_ENABLED:
        print(f"  LLM 润色: 启用")
    else:
        print(f"  LLM 润色: 禁用")
else:
    from asr_service import ASRService
    print("使用完整版 ASR 服务（包含标点和说话人识别）")

# 配置日志
log_dir = Path("logs")
log_dir.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(
            log_dir / f"main_{datetime.now().strftime('%Y%m%d')}.log",
            encoding='utf-8'
        ),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

app = FastAPI(title="语音识别服务")

# CORS配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 初始化ASR服务
if ASR_MODE == "advanced":
    # 高级模式支持 LLM 润色
    asr_service = ASRService(
        enable_llm_polish=LLM_POLISH_ENABLED,
        llm_api_key=LLM_API_KEY if LLM_POLISH_ENABLED else None
    )
else:
    asr_service = ASRService()

@app.on_event("startup")
async def startup_event():
    """启动时初始化模型"""
    logger.info("=" * 60)
    logger.info("语音识别服务启动中...")
    logger.info("=" * 60)
    try:
        await asr_service.initialize()
        logger.info("服务启动成功！")
    except Exception as e:
        logger.error(f"服务启动失败: {str(e)}", exc_info=True)
        raise

@app.get("/")
async def root():
    logger.info("访问根路径")
    return {"message": "语音识别服务运行中"}

@app.websocket("/ws/realtime")
async def websocket_realtime_asr(websocket: WebSocket):
    """实时语音识别WebSocket端点"""
    client_id = f"{websocket.client.host}:{websocket.client.port}"
    logger.info(f"WebSocket连接请求: {client_id}")
    
    await websocket.accept()
    logger.info(f"WebSocket连接已建立: {client_id}")
    
    try:
        while True:
            # 接收音频数据
            data = await websocket.receive_bytes()
            logger.debug(f"收到音频数据: {len(data)} 字节 from {client_id}")
            
            # 实时识别
            result = await asr_service.recognize_realtime(data)
            
            # 发送识别结果
            await websocket.send_json(result)
            
    except WebSocketDisconnect:
        logger.info(f"客户端断开连接: {client_id}")
    except Exception as e:
        logger.error(f"WebSocket错误 ({client_id}): {str(e)}", exc_info=True)
        try:
            await websocket.close()
        except:
            pass

@app.post("/api/upload")
async def upload_audio(
    file: UploadFile = File(...), 
    enable_polish: bool = Form(True),  # 默认启用润色
    generate_summary: bool = Form(False),  # 是否生成会议纪要
    speaker_labels: str = Form(None)  # 说话人标签映射（JSON字符串）
):
    """
    离线语音识别（带说话人识别）
    
    Args:
        file: 上传的音频文件
        enable_polish: 是否启用 LLM 润色（默认 True）
        generate_summary: 是否生成会议纪要（默认 False）
        speaker_labels: 说话人标签映射的 JSON 字符串，如 '{"spk0":"张三","spk1":"李四"}'
    """
    logger.info("=" * 80)
    logger.info(f"收到文件上传请求")
    logger.info(f"  文件名: {file.filename}")
    logger.info(f"  LLM润色参数: {enable_polish} (类型: {type(enable_polish).__name__})")
    logger.info(f"  生成会议纪要: {generate_summary} (类型: {type(generate_summary).__name__})")
    logger.info(f"  说话人标签: {speaker_labels}")
    logger.info("=" * 80)
    
    file_path = None
    
    try:
        # 验证文件
        if not file.filename:
            logger.warning("文件名为空")
            return JSONResponse(
                status_code=400,
                content={"status": "error", "error": "文件名为空"}
            )
        
        # 检查文件扩展名
        allowed_extensions = ['.wav', '.mp3', '.flac', '.m4a', '.ogg', '.opus', '.aac', '.wma']
        file_ext = os.path.splitext(file.filename)[1].lower()
        
        if file_ext not in allowed_extensions:
            logger.warning(f"不支持的文件格式: {file_ext}")
            return JSONResponse(
                status_code=400,
                content={
                    "status": "error",
                    "error": f"不支持的文件格式: {file_ext}，支持的格式: {', '.join(allowed_extensions)}"
                }
            )
        
        # 保存上传的文件
        upload_dir = Path("uploads")
        upload_dir.mkdir(exist_ok=True)
        
        # 使用时间戳避免文件名冲突
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        safe_filename = f"{timestamp}_{file.filename}"
        file_path = upload_dir / safe_filename
        
        logger.info(f"准备保存文件到: {file_path}")
        
        # 先将整个文件读取到内存
        logger.info("读取上传文件到内存...")
        file_content = await file.read()
        total_size = len(file_content)
        
        if total_size == 0:
            logger.error("上传的文件为空")
            return JSONResponse(
                status_code=400,
                content={"status": "error", "error": "上传的文件为空"}
            )
        
        logger.info(f"文件已读取到内存，大小: {total_size} 字节 ({total_size / 1024 / 1024:.2f} MB)")
        
        # 一次性写入文件到磁盘
        logger.info("将文件写入磁盘...")
        with open(file_path, "wb") as f:
            f.write(file_content)
            f.flush()  # 强制刷新缓冲区
            os.fsync(f.fileno())  # 强制同步到磁盘
        
        logger.info("文件写入完成，正在验证...")
        
        # 等待文件系统完全同步
        await asyncio.sleep(0.5)
        
        # 验证文件确实存在且大小正确
        if not file_path.exists():
            logger.error(f"文件保存失败，文件不存在: {file_path}")
            return JSONResponse(
                status_code=500,
                content={"status": "error", "error": "文件保存失败"}
            )
        
        actual_size = os.path.getsize(file_path)
        if actual_size != total_size:
            logger.error(f"文件大小不匹配: 预期={total_size}, 实际={actual_size}")
            return JSONResponse(
                status_code=500,
                content={"status": "error", "error": "文件保存不完整"}
            )
        
        logger.info(f"文件验证通过: {file_path}, 大小: {actual_size} 字节")
        
        # 验证文件可读
        try:
            with open(file_path, 'rb') as f:
                header = f.read(1024)  # 尝试读取前1KB
                if len(header) == 0:
                    raise Exception("文件读取为空")
            logger.info("文件可读性验证通过")
        except Exception as e:
            logger.error(f"文件不可读: {e}")
            return JSONResponse(
                status_code=500,
                content={"status": "error", "error": f"文件不可读: {str(e)}"}
            )
        
        logger.info("文件保存和验证完成，开始识别...")
        
        # 解析说话人标签
        parsed_speaker_labels = None
        if speaker_labels:
            try:
                import json
                parsed_speaker_labels = json.loads(speaker_labels)
                logger.info(f"解析说话人标签: {parsed_speaker_labels}")
            except Exception as e:
                logger.warning(f"解析说话人标签失败: {e}")
        
        # 执行离线识别（包含VAD、标点、说话人识别、LLM润色、会议纪要）
        if ASR_MODE == "advanced":
            result = await asr_service.recognize_offline(
                str(file_path.absolute()), 
                enable_polish=enable_polish,
                generate_summary=generate_summary,
                speaker_labels=parsed_speaker_labels
            )
        else:
            result = await asr_service.recognize_offline(str(file_path.absolute()))
        
        # 清理临时文件
        try:
            if file_path.exists():
                os.remove(file_path)
                logger.info(f"临时文件已删除: {file_path}")
        except Exception as e:
            logger.warning(f"删除临时文件失败: {str(e)}")
        
        logger.info(f"识别完成，状态: {result.get('status')}")
        
        # 记录返回的数据详情
        if result.get('status') == 'success':
            logger.info("=" * 80)
            logger.info("API 返回结果详情")
            logger.info("=" * 80)
            logger.info(f"文本长度: {len(result.get('text', ''))} 字符")
            logger.info(f"句子数量: {len(result.get('sentences', []))} 个")
            logger.info(f"说话人数量: {result.get('speaker_count', 0)} 位")
            logger.info(f"会议纪要: {'已生成' if result.get('meeting_summary') else '未生成'}")
            logger.info("-" * 80)
            logger.info("完整文本:")
            logger.info(result.get('text', ''))
            logger.info("-" * 80)
            
            if result.get('sentences'):
                logger.info(f"说话人分段 (共 {len(result['sentences'])} 段):")
                for idx, sentence in enumerate(result['sentences'], 1):
                    speaker = sentence.get('speaker', 'unknown')
                    text = sentence.get('text', '')
                    start = sentence.get('start', 0)
                    end = sentence.get('end', 0)
                    
                    # 格式化时间
                    start_time = f"{int(start/1000/60)}:{int(start/1000%60):02d}"
                    end_time = f"{int(end/1000/60)}:{int(end/1000%60):02d}"
                    
                    logger.info(f"  [{idx}] {speaker} ({start_time}-{end_time}): {text}")
            
            logger.info("=" * 80)
        else:
            logger.error(f"识别失败: {result.get('error', '未知错误')}")
        
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.error(f"文件上传处理错误: {str(e)}", exc_info=True)
        
        # 清理可能存在的临时文件
        if file_path and file_path.exists():
            try:
                os.remove(file_path)
                logger.info(f"错误后清理临时文件: {file_path}")
            except:
                pass
        
        return JSONResponse(
            status_code=500,
            content={"status": "error", "error": f"服务器错误: {str(e)}"}
        )

@app.get("/api/health")
async def health_check():
    """健康检查"""
    is_healthy = asr_service.is_initialized()
    logger.debug(f"健康检查: {'健康' if is_healthy else '未就绪'}")
    return {
        "status": "healthy" if is_healthy else "initializing",
        "models_loaded": is_healthy
    }


if __name__ == "__main__":
    import uvicorn
    
    logger.info("=" * 80)
    logger.info("启动 Uvicorn 服务器...")
    logger.info("=" * 80)
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )


@app.get("/api/hotwords")
async def get_hotwords():
    """获取当前热词列表"""
    try:
        from config import HOTWORDS, HOTWORD_WEIGHT
        return JSONResponse(content={
            "status": "success",
            "hotwords": HOTWORDS,
            "weight": HOTWORD_WEIGHT
        })
    except Exception as e:
        logger.error(f"获取热词失败: {e}")
        return JSONResponse(
            status_code=500,
            content={"status": "error", "error": str(e)}
        )

@app.post("/api/hotwords")
async def update_hotwords(hotwords: list = [], weight: int = 20):
    """
    更新热词配置（临时，重启后失效）
    
    Args:
        hotwords: 热词列表
        weight: 热词权重（1-100）
    """
    try:
        # 更新 ASR 服务的热词配置
        if hasattr(asr_service, 'hotwords'):
            asr_service.hotwords = hotwords
            asr_service.hotword_weight = weight
            logger.info(f"热词已更新: {len(hotwords)} 个，权重: {weight}")
            return JSONResponse(content={
                "status": "success",
                "message": f"已更新 {len(hotwords)} 个热词"
            })
        else:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "error": "当前 ASR 服务不支持热词"}
            )
    except Exception as e:
        logger.error(f"更新热词失败: {e}")
        return JSONResponse(
            status_code=500,
            content={"status": "error", "error": str(e)}
        )


@app.post("/api/generate-summary")
async def generate_summary(
    sentences: list = [],
    speaker_labels: dict = None
):
    """
    重新生成会议纪要
    
    Args:
        sentences: 说话人分段列表
        speaker_labels: 说话人标签映射
    """
    logger.info("=" * 80)
    logger.info("收到重新生成会议纪要请求")
    logger.info(f"  句子数量: {len(sentences)}")
    logger.info(f"  说话人标签: {speaker_labels}")
    logger.info("=" * 80)
    
    try:
        if not sentences:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "error": "句子列表为空"}
            )
        
        # 检查会议纪要服务是否可用
        if ASR_MODE == "advanced" and hasattr(asr_service, 'meeting_summary_service'):
            if asr_service.meeting_summary_service:
                # 调用会议纪要生成服务
                summary_result = asr_service.meeting_summary_service.generate_summary(
                    sentences=sentences,
                    speaker_labels=speaker_labels
                )
                
                if summary_result['status'] == 'success':
                    logger.info("✓ 会议纪要重新生成成功")
                    return JSONResponse(content={
                        "status": "success",
                        "summary": summary_result['summary']
                    })
                else:
                    logger.error(f"会议纪要生成失败: {summary_result.get('error')}")
                    return JSONResponse(
                        status_code=500,
                        content={
                            "status": "error",
                            "error": summary_result.get('error', '未知错误')
                        }
                    )
            else:
                return JSONResponse(
                    status_code=400,
                    content={"status": "error", "error": "会议纪要服务未初始化"}
                )
        else:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "error": "当前模式不支持会议纪要生成"}
            )
            
    except Exception as e:
        logger.error(f"重新生成会议纪要失败: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"status": "error", "error": f"服务器错误: {str(e)}"}
        )
