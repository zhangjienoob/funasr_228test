<template>
  <div class="realtime-container">
    <el-card>
      <template #header>
        <div class="card-header">
          <span>实时语音识别</span>
          <el-tag :type="isRecording ? 'success' : 'info'">
            {{ isRecording ? '录音中' : '未录音' }}
          </el-tag>
        </div>
      </template>
      
      <div class="controls">
        <el-button 
          type="primary" 
          :icon="isRecording ? 'VideoPause' : 'Microphone'"
          @click="toggleRecording"
          size="large"
        >
          {{ isRecording ? '停止录音' : '开始录音' }}
        </el-button>
      </div>
      
      <el-divider />
      
      <div class="result-area">
        <h3>识别结果：</h3>
        <el-scrollbar height="300px">
          <div class="result-text">
            {{ recognitionText || '等待开始录音...' }}
          </div>
        </el-scrollbar>
      </div>
    </el-card>
  </div>
</template>

<script setup>
import { ref, onUnmounted } from 'vue'
import { ElMessage } from 'element-plus'

const isRecording = ref(false)
const recognitionText = ref('')
let websocket = null
let mediaRecorder = null
let audioContext = null

const toggleRecording = async () => {
  if (isRecording.value) {
    stopRecording()
  } else {
    await startRecording()
  }
}

const startRecording = async () => {
  try {
    // 请求麦克风权限
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
    
    // 创建WebSocket连接
    websocket = new WebSocket('ws://localhost:8000/ws/realtime')
    
    websocket.onopen = () => {
      ElMessage.success('连接成功')
      isRecording.value = true
    }
    
    websocket.onmessage = (event) => {
      const data = JSON.parse(event.data)
      if (data.status === 'success' && data.text) {
        recognitionText.value += data.text
      }
    }
    
    websocket.onerror = () => {
      ElMessage.error('WebSocket连接错误')
      stopRecording()
    }
    
    // 创建音频处理
    audioContext = new AudioContext({ sampleRate: 16000 })
    const source = audioContext.createMediaStreamSource(stream)
    const processor = audioContext.createScriptProcessor(4096, 1, 1)
    
    processor.onaudioprocess = (e) => {
      if (websocket && websocket.readyState === WebSocket.OPEN) {
        const inputData = e.inputBuffer.getChannelData(0)
        const pcmData = new Int16Array(inputData.length)
        
        for (let i = 0; i < inputData.length; i++) {
          pcmData[i] = Math.max(-32768, Math.min(32767, inputData[i] * 32768))
        }
        
        websocket.send(pcmData.buffer)
      }
    }
    
    source.connect(processor)
    processor.connect(audioContext.destination)
    
    mediaRecorder = { stream, processor, source }
    
  } catch (error) {
    ElMessage.error('无法访问麦克风: ' + error.message)
  }
}

const stopRecording = () => {
  if (websocket) {
    websocket.close()
    websocket = null
  }
  
  if (mediaRecorder) {
    mediaRecorder.stream.getTracks().forEach(track => track.stop())
    mediaRecorder.processor.disconnect()
    mediaRecorder.source.disconnect()
    mediaRecorder = null
  }
  
  if (audioContext) {
    audioContext.close()
    audioContext = null
  }
  
  isRecording.value = false
  ElMessage.info('录音已停止')
}

onUnmounted(() => {
  stopRecording()
})
</script>

<style scoped>
.realtime-container {
  padding: 20px;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.controls {
  text-align: center;
  margin: 20px 0;
}

.result-area {
  margin-top: 20px;
}

.result-text {
  padding: 15px;
  background-color: #f5f7fa;
  border-radius: 4px;
  min-height: 250px;
  line-height: 1.8;
  font-size: 16px;
  white-space: pre-wrap;
  word-wrap: break-word;
}
</style>
