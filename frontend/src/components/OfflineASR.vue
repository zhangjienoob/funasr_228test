<template>
  <div class="offline-container">
    <el-card>
      <template #header>
        <span>离线文件识别（支持说话人识别）</span>
      </template>
      
      <el-upload
        class="upload-area"
        drag
        :auto-upload="false"
        :on-change="handleFileChange"
        :limit="1"
        accept="audio/*"
      >
        <el-icon class="el-icon--upload"><upload-filled /></el-icon>
        <div class="el-upload__text">
          拖拽音频文件到此处或<em>点击上传</em>
        </div>
        <template #tip>
          <div class="el-upload__tip">
            支持 WAV、MP3 等音频格式
          </div>
        </template>
      </el-upload>
      
      <div class="upload-controls">
        <el-button 
          type="primary" 
          @click="uploadFile"
          :loading="uploading"
          :disabled="!selectedFile"
        >
          开始识别
        </el-button>
        <el-button @click="clearResult">清空结果</el-button>
      </div>
      
      <el-divider />
      
      <!-- 调试信息 -->
      <div v-if="showDebug" style="margin-bottom: 20px; padding: 10px; background: #f0f0f0; font-size: 12px;">
        <strong>调试信息:</strong><br>
        result存在: {{ !!result }}<br>
        result.status: {{ result?.status }}<br>
        result.text长度: {{ result?.text?.length }}<br>
        result.sentences长度: {{ result?.sentences?.length }}
      </div>
      
      <div v-if="result && result.status === 'success'" class="result-section">
        <el-alert
          :title="`识别完成 - 检测到 ${result.speaker_count || 0} 位说话人，共 ${result.sentences?.length || 0} 个句子`"
          type="success"
          :closable="false"
          style="margin-bottom: 20px"
        />
        
        <h3>完整文本：</h3>
        <div class="full-text" v-if="result.text">
          {{ result.text }}
        </div>
        <div v-else class="full-text empty-text">
          无识别文本
        </div>
        
        <div v-if="result.sentences && result.sentences.length > 0">
          <h3 style="margin-top: 30px">说话人分段（共 {{ result.sentences.length }} 段）：</h3>
          <el-scrollbar height="400px">
            <div 
              v-for="(sentence, index) in result.sentences" 
              :key="index"
              class="sentence-item"
            >
              <el-tag :type="getSpeakerColor(sentence.speaker)" size="large">
                说话人 {{ sentence.speaker }}
              </el-tag>
              <span class="time-info">
                {{ formatTime(sentence.start) }} - {{ formatTime(sentence.end) }}
              </span>
              <div class="sentence-text">
                {{ sentence.text || '(无文本)' }}
              </div>
            </div>
          </el-scrollbar>
        </div>
        <div v-else style="margin-top: 20px">
          <el-alert
            title="未检测到说话人分段信息"
            type="info"
            :closable="false"
          />
        </div>
      </div>
      
      <div v-else-if="result && result.status === 'error'" class="result-section">
        <el-alert
          :title="`识别失败: ${result.error}`"
          type="error"
          :closable="false"
        />
      </div>
      
      <el-empty v-else description="暂无识别结果" />
    </el-card>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import { ElMessage } from 'element-plus'
import { UploadFilled } from '@element-plus/icons-vue'
import axios from 'axios'

const selectedFile = ref(null)
const uploading = ref(false)
const result = ref(null)
const showDebug = ref(true)  // 显示调试信息

const handleFileChange = (file) => {
  selectedFile.value = file.raw
}

const uploadFile = async () => {
  if (!selectedFile.value) {
    ElMessage.warning('请先选择文件')
    return
  }
  
  uploading.value = true
  result.value = null  // 清空之前的结果
  
  try {
    const formData = new FormData()
    formData.append('file', selectedFile.value)
    
    console.log('开始上传文件:', selectedFile.value.name)
    ElMessage.info('正在上传和识别，请稍候...')
    
    const response = await axios.post('/api/upload', formData, {
      headers: {
        'Content-Type': 'multipart/form-data'
      },
      timeout: 300000  // 5分钟超时
    })
    
    console.log('收到完整响应:', response)
    console.log('响应数据:', response.data)
    
    if (response.data && response.data.status === 'success') {
      result.value = response.data
      console.log('=== 识别结果详情 ===')
      console.log('完整结果对象:', result.value)
      console.log('文本内容:', result.value.text)
      console.log('文本长度:', result.value.text?.length)
      console.log('句子数组:', result.value.sentences)
      console.log('句子数量:', result.value.sentences?.length)
      console.log('说话人数量:', result.value.speaker_count)
      console.log('==================')
      
      ElMessage.success({
        message: `识别完成！检测到 ${result.value.speaker_count || 0} 位说话人，${result.value.sentences?.length || 0} 个句子`,
        duration: 3000
      })
    } else {
      console.error('识别失败，响应数据:', response.data)
      const errorMsg = response.data?.error || '未知错误'
      ElMessage.error('识别失败: ' + errorMsg)
      result.value = null
    }
  } catch (error) {
    console.error('上传错误详情:', error)
    console.error('错误响应:', error.response)
    const errorMsg = error.response?.data?.error || error.message || '未知错误'
    ElMessage.error('上传失败: ' + errorMsg)
    result.value = null
  } finally {
    uploading.value = false
  }
}

const clearResult = () => {
  result.value = null
  selectedFile.value = null
}

const getSpeakerColor = (speaker) => {
  const colors = ['', 'success', 'warning', 'danger', 'info']
  const index = parseInt(speaker.replace('spk', '')) || 0
  return colors[index % colors.length]
}

const formatTime = (ms) => {
  const seconds = Math.floor(ms / 1000)
  const minutes = Math.floor(seconds / 60)
  const remainingSeconds = seconds % 60
  return `${minutes}:${remainingSeconds.toString().padStart(2, '0')}`
}
</script>

<style scoped>
.offline-container {
  padding: 20px;
}

.upload-area {
  margin: 20px 0;
}

.upload-controls {
  text-align: center;
  margin: 20px 0;
}

.result-section {
  margin-top: 20px;
}

.full-text {
  padding: 15px;
  background-color: #f5f7fa;
  border-radius: 4px;
  line-height: 1.8;
  font-size: 16px;
  white-space: pre-wrap;
  word-wrap: break-word;
}

.sentence-item {
  padding: 15px;
  margin-bottom: 15px;
  background-color: #fff;
  border: 1px solid #e4e7ed;
  border-radius: 4px;
}

.time-info {
  margin-left: 10px;
  color: #909399;
  font-size: 14px;
}

.sentence-text {
  margin-top: 10px;
  line-height: 1.6;
  font-size: 15px;
  min-height: 30px;
}

.sentence-text:empty::before {
  content: '(无文本内容)';
  color: #c0c4cc;
  font-style: italic;
}

.empty-text {
  color: #c0c4cc;
  font-style: italic;
  text-align: center;
}
</style>
