<template>
  <div class="advanced-container">
    <el-card>
      <template #header>
        <div class="header-content">
          <span>高级说话人识别（独立分离模型）</span>
          <el-tag type="success" size="small">推荐</el-tag>
        </div>
      </template>
      
      <el-alert
        title="使用独立的说话人分离模型，识别更准确"
        type="info"
        :closable="false"
        style="margin-bottom: 20px"
      >
        <template #default>
          <div style="font-size: 13px; line-height: 1.6;">
            <p>处理流程：VAD去除非人声 → 说话人分离 → 语音识别 → 文档分段 → 结果整合</p>
            <p>支持多说话人场景，自动识别每个人的发言时间和内容</p>
          </div>
        </template>
      </el-alert>
      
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
            支持 WAV、MP3、FLAC 等音频格式，建议使用高质量录音
          </div>
        </template>
      </el-upload>
      
      <div class="upload-controls">
        <el-checkbox v-model="enablePolish" style="margin-right: 20px;">
          启用 LLM 文本润色（纠错、去口语化）
        </el-checkbox>
        <el-checkbox v-model="generateSummary" style="margin-right: 20px;">
          生成会议纪要（AI 自动总结）【默认启用】
        </el-checkbox>
        <el-button 
          type="primary" 
          @click="uploadFile"
          :loading="uploading"
          :disabled="!selectedFile"
          size="large"
        >
          <el-icon v-if="!uploading"><VideoPlay /></el-icon>
          开始识别
        </el-button>
        <el-button @click="clearResult" size="large">
          <el-icon><Delete /></el-icon>
          清空结果
        </el-button>
      </div>
      
      <el-divider />
      
      <!-- 识别进度 -->
      <div v-if="uploading" class="progress-section">
        <el-progress :percentage="progress" :status="progressStatus" />
        <p class="progress-text">{{ progressText }}</p>
      </div>
      
      <!-- 识别结果 -->
      <div v-if="result && result.status === 'success'" class="result-section">
        <!-- 统计信息 -->
        <el-row :gutter="20" style="margin-bottom: 20px;">
          <el-col :span="6">
            <el-statistic title="识别方法" :value="getMethodName(result.method)" />
          </el-col>
          <el-col :span="6">
            <el-statistic title="说话人数量" :value="result.speaker_count || 0" suffix="位" />
          </el-col>
          <el-col :span="6">
            <el-statistic title="句子数量" :value="result.sentences?.length || 0" suffix="个" />
          </el-col>
          <el-col :span="6">
            <el-statistic title="文本长度" :value="result.text?.length || 0" suffix="字" />
          </el-col>
        </el-row>
        
        <!-- 完整文本 -->
        <el-card shadow="never" style="margin-bottom: 20px;">
          <template #header>
            <div class="card-header">
              <span>完整识别文本（原始，未润色）</span>
              <el-button 
                type="primary" 
                size="small" 
                @click="copyText"
                :icon="DocumentCopy"
              >
                复制文本
              </el-button>
            </div>
          </template>
          <div class="full-text">
            {{ result.text || '无识别结果' }}
          </div>
        </el-card>
        
        <!-- 会议纪要和说话人分段并排显示 -->
        <el-row :gutter="20" v-if="result.sentences && result.sentences.length > 0">
          <!-- 左侧：会议纪要 -->
          <el-col :span="12">
            <el-card shadow="never" class="result-card">
              <template #header>
                <div class="card-header">
                  <span>会议纪要（AI 自动生成）</span>
                  <div>
                    <el-button 
                      type="primary" 
                      size="small" 
                      @click="copySummary"
                      :icon="DocumentCopy"
                    >
                      复制
                    </el-button>
                    <el-button 
                      type="success" 
                      size="small" 
                      @click="exportSummary"
                      :icon="Download"
                      style="margin-left: 10px;"
                    >
                      导出
                    </el-button>
                  </div>
                </div>
              </template>
              
              <div v-if="result.meeting_summary" class="meeting-summary">
                <pre>{{ result.meeting_summary }}</pre>
              </div>
              <el-empty v-else description="未生成会议纪要" :image-size="100">
                <el-button type="primary" size="small" @click="showSummaryTip">
                  如何生成会议纪要？
                </el-button>
              </el-empty>
              
              <!-- 重新生成按钮 -->
              <div v-if="result.meeting_summary" style="margin-top: 15px; text-align: center;">
                <el-button 
                  type="warning" 
                  size="small" 
                  @click="regenerateSummary"
                  :loading="regenerating"
                  plain
                >
                  <el-icon><Refresh /></el-icon>
                  使用当前标签重新生成
                </el-button>
              </div>
            </el-card>
          </el-col>
          
          <!-- 右侧：说话人分段 -->
          <el-col :span="12">
            <el-card shadow="never" class="result-card">
              <template #header>
                <div class="card-header">
                  <span>说话人分段详情（共 {{ result.sentences.length }} 段）</span>
                  <el-button 
                    type="primary" 
                    size="small" 
                    @click="exportResults"
                    :icon="Download"
                  >
                    导出
                  </el-button>
                </div>
              </template>
              
              <el-alert
                title="说话人分段中的文本已经过 LLM 润色处理"
                type="success"
                :closable="false"
                style="margin: 15px;"
              />
              
              <!-- 说话人筛选和标签管理 -->
              <div class="filter-section">
                <div class="filter-header">
                  <span class="filter-title">说话人筛选</span>
                  <el-button 
                    type="primary" 
                    size="small" 
                    @click="showSpeakerEditor"
                    :icon="Edit"
                    plain
                  >
                    编辑标签
                  </el-button>
                </div>
                <el-radio-group v-model="selectedSpeaker" size="small">
                  <el-radio-button label="all">全部</el-radio-button>
                  <el-radio-button 
                    v-for="speaker in speakers" 
                    :key="speaker" 
                    :label="speaker"
                  >
                    {{ getSpeakerLabel(speaker) }}
                  </el-radio-button>
                </el-radio-group>
              </div>
              
              <!-- 分段列表 -->
              <el-scrollbar height="600px">
                <div 
                  v-for="(sentence, index) in filteredSentences" 
                  :key="index"
                  class="sentence-item"
                  :class="{ 'highlight': sentence.speaker === selectedSpeaker }"
                >
                  <div class="sentence-header">
                    <el-tag 
                      :type="getSpeakerColor(sentence.speaker)" 
                      size="large"
                      effect="dark"
                    >
                      <el-icon><User /></el-icon>
                      {{ getSpeakerLabel(sentence.speaker) }}
                    </el-tag>
                    <span class="time-info">
                      <el-icon><Clock /></el-icon>
                      {{ formatTime(sentence.start) }} - {{ formatTime(sentence.end) }}
                      <span class="duration">({{ formatDuration(sentence.end - sentence.start) }})</span>
                    </span>
                    <span class="index-info">#{{ index + 1 }}</span>
                  </div>
                  <div class="sentence-text">
                    {{ sentence.text || '(无文本)' }}
                  </div>
                </div>
              </el-scrollbar>
            </el-card>
          </el-col>
        </el-row>
        
        <el-empty v-else description="未检测到说话人分段信息" />
      </div>
      
      <!-- 错误信息 -->
      <div v-else-if="result && result.status === 'error'" class="result-section">
        <el-alert
          :title="`识别失败: ${result.error}`"
          type="error"
          :closable="false"
          show-icon
        />
      </div>
      
      <!-- 空状态 -->
      <el-empty v-else description="请上传音频文件开始识别" :image-size="150" />
    </el-card>
    
    <!-- 说话人标签编辑对话框 -->
    <el-dialog
      v-model="speakerEditorVisible"
      title="编辑说话人标签"
      width="600px"
      :close-on-click-modal="false"
    >
      <el-alert
        title="提示"
        type="info"
        :closable="false"
        style="margin-bottom: 20px;"
      >
        修改说话人标签后，所有对应的分段都会更新，导出结果也会使用新标签
      </el-alert>
      
      <el-form label-width="120px">
        <el-form-item 
          v-for="speaker in speakers" 
          :key="speaker"
          :label="speaker"
        >
          <el-input
            v-model="speakerLabels[speaker]"
            placeholder="输入自定义标签，如：张三、主持人等"
            clearable
          >
            <template #prepend>
              <el-tag :type="getSpeakerColor(speaker)" size="small">
                {{ speaker }}
              </el-tag>
            </template>
            <template #append>
              <el-button @click="resetSpeakerLabel(speaker)">重置</el-button>
            </template>
          </el-input>
          <div style="margin-top: 5px; color: #909399; font-size: 12px;">
            该说话人共有 {{ getSpeakerCount(speaker) }} 段发言
          </div>
        </el-form-item>
      </el-form>
      
      <template #footer>
        <el-button @click="speakerEditorVisible = false">取消</el-button>
        <el-button type="warning" @click="resetAllLabels">全部重置</el-button>
        <el-button type="primary" @click="applySpeakerLabels">应用修改</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { 
  UploadFilled, 
  VideoPlay, 
  Delete, 
  DocumentCopy, 
  Download,
  User,
  Clock,
  Edit,
  Refresh
} from '@element-plus/icons-vue'
import axios from 'axios'

const selectedFile = ref(null)
const enablePolish = ref(true)  // LLM 润色开关（默认启用）
const generateSummary = ref(true)  // 会议纪要生成开关（默认启用）
const uploading = ref(false)
const result = ref(null)
const selectedSpeaker = ref('all')
const progress = ref(0)
const progressStatus = ref('')
const progressText = ref('')
const speakerEditorVisible = ref(false)
const speakerLabels = ref({})  // 存储说话人标签映射 { 'spk0': '张三', 'spk1': '李四' }
const regenerating = ref(false)  // 重新生成会议纪要的加载状态

const handleFileChange = (file) => {
  selectedFile.value = file.raw
  console.log('选择文件:', file.name, file.size)
}

const uploadFile = async () => {
  if (!selectedFile.value) {
    ElMessage.warning('请先选择文件')
    return
  }
  
  uploading.value = true
  result.value = null
  progress.value = 0
  progressStatus.value = ''
  selectedSpeaker.value = 'all'
  
  // 模拟进度
  const progressInterval = setInterval(() => {
    if (progress.value < 90) {
      progress.value += Math.random() * 10
      if (progress.value < 30) {
        progressText.value = '正在上传音频文件...'
      } else if (progress.value < 50) {
        progressText.value = '正在进行说话人分离...'
      } else if (progress.value < 70) {
        progressText.value = '正在进行语音识别...'
      } else {
        progressText.value = '正在整合结果...'
      }
    }
  }, 500)
  
  try {
    const formData = new FormData()
    formData.append('file', selectedFile.value)
    // 将布尔值转换为字符串 'true' 或 'false'
    formData.append('enable_polish', enablePolish.value ? 'true' : 'false')
    formData.append('generate_summary', generateSummary.value ? 'true' : 'false')
    
    // 如果有说话人标签，传递给后端
    if (Object.keys(speakerLabels.value).length > 0) {
      formData.append('speaker_labels', JSON.stringify(speakerLabels.value))
    }
    
    console.log('开始上传文件:', selectedFile.value.name)
    console.log('LLM 润色:', enablePolish.value)
    console.log('生成会议纪要:', generateSummary.value)
    console.log('说话人标签:', speakerLabels.value)
    
    const response = await axios.post('/api/upload', formData, {
      headers: {
        'Content-Type': 'multipart/form-data'
      },
      timeout: 600000  // 10分钟超时
    })
    
    clearInterval(progressInterval)
    progress.value = 100
    progressStatus.value = 'success'
    progressText.value = '识别完成！'
    
    console.log('收到响应:', response.data)
    
    if (response.data && response.data.status === 'success') {
      result.value = response.data
      
      console.log('=== 识别结果 ===')
      console.log('方法:', result.value.method)
      console.log('文本长度:', result.value.text?.length)
      console.log('句子数量:', result.value.sentences?.length)
      console.log('说话人数量:', result.value.speaker_count)
      console.log('会议纪要:', result.value.meeting_summary ? '已生成' : '未生成')
      console.log('完整文本:', result.value.text)
      
      let message = `识别完成！检测到 ${result.value.speaker_count || 0} 位说话人，${result.value.sentences?.length || 0} 个句子`
      if (result.value.meeting_summary) {
        message += '，会议纪要已生成'
      }
      
      ElMessage.success({
        message: message,
        duration: 5000,
        showClose: true
      })
    } else {
      clearInterval(progressInterval)
      progressStatus.value = 'exception'
      const errorMsg = response.data?.error || '未知错误'
      ElMessage.error('识别失败: ' + errorMsg)
      result.value = { status: 'error', error: errorMsg }
    }
  } catch (error) {
    clearInterval(progressInterval)
    progressStatus.value = 'exception'
    console.error('上传错误:', error)
    const errorMsg = error.response?.data?.error || error.message || '未知错误'
    ElMessage.error('上传失败: ' + errorMsg)
    result.value = { status: 'error', error: errorMsg }
  } finally {
    uploading.value = false
  }
}

const clearResult = () => {
  result.value = null
  selectedFile.value = null
  selectedSpeaker.value = 'all'
  progress.value = 0
  speakerLabels.value = {}  // 清空标签映射
}

// 获取说话人显示标签
const getSpeakerLabel = (speaker) => {
  return speakerLabels.value[speaker] || speaker
}

// 显示说话人编辑器
const showSpeakerEditor = () => {
  // 初始化标签（如果还没有设置）
  speakers.value.forEach(speaker => {
    if (!speakerLabels.value[speaker]) {
      speakerLabels.value[speaker] = speaker
    }
  })
  speakerEditorVisible.value = true
}

// 重置单个说话人标签
const resetSpeakerLabel = (speaker) => {
  speakerLabels.value[speaker] = speaker
}

// 重置所有标签
const resetAllLabels = () => {
  ElMessageBox.confirm(
    '确定要重置所有说话人标签吗？',
    '确认重置',
    {
      confirmButtonText: '确定',
      cancelButtonText: '取消',
      type: 'warning'
    }
  ).then(() => {
    speakers.value.forEach(speaker => {
      speakerLabels.value[speaker] = speaker
    })
    ElMessage.success('已重置所有标签')
  }).catch(() => {})
}

// 应用标签修改
const applySpeakerLabels = () => {
  speakerEditorVisible.value = false
  
  // 如果有会议纪要，更新纪要中的说话人标识
  if (result.value?.meeting_summary) {
    updateSummaryWithLabels()
  }
  
  ElMessage.success('标签已更新，所有分段已应用新标签')
}

// 更新会议纪要中的说话人标识
const updateSummaryWithLabels = () => {
  if (!result.value?.meeting_summary) return
  
  let updatedSummary = result.value.meeting_summary
  
  // 遍历所有说话人标签映射
  Object.keys(speakerLabels.value).forEach(originalSpeaker => {
    const newLabel = speakerLabels.value[originalSpeaker]
    
    // 只有当标签被修改时才替换（不等于原始标签）
    if (newLabel && newLabel !== originalSpeaker) {
      // 创建正则表达式，匹配各种可能的格式
      // 匹配：【spk0】、spk0、- spk0、* spk0 等
      const patterns = [
        new RegExp(`【${originalSpeaker}】`, 'g'),  // 【spk0】
        new RegExp(`\\b${originalSpeaker}\\b(?!】)`, 'g'),  // spk0（独立词）
        new RegExp(`- ${originalSpeaker}(?=\\s|$|\\n)`, 'g'),  // - spk0
        new RegExp(`\\* ${originalSpeaker}(?=\\s|$|\\n)`, 'g'),  // * spk0
      ]
      
      patterns.forEach(pattern => {
        const replacement = pattern.source.includes('【') 
          ? `【${newLabel}】`
          : pattern.source.includes('- ')
            ? `- ${newLabel}`
            : pattern.source.includes('\\* ')
              ? `* ${newLabel}`
              : newLabel
        
        updatedSummary = updatedSummary.replace(pattern, replacement)
      })
    }
  })
  
  // 更新会议纪要
  result.value.meeting_summary = updatedSummary
  
  console.log('会议纪要已更新说话人标识')
}

// 获取说话人发言段数
const getSpeakerCount = (speaker) => {
  if (!result.value?.sentences) return 0
  return result.value.sentences.filter(s => s.speaker === speaker).length
}

// 复制会议纪要
const copySummary = () => {
  if (!result.value?.meeting_summary) {
    ElMessage.warning('没有可复制的会议纪要')
    return
  }
  
  navigator.clipboard.writeText(result.value.meeting_summary).then(() => {
    ElMessage.success('会议纪要已复制到剪贴板')
  }).catch(() => {
    ElMessage.error('复制失败')
  })
}

// 导出会议纪要
const exportSummary = () => {
  if (!result.value?.meeting_summary) {
    ElMessage.warning('没有可导出的会议纪要')
    return
  }
  
  // 生成导出内容
  let content = '=' .repeat(80) + '\n'
  content += '会议纪要\n'
  content += '=' .repeat(80) + '\n\n'
  content += `生成时间: ${new Date().toLocaleString('zh-CN')}\n`
  content += `识别方法: ${getMethodName(result.value.method)}\n`
  content += `说话人数量: ${result.value.speaker_count} 位\n`
  content += `句子数量: ${result.value.sentences?.length || 0} 个\n\n`
  content += '-'.repeat(80) + '\n\n'
  content += result.value.meeting_summary + '\n\n'
  content += '-'.repeat(80) + '\n'
  content += `本纪要由 AI 自动生成，生成时间: ${new Date().toLocaleString('zh-CN')}\n`
  content += '=' .repeat(80) + '\n'
  
  // 下载文件
  const blob = new Blob([content], { type: 'text/plain;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `会议纪要_${new Date().getTime()}.txt`
  a.click()
  URL.revokeObjectURL(url)
  
  ElMessage.success('会议纪要已导出')
}

// 显示会议纪要提示
const showSummaryTip = () => {
  ElMessageBox.alert(
    '要生成会议纪要，请在上传音频时勾选"生成会议纪要（AI 自动总结）"选项。\n\n' +
    '建议步骤：\n' +
    '1. 上传音频文件\n' +
    '2. 勾选"生成会议纪要"\n' +
    '3. 等待识别完成\n' +
    '4. 编辑说话人标签（可选）\n' +
    '5. 查看会议纪要',
    '如何生成会议纪要',
    {
      confirmButtonText: '知道了',
      type: 'info'
    }
  )
}

// 重新生成会议纪要（使用当前标签）
const regenerateSummary = async () => {
  if (!result.value?.sentences || result.value.sentences.length === 0) {
    ElMessage.warning('没有可用的识别结果')
    return
  }
  
  try {
    regenerating.value = true
    
    ElMessage.info('正在重新生成会议纪要...')
    
    // 调用后端 API 重新生成会议纪要
    const response = await axios.post('/api/generate-summary', {
      sentences: result.value.sentences,
      speaker_labels: speakerLabels.value
    })
    
    if (response.data && response.data.status === 'success') {
      result.value.meeting_summary = response.data.summary
      ElMessage.success('会议纪要已重新生成')
    } else {
      ElMessage.error('重新生成失败: ' + (response.data?.error || '未知错误'))
    }
  } catch (error) {
    console.error('重新生成会议纪要失败:', error)
    ElMessage.error('重新生成失败: ' + (error.response?.data?.error || error.message))
  } finally {
    regenerating.value = false
  }
}

const copyText = () => {
  if (!result.value?.text) {
    ElMessage.warning('没有可复制的文本')
    return
  }
  
  navigator.clipboard.writeText(result.value.text).then(() => {
    ElMessage.success('文本已复制到剪贴板')
  }).catch(() => {
    ElMessage.error('复制失败')
  })
}

const exportResults = () => {
  if (!result.value?.sentences) {
    ElMessage.warning('没有可导出的结果')
    return
  }
  
  // 生成导出内容（使用自定义标签）
  let content = '说话人识别结果\n'
  content += '=' .repeat(50) + '\n\n'
  content += `识别方法: ${getMethodName(result.value.method)}\n`
  content += `说话人数量: ${result.value.speaker_count} 位\n`
  content += `句子数量: ${result.value.sentences.length} 个\n`
  content += `文本长度: ${result.value.text?.length} 字\n\n`
  
  // 添加说话人标签映射信息
  if (Object.keys(speakerLabels.value).length > 0) {
    content += '说话人标签:\n'
    speakers.value.forEach(speaker => {
      const label = getSpeakerLabel(speaker)
      if (label !== speaker) {
        content += `  ${speaker} → ${label}\n`
      }
    })
    content += '\n'
  }
  
  content += '完整文本（原始，未润色）:\n'
  content += '-'.repeat(50) + '\n'
  content += result.value.text + '\n\n'
  content += '说话人分段（已润色）:\n'
  content += '-'.repeat(50) + '\n'
  
  result.value.sentences.forEach((sent, idx) => {
    const speakerLabel = getSpeakerLabel(sent.speaker)
    content += `[${idx + 1}] ${speakerLabel} (${formatTime(sent.start)}-${formatTime(sent.end)}): ${sent.text}\n\n`
  })
  
  // 下载文件
  const blob = new Blob([content], { type: 'text/plain;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `识别结果_${new Date().getTime()}.txt`
  a.click()
  URL.revokeObjectURL(url)
  
  ElMessage.success('结果已导出')
}

const getSpeakerColor = (speaker) => {
  const colors = ['', 'success', 'warning', 'danger', 'info', 'primary']
  const match = speaker.match(/\d+/)
  const index = match ? parseInt(match[0]) : 0
  return colors[index % colors.length]
}

const formatTime = (ms) => {
  const seconds = Math.floor(ms / 1000)
  const minutes = Math.floor(seconds / 60)
  const remainingSeconds = seconds % 60
  return `${minutes}:${remainingSeconds.toString().padStart(2, '0')}`
}

const formatDuration = (ms) => {
  const seconds = Math.floor(ms / 1000)
  return `${seconds}秒`
}

const getMethodName = (method) => {
  const names = {
    'advanced_diarization': '高级说话人分离',
    'full': '完整模式',
    'simple': '简化模式',
    'fallback': '降级模式'
  }
  return names[method] || method || '未知'
}

// 计算属性
const speakers = computed(() => {
  if (!result.value?.sentences) return []
  const speakerSet = new Set(result.value.sentences.map(s => s.speaker))
  return Array.from(speakerSet).sort()
})

const filteredSentences = computed(() => {
  if (!result.value?.sentences) return []
  if (selectedSpeaker.value === 'all') return result.value.sentences
  return result.value.sentences.filter(s => s.speaker === selectedSpeaker.value)
})
</script>

<style scoped>
.advanced-container {
  padding: 20px;
}

.header-content {
  display: flex;
  align-items: center;
  gap: 10px;
}

.upload-area {
  margin: 20px 0;
}

.upload-controls {
  text-align: center;
  margin: 20px 0;
  display: flex;
  gap: 10px;
  justify-content: center;
}

.progress-section {
  margin: 30px 0;
  text-align: center;
}

.progress-text {
  margin-top: 10px;
  color: #606266;
  font-size: 14px;
}

.result-section {
  margin-top: 20px;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.full-text {
  padding: 20px;
  background-color: #f5f7fa;
  border-radius: 4px;
  line-height: 2;
  font-size: 16px;
  white-space: pre-wrap;
  word-wrap: break-word;
  min-height: 100px;
  max-height: 400px;
  overflow-y: auto;
}

.meeting-summary {
  padding: 20px;
  background-color: #fffbf0;
  border-radius: 4px;
  border: 2px solid #ffd666;
  line-height: 1.8;
  font-size: 15px;
  min-height: 600px;
  max-height: 600px;
  overflow-y: auto;
}

.meeting-summary pre {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
  white-space: pre-wrap;
  word-wrap: break-word;
  color: #303133;
}

.result-card {
  height: 100%;
}

.result-card .el-card__body {
  padding: 0;
}

.filter-section {
  margin-bottom: 15px;
  padding: 15px;
  background-color: #f5f7fa;
  border-radius: 4px;
}

.filter-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 15px;
}

.filter-title {
  font-weight: 600;
  font-size: 14px;
  color: #303133;
}

.sentence-item {
  padding: 20px;
  margin-bottom: 15px;
  background-color: #fff;
  border: 2px solid #e4e7ed;
  border-radius: 8px;
  transition: all 0.3s;
}

.sentence-item:hover {
  border-color: #409eff;
  box-shadow: 0 2px 12px 0 rgba(0, 0, 0, 0.1);
}

.sentence-item.highlight {
  border-color: #67c23a;
  background-color: #f0f9ff;
}

.sentence-header {
  display: flex;
  align-items: center;
  gap: 15px;
  margin-bottom: 12px;
  flex-wrap: wrap;
}

.time-info {
  display: flex;
  align-items: center;
  gap: 5px;
  color: #909399;
  font-size: 14px;
}

.duration {
  color: #67c23a;
  font-weight: 500;
}

.index-info {
  margin-left: auto;
  color: #c0c4cc;
  font-size: 12px;
}

.sentence-text {
  line-height: 1.8;
  font-size: 15px;
  color: #303133;
  padding: 10px;
  background-color: #fafafa;
  border-radius: 4px;
  min-height: 40px;
}

.sentence-text:empty::before {
  content: '(无文本内容)';
  color: #c0c4cc;
  font-style: italic;
}
</style>
