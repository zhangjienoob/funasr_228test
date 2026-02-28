<template>
  <div class="app-container">
    <h1>语音识别系统</h1>
    
    <el-tabs v-model="activeTab" class="tabs">
      <!-- 高级说话人识别 -->
      <el-tab-pane label="高级说话人识别" name="advanced">
        <AdvancedASR />
      </el-tab-pane>
      
      <!-- 在线实时识别 -->
      <el-tab-pane label="在线实时识别" name="realtime">
        <RealtimeASR />
      </el-tab-pane>
      
      <!-- 离线文件识别 -->
      <el-tab-pane label="离线文件识别" name="offline">
        <OfflineASR />
      </el-tab-pane>
    </el-tabs>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import RealtimeASR from './components/RealtimeASR.vue'
import OfflineASR from './components/OfflineASR.vue'
import AdvancedASR from './components/AdvancedASR.vue'

const activeTab = ref('advanced')
</script>

<style scoped>
.app-container {
  max-width: 1200px;
  margin: 0 auto;
  padding: 20px;
}

h1 {
  text-align: center;
  color: #409eff;
  margin-bottom: 30px;
}

.tabs {
  margin-top: 20px;
}
</style>
