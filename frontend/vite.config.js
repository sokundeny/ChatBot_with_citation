import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  // "npm run dev" serves the page; the Python server answers the API calls
  server: { proxy: { '/api': 'http://127.0.0.1:8000' } },
})
